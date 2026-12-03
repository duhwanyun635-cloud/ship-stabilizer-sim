"""
verify_engine.py — verified_sim.py 의 모든 식을 해석해와 숫자로 대조한다.

판정 원칙: 시뮬레이션 출력(시간 적분)과, 같은 식을 손으로 풀어 얻은 해석해를 독립적으로 계산해서
허용오차 안에서 같으면 PASS. 허용오차는 각 시험에 적어 둔다.

실행:  python verify_engine.py                         (엔진 시험 V1~V10, V12)
       python verify_engine.py 이전앱.py                (+ V11: 이전 앱 결과를 엔진이 그대로 재현하는지)
       python verify_engine.py 이전앱.py app.py         (+ V13: 새 앱의 튜닝 루프 = 실시간 루프)
"""
import cmath
import math
import sys

import numpy as np

import verified_sim as vs

DT = vs.CONTROL_DT
results = []


def report(name, ok, detail):
    results.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}\n        {detail}")


def ideal(**kw):
    """이상적 센서(노이즈·바이어스 0), 제한 없음(선형 영역)."""
    base = dict(gyro_noise=0.0, gyro_bias=0.0, acc_noise=0.0, rate=1e9, limit=1e9)
    base.update(kw)
    return vs.params(**base)


def sine_input(f, A, T, dt):
    t = np.arange(int(round(T/dt)))*dt
    w = 2*math.pi*f
    return t, A*np.sin(w*t), A*w*np.cos(w*t)


def fit_amp(t, y, f):
    """정상상태 구간에서 sin·cos 최소제곱으로 진폭 추정."""
    w = 2*math.pi*f
    M = np.column_stack([np.sin(w*t), np.cos(w*t), np.ones_like(t)])
    c, *_ = np.linalg.lstsq(M, y, rcond=None)
    return math.hypot(c[0], c[1])


# ------------------------------------------------------------------ 해석해 (이산 위상자)
def phasor_residual(f, p, dt):
    """한 축, 이상적 센서, 선형 영역에서 엔진과 '같은 식'을 z 영역에서 손으로 푼 해.
    입력 선박각 S = e^{jωk·dt}, 선박 각속도 = jω·S.  반환: 상판각 / 선박각 (복소수)."""
    w = 2*math.pi*f
    z = cmath.exp(1j*w*dt)
    S = 1.0; Ws = 1j*w
    al, kp, kd, kff, tau = p["alpha"], p["kp"], p["kd"], p["ff"], p["tau"]
    d = int(p["delay_steps"]); model = p["servo_model"]
    # B9 바이어스 추정: b̂[k] = b̂[k−1] − ki·dt·e[k],  e = θ_acc − θ̂  →  b̂[k−1] = −ki·dt/(z−1)·e
    #   보정 각속도 ω_c = ω − b̂[k−1] = ω + g·e,  g = ki·dt/(z−1)   (ki = 0 이면 g = 0 → 기존 식)
    g = p.get("ki", 0.0)*dt/(z - 1)
    # 하부 보완필터: B(1 − α/z) = α·dt·(Ωs + g(S − B)) + (1−α)·S
    B = (al*dt*(Ws + g*S) + (1-al)*S)/(1 - al/z + al*dt*g)
    Bff = B + (tau*(Ws + g*(S - B)) if p["ff_mode"] == "ideal" else 0.0)
    zd = z**(-d)
    # 미지수 x = [E, J, V, C]  (E: 상판 추정, J: 관절, V: 관절 속도 상태, C: 명령)
    # 관절 순간 각속도 Jd = cJ·J + cV·V + cC·C
    legacy = p.get("timing") == "legacy"
    if legacy:
        cJ, cV, cC = (1 - 1/z)/dt, 0.0, 0.0             # 기존 앱: (j[k] − j[k−1])/dt
    elif model == "zoh1":
        cJ, cV, cC = -1/tau, 0.0, zd/(z*tau)          # (u[k−1] − j[k])/τ
    elif model == "zoh2":
        cJ, cV, cC = 0.0, 1.0, 0.0
    else:
        cJ, cV, cC = (1 - 1/z)/dt, 0.0, 0.0             # (j[k] − j[k−1])/dt
    A = np.zeros((4, 4), complex); b = np.zeros(4, complex)
    # (1) 상판 보완필터: E(1−α/z) = α·dt·(Ωs + Jd + g(S + J − E)) + (1−α)(S + J)
    A[0] = [1 - al/z + al*dt*g, -(al*dt*cJ) - (1-al) - al*dt*g, -al*dt*cV, -al*dt*cC]
    b[0] = al*dt*(Ws + g*S) + (1-al)*S
    # (2) 제어: C = −Kff·Bff − Kp·E − Kd·(Ωs + Jd + g(S + J − E))
    A[1] = [kp - kd*g, kd*(cJ + g), kd*cV, 1 + kd*cC]
    b[1] = -kff*Bff - kd*(Ws + g*S)
    # (3),(4) 서보
    if model == "zoh1":
        a = math.exp(-dt/tau)
        A[2] = [0, z - a, 0, -(1-a)*zd]; A[3] = [0, 0, 1, 0]
    elif model == "euler1":
        A[2] = [0, z - (1 - dt/tau), 0, -(dt/tau)*zd]; A[3] = [0, 0, 1, 0]
    else:
        a11, a12, a21, a22, b1, b2 = vs.servo2_coeffs(p["wn"], p["zeta"], dt)
        A[2] = [0, z - a11, -a12, -b1*zd]
        A[3] = [0, -a21, z - a22, -b2*zd]
    x = np.linalg.solve(A, b)
    return S + (z*x[1] if legacy else x[1])           # legacy: 관절각[k+1]과 짝지어 기록


def continuous_residual(f, p):
    """연속시간 교재식: (1 − F_v·G·e^{−sT}) / (1 + G·e^{−sT}·(Kp + Kd·s)), G = 1/(τs+1)."""
    s = 2j*math.pi*f
    G = 1/(p["tau"]*s + 1)
    D = cmath.exp(-s*p["delay_steps"]*DT) if False else 1.0
    Fv = p["ff"]*((1 + p["tau"]*s) if p["ff_mode"] == "ideal" else 1.0)
    return (1 - Fv*G*D)/(1 + G*D*(p["kp"] + p["kd"]*s))


def continuous_residual_delay(f, p, T):
    s = 2j*math.pi*f
    G = 1/(p["tau"]*s + 1); D = cmath.exp(-s*T)
    Fv = p["ff"]*((1 + p["tau"]*s) if p["ff_mode"] == "ideal" else 1.0)
    return (1 - Fv*G*D)/(1 + G*D*(p["kp"] + p["kd"]*s))


def sim_single_axis(p, f, A=2.0, T=120.0, dt=DT, settle=60.0):
    t, th, om = sine_input(f, A, T, dt)
    z0 = np.zeros_like(t)
    out = vs.run(th, z0, om, z0, p, dt=dt)
    m = t >= settle
    return fit_amp(t[m], out["plate_roll"][m], f)/A


print("=" * 78)
print("verified_sim.py 식별 검증  (dt = %.3f s, 50 Hz)" % DT)
print("=" * 78)

# V1 플랜트 구조 (그림 12.13, P2 = 1): 상판각 − 선박각 = 관절각
t, th, om = sine_input(0.15, 3.0, 20.0, DT)
z0 = np.zeros_like(t)
o = vs.run(th, z0, om, z0, vs.params(gyro_noise=0.05, acc_noise=0.1, gyro_bias=0.2))
err = np.max(np.abs(o["plate_roll"] - o["ship_roll"] - o["joint_roll"]))
report("V1 플랜트: 상판각 = 선박각 + 관절각 (A&M 그림 12.13, P2=1)", err < 1e-12, f"최대 차이 {err:.1e} (허용 1e-12)")

# V2 1차 서보 ZOH: j(nτ) = 1 − e^(−n)  (dt와 무관하게 정확)
for model in ("zoh1", "euler1"):
    for dt in (0.02, 0.01):
        p = ideal(tau=0.1, servo_model=model)
        st = vs.new_state((0, 0)); n_tau = round(0.1/dt)
        vals = []
        for k in range(3*n_tau):
            # 제어기 대신 명령 1을 직접 넣기 위해 kp 등을 0, ff=−1, 선박각 1로 둔다 → cmd = +1
            vs.step(st, {"roll": 1.0, "pitch": 0.0, "roll_rate": 0.0, "pitch_rate": 0.0},
                    dict(p, ff=-1.0, kp=0.0, kd=0.0, alpha=0.0), True, 0.0, dt)
            if (k+1) % n_tau == 0:
                vals.append(st["roll"]["joint"])
        exact = [1 - math.exp(-n) for n in (1, 2, 3)]
        e = max(abs(a-b) for a, b in zip(vals, exact))
        if model == "zoh1":
            report(f"V2 1차 서보 ZOH, dt={dt}: j(nτ)=1−e^(−n)", e < 1e-12,
                   f"코드 {[round(v, 6) for v in vals]} vs 해석 {[round(v, 6) for v in exact]}, 최대오차 {e:.1e}")
        else:
            print(f"   (참고) 기존 오일러, dt={dt}: {[round(v, 4) for v in vals]} vs 해석 {[round(v, 4) for v in exact]}"
                  f" → 오차 {e:.3f}  ← 기존 앱이 근사였다는 증거")

# V3 2차 서보: 오버슈트, 피크 시간
p = ideal(servo_model="zoh2", wn=2*math.pi*3, zeta=0.3)
dt = 0.0005
st = vs.new_state((0, 0)); js = []
for k in range(int(1.0/dt)):
    vs.step(st, {"roll": 1.0, "pitch": 0.0, "roll_rate": 0.0, "pitch_rate": 0.0},
            dict(p, ff=-1.0, kp=0.0, kd=0.0, alpha=0.0), True, 0.0, dt)
    js.append(st["roll"]["joint"])
js = np.array(js); k = int(np.argmax(js))
z_, wn = 0.3, 2*math.pi*3
Mp = math.exp(-math.pi*z_/math.sqrt(1-z_**2)); tp = math.pi/(wn*math.sqrt(1-z_**2))
report("V3 2차 서보 (ζ=0.3, 3 Hz): 오버슈트·피크시간", abs(js[k]-1-Mp) < 1e-4 and abs((k+1)*dt-tp) < dt,
       f"오버슈트 코드 {100*(js[k]-1):.3f}% vs 해석 {100*Mp:.3f}%, 피크 {(k+1)*dt:.4f}s vs {tp:.4f}s")

# V4 가속도계 항등식: atan2(회전된 비력) = θ + atan(a/g)
rng = np.random.default_rng(0); e = 0.0
for _ in range(2000):
    th_, a_ = rng.uniform(-30, 30), rng.uniform(-5, 5)
    e = max(e, abs(vs.accel_tilt_deg(th_, a_) - (th_ + math.degrees(math.atan(a_/vs.G)))))
report("V4 가속도계: atan2(f_y, f_z) = θ + atan(a_h/g) (수평가속 오염)", e < 1e-9, f"무작위 2000개 최대 차이 {e:.1e}°")

# V5 보완필터 바이어스 정상 오차 α·b·dt/(1−α)
for al in (0.99, 0.987):
    p = vs.params(alpha=al, gyro_bias=0.3); st = vs.new_state((0, 0)); st["roll"]["base_bias"] = 1.0
    for k in range(int(200/DT)):
        r = vs.step(st, {"roll": 0, "pitch": 0, "roll_rate": 0, "pitch_rate": 0}, p, False, 0.0)
    ex = al*0.3*DT/(1-al)
    report(f"V5 보완필터 바이어스 오차 (α={al})", abs(r["est_roll"]-ex) < 1e-9,
           f"코드 {r['est_roll']:.6f}° vs 해석 {ex:.6f}°")

# V6 보완필터 오염 통과율 (1−α)/|1−α·e^(−jωdt)|
for al in (0.99, 0.987):
    p = vs.params(alpha=al); st = vs.new_state((0, 0)); ts, es = [], []
    for k in range(int(300/DT)):
        r = vs.step(st, {"roll": 0, "pitch": 0, "roll_rate": 0, "pitch_rate": 0}, p, False, 1.0)
        ts.append(r["time"]); es.append(r["est_roll"])
    ts, es = np.array(ts), np.array(es); m = ts > 100
    amp = fit_amp(ts[m], es[m], 0.23)
    ex = (1-al)/abs(1 - al*cmath.exp(-1j*2*math.pi*0.23*DT))
    report(f"V6 보완필터 오염 통과율 0.23 Hz (α={al})", abs(amp-ex)/ex < 1e-6, f"코드 {amp:.6f} vs 해석 {ex:.6f}")

# V7 닫힌루프 전체: 시간 적분 = z 영역 해석해 (모든 서보·지연·FF 방식)
cases = [dict(servo_model="zoh1", delay_steps=0), dict(servo_model="zoh1", delay_steps=2),
         dict(servo_model="zoh1", delay_steps=0, ff_mode="ideal"), dict(servo_model="euler1", delay_steps=0),
         dict(servo_model="zoh2", delay_steps=1), dict(servo_model="zoh1", delay_steps=0, ff=0.6),
         dict(servo_model="euler1", timing="legacy"), dict(servo_model="zoh2", timing="legacy")]
for c in cases:
    for f in (0.1, 0.25):
        p = ideal(**c)
        sim = sim_single_axis(p, f)
        an = abs(phasor_residual(f, p, DT))
        report(f"V7 닫힌루프 {c}, {f} Hz", abs(sim-an)/an < 1e-6, f"시뮬 {sim:.7f} vs 해석 {an:.7f}")

# V8 dt→0 이면 연속시간 교재식으로 수렴 (지연 시간 T 고정)
print("-" * 78)
print("V8 dt → 0 수렴: 이산 해석해(=시뮬과 일치 확인됨) → 연속 교재식")
for c, T in ((dict(ff_mode="static"), 0.0), (dict(ff_mode="static"), 0.04), (dict(ff_mode="ideal"), 0.0)):
    line = []
    for dt in (0.02, 0.005, 0.001, 0.0002):
        p = ideal(servo_model="zoh1", delay_steps=int(round(T/dt)), **c)
        line.append(abs(phasor_residual(0.15, p, dt)))
    cont = abs(continuous_residual_delay(0.15, ideal(**c), T))
    ok = abs(line[-1]-cont) < 0.02*max(cont, 1e-3) + 2e-4
    report(f"V8 {c}, 지연 {T*1000:.0f} ms, 0.15 Hz", ok,
           "dt=0.02/0.005/0.001/0.0002 → " + ", ".join(f"{v:.4f}" for v in line) + f"  | 연속식 {cont:.4f}")

# V9 DC 잔차 (1−Kff)/(1+Kp)
for kff in (0.6, 0.9, 1.0):
    p = ideal(ff=kff); st = vs.new_state((2.0, 0))
    for k in range(int(60/DT)):
        r = vs.step(st, {"roll": 2.0, "pitch": 0, "roll_rate": 0, "pitch_rate": 0}, p)
    ex = 2.0*(1-kff)/(1+p["kp"])
    report(f"V9 정상상태 잔차 (Kff={kff})", abs(r["plate_roll"]-ex) < 1e-9, f"코드 {r['plate_roll']:.9f}° vs 해석 {ex:.9f}°")

# V10 이상적 피드포워드 F_v = 1/P1 (식 12.13)의 효과
print("-" * 78)
for f in (0.1, 0.2):
    a = abs(phasor_residual(f, ideal(ff_mode="static"), DT))
    b = abs(phasor_residual(f, ideal(ff_mode="ideal"), DT))
    print(f"   V10 (참고) {f} Hz 잔차: 정적 Kff=1 → {a:.4f},  이상적 F_v=1+τs → {b:.5f}")


# V11 기존 앱과 일치 (legacy 설정)
def legacy_check(app_path):
    import types
    src = open(app_path, encoding="utf-8").read()
    cut = src.index("st.set_page_config(")
    st_ = types.ModuleType("streamlit"); st_.delta_generator = types.SimpleNamespace(DeltaGenerator=object)
    go = types.ModuleType("plotly.graph_objects"); sub = types.ModuleType("plotly.subplots")
    sub.make_subplots = lambda *a, **k: None
    pl = types.ModuleType("plotly"); pl.graph_objects = go
    sys.modules.update({"streamlit": st_, "plotly": pl, "plotly.graph_objects": go, "plotly.subplots": sub})
    ns = {"__name__": "appmod"}
    exec(compile(src[:cut], "app", "exec"), ns)
    for servo2 in (False, True):
        pa = dict(ff=1.0, kp=1.27, kd=0.02, alpha=0.987, tau=0.1, rate=60.0, limit=15.0, gyro_noise=0.05,
                  gyro_bias=0.3, acc_noise=0.2, servo2=servo2, wn=2*math.pi*3, zeta=0.3)
        pv = vs.params(**{k: v for k, v in pa.items() if k != "servo2"},
                       servo_model="zoh2" if servo2 else "euler1", delay_steps=0, ff_mode="static",
                       timing="legacy")
        a = ns["new_sim_state"]((1.0, -0.5), seed=11); b = vs.new_state((1.0, -0.5), seed=11)
        e = 0.0
        for k in range(3000):
            tt = k*DT
            m = {"roll": 4*math.sin(0.9*tt), "pitch": 3*math.sin(0.7*tt+1), "roll_rate": 3.6*math.cos(0.9*tt),
                 "pitch_rate": 2.1*math.cos(0.7*tt+1), "ax": 0.3*math.sin(1.3*tt), "ay": 0.4*math.cos(1.1*tt)}
            ra = ns["control_step"](a, m, pa, True, 1.0, DT); rb = vs.step(b, m, pv, True, 1.0, DT)
            e = max(e, *(abs(ra[c] - rb[c]) for c in ("plate_roll", "plate_pitch", "est_roll", "joint_pitch")))
        report(f"V11 기존 앱 control_step 과 일치 ({'2차' if servo2 else '1차 오일러'} 서보, 노이즈·바이어스·오염 포함)",
               e < 1e-9, f"60초 최대 차이 {e:.1e}° → 기존 결과(0.497, 0.383)를 이 엔진으로 재현 가능")


# V14 바이어스 추정 (Mahony 외 2005 부록 A 식 22·23의 이산형, verified_sim B9)
print("-" * 78)
#  (a) 끄면(ki=0) 기존 엔진과 비트 단위로 같다 — V5·V7이 그대로 통과하는 것으로 확인
#  (b) 상수 바이어스의 정상 오차 → 0 (적분기의 최종값 정리), 추정값 b̂ → 실제 바이어스
for al, ki in ((0.987, 0.01), (0.998, 0.005)):
    p = vs.params(alpha=al, ki=ki, gyro_bias=0.3); st = vs.new_state((0, 0)); st["roll"]["base_bias"] = 1.0
    for k in range(int(1500/DT)):
        r = vs.step(st, {"roll": 0, "pitch": 0, "roll_rate": 0, "pitch_rate": 0}, p, False, 0.0)
    report(f"V14 바이어스 추정 정상 오차 → 0 (α={al}, ki={ki})", abs(r["est_roll"]) < 1e-6 and abs(st["roll"]["base_bhat"]-0.3) < 1e-6,
           f"추정각 오차 {r['est_roll']:.2e}° (끄면 {al*0.3*DT/(1-al):.4f}°), b̂ = {st['roll']['base_bhat']:.6f}°/s (실제 0.3)")
#  (c) 닫힌루프 전체: 시간 적분 = z 영역 해석해 (바이어스 추정 포함)
for c in (dict(servo_model="zoh1", delay_steps=1, alpha=0.998, ki=0.005),
          dict(servo_model="zoh2", delay_steps=1, alpha=0.996, ki=0.01),
          dict(servo_model="zoh1", delay_steps=0, alpha=0.998, ki=0.005, ff_mode="ideal")):
    for f in (0.05, 0.2):
        p = ideal(**c)
        sim = sim_single_axis(p, f, T=900.0, settle=600.0)
        an = abs(phasor_residual(f, p, DT))
        report(f"V14 닫힌루프 + 바이어스 추정 {c}, {f} Hz", abs(sim-an)/an < 1e-6, f"시뮬 {sim:.7f} vs 해석 {an:.7f}")

# V15 물리 기반 선박 운동 모델 (sea_state.py)
print("-" * 78)
import sea_state as ssm
_P = ssm.default_params(); _C = ssm.coefficients(_P)
#  (a) 긴 파도 정적 극한: 롤/파경사 → 1 (정횡), 피치/파경사 → 1 (선수)  — 선박이 수면 기울기를 그대로 따라감
_r = ssm.rao_curves(dict(_P, U_kn=0.0), 90.0, [2000.0])["roll_per_slope"][0]
_q = ssm.rao_curves(dict(_P, U_kn=0.0), 0.0, [2000.0])["pitch_per_slope"][0]
report("V15 긴 파도 정적 극한 (롤·피치 / 파경사 → 1)", abs(_r-1) < 1e-3 and abs(_q-1) < 1e-3, f"롤 {_r:.5f}, 피치 {_q:.5f}")
#  (b) 상자형 수선면 인자 F(x) = 3(sin x − x cos x)/x³ = [∫ y·sin(k y) dy] / [k ∫ y² dy]  (수치 적분과 대조)
_e = 0.0
for x in (0.05, 0.3, 1.0, 2.5, 6.0):
    yy = np.linspace(-0.5, 0.5, 20001); kk = 2*x            # B = 1, x = kB/2
    num = np.trapezoid(yy*np.sin(kk*yy), yy)/(kk*np.trapezoid(yy*yy, yy))
    _e = max(_e, abs(num - ssm.box_factor(x)))
report("V15 수선면 평균 인자 F(x) = 수치 적분", _e < 1e-7, f"최대 차이 {_e:.1e}")
#  (c) 운동방정식 시간 적분(RK4, dt 0.005 s) = 정상해 합 (같은 방정식을 두 방법으로)
for beta, U in ((90.0, 0.0), (45.0, 10.0), (150.0, 10.0)):
    comps = (np.array([0.07, 0.11]), np.array([1.0, 0.6]), np.array([0.3, 1.9]), np.array([0.0, 0.2]))
    tm = ssm.component_terms(comps, beta, dict(_P, U_kn=U), _C)
    dt = 0.005; t = np.arange(0, 900, dt)
    # 입력 u(t) = 유효 파경사 (rad) = Σ Re[i·s·e^{i(−ωe t + φ)}]
    u_r = (1j*tm["s_roll"][None, :]*np.exp(1j*(-tm["we"][None, :]*t[:, None] + tm["ph"][None, :]))).real.sum(1)
    u_p = (1j*tm["s_pitch"][None, :]*np.exp(1j*(-tm["we"][None, :]*t[:, None] + tm["ph"][None, :]))).real.sum(1)
    xr, _ = ssm.integrate_sdof(u_r, _C["w44"], _C["z44"], dt); xp, _ = ssm.integrate_sdof(u_p, _C["w55"], _C["z55"], dt)
    m = t > 600; an = ssm.response(t[m], tm)
    er = np.max(np.abs(np.degrees(xr[m]) - an["roll"]))/np.max(np.abs(an["roll"]))
    ep = np.max(np.abs(np.degrees(xp[m]) - an["pitch"]))/max(np.max(np.abs(an["pitch"])), 1e-12)
    report(f"V15 운동방정식 시간 적분 = 정상해 (파향 {beta:g}°, 선속 {U:g} kn)", er < 1e-5 and ep < 1e-5, f"상대 오차 롤 {er:.1e}, 피치 {ep:.1e}")
#  (d) 자유 감쇠: 주기 2π/ωd, 대수감쇠율 → ζ
t = np.arange(0, 200, 0.001); x, _ = ssm.free_decay(t, 5.0, _C["w44"], _C["z44"])
Td = ssm.zero_cross_period(t, x, demean=False); _dl, _zd = ssm.log_decrement(t, x)
Tex = 2*math.pi/(_C["w44"]*math.sqrt(1-_C["z44"]**2))
report("V15 자유 감쇠 시험: 감쇠 주기·감쇠비", abs(Td-Tex)/Tex < 1e-5 and abs(_zd-_C["z44"]) < 1e-5,
       f"주기 {Td:.4f} s (이론 {Tex:.4f}), ζ {_zd:.5f} (입력 {_C['z44']:.5f})")
#  (e) 롤 주기 ↔ GM (IMO 식) 왕복, 그리고 부가관성 자동 결정으로 롤 고유주기 = 실측 13.5 s
gm = ssm.gm_from_roll_period(13.5, 23.25, 8.5, 133.53); Tb = ssm.roll_period_from_gm(gm, 23.25, 8.5, 133.53)
report("V15 IMO 롤 주기 식 왕복 + 모델 롤 고유주기 = 실측", abs(Tb-13.5) < 1e-12 and abs(_C["T44"]-13.5) < 1e-9,
       f"GM {gm:.3f} m → T {Tb:.6f} s, 모델 T44 {_C['T44']:.6f} s")
#  (f) 각속도·각가속도 = 각도의 수치 미분
tm = ssm.component_terms(ssm.wave_components_phys(9.0, 3.0, 48, seed=5), 60.0, _P, _C)
t = np.arange(0, 60, 0.001); r = ssm.response(t, tm)
dr = np.gradient(r["roll"], t); da = np.gradient(r["roll_rate"], t)
e1 = np.max(np.abs(dr[5:-5]-r["roll_rate"][5:-5]))/np.max(np.abs(r["roll_rate"])); e2 = np.max(np.abs(da[5:-5]-r["roll_acc"][5:-5]))/np.max(np.abs(r["roll_acc"]))
report("V15 각속도·각가속도 = 각도 미분", e1 < 1e-5 and e2 < 1e-5, f"상대 오차 {e1:.1e}, {e2:.1e}")
#  (참고) 실측 보정 결과
for (lo, hi), n, tp, rm, pm in ssm.AKADEMIK_MEASURED["rms_by_hs"]:
    a_, b_ = ssm.rms_expected(0.5*(lo+hi), tp, 0.0, _P, headings=range(0, 360, 30))
    print(f"   V15 (참고) Hs {lo:g}~{hi:g} m: 롤 RMS 실측 {rm:.2f}° / 모델 {a_:.2f}°,  피치 실측 {pm:.2f}° / 모델 {b_:.2f}°")

if len(sys.argv) > 1:
    legacy_check(sys.argv[1])


# V16 서보 불감대 (verified_sim B10). 끄면(deadband=0) 이전 엔진과 같다는 것은 V1~V15가 그대로 통과하는 것으로 확인.
print("-" * 78)
_db = 0.27
#  (a) 불감대보다 작은 명령에는 안 움직이고, 큰 명령은 그대로 따라간다 (정지한 배, 노이즈 없음, FF만)
for tilt, expect in ((0.20, 0.0), (0.30, -0.30)):
    p = ideal(servo_model="zoh1", delay_steps=0, kp=0.0, kd=0.0, alpha=0.9, deadband=_db); st = vs.new_state((tilt, 0))
    for k in range(int(20/DT)):
        vs.step(st, {"roll": tilt, "pitch": 0, "roll_rate": 0, "pitch_rate": 0}, p, True, 0.0)
    report(f"V16 불감대 {_db}°: 선박 기울기 {tilt}° → 관절각 {expect}°", abs(st["roll"]["joint"]-expect) < 1e-9,
           f"관절각 {st['roll']['joint']:.9f}°")
#  (b) 닫힌루프(지연 1, 바이어스 추정 포함)에서 항상 |명령 − 서보가 붙잡은 명령| ≤ 불감대, 붙잡은 명령은 불감대보다 크게만 바뀐다
p = ideal(servo_model="zoh1", delay_steps=1, alpha=0.998, ki=0.005, deadband=_db); st = vs.new_state((0, 0), 3)
_gap = 0.0; _minjump = 1e9; _held = 0.0; _prevcmd = 0.0
for k in range(int(300/DT)):
    t_ = k*DT; w_ = 2*math.pi*0.08
    r = vs.step(st, {"roll": 6*math.sin(w_*t_), "pitch": 0, "roll_rate": 6*w_*math.cos(w_*t_), "pitch_rate": 0}, p, True, 0.0)
    h = st["roll"]["u_held"]
    _gap = max(_gap, abs(_prevcmd - h))            # 지연 1샘플: 서보에 들어간 명령은 직전 스텝의 cmd
    if h != _held:
        _minjump = min(_minjump, abs(h - _held)); _held = h
    _prevcmd = r["cmd_roll"]
report("V16 불감대 성질: |명령 − 붙잡은 명령| ≤ 불감대, 바뀔 때는 불감대보다 크게", _gap <= _db + 1e-12 and _minjump > _db,
       f"최대 간격 {_gap:.6f}° (≤ {_db}), 가장 작은 변화 {_minjump:.6f}° (> {_db})")


def batch_check(app_path):
    import os, types
    import pandas as pd
    src = open(app_path, encoding="utf-8").read(); cut = src.index("st.set_page_config(")
    st_ = types.ModuleType("streamlit"); st_.delta_generator = types.SimpleNamespace(DeltaGenerator=object)
    go = types.ModuleType("plotly.graph_objects"); sub = types.ModuleType("plotly.subplots"); sub.make_subplots = lambda *a, **k: None
    pl = types.ModuleType("plotly"); pl.graph_objects = go
    sys.modules.update({"streamlit": st_, "plotly": pl, "plotly.graph_objects": go, "plotly.subplots": sub})
    ns = {"__name__": "newapp", "__file__": os.path.abspath(app_path)}
    exec(compile(src[:cut], "app", "exec"), ns)
    t = np.arange(0, 240, 1.0)
    seg = pd.DataFrame({"elapsed_s": t, "ship_roll": 3*np.sin(2*np.pi*0.11*t) + np.sin(2*np.pi*0.27*t),
                        "ship_pitch": 1.5*np.sin(2*np.pi*0.09*t + 1)})
    seg["timestamp"] = pd.Timestamp("2017-01-01", tz="UTC") + pd.to_timedelta(t, unit="s")
    prm = dict(ff=1.0, kp=1.27, kd=0.02, alpha=0.987)
    base = dict(tau=0.1, rate=60.0, limit=15.0, gyro_noise=0.3, gyro_bias=0.3, acc_noise=0.5, accel_disturb=1.0,
                wn=2*math.pi*3, zeta=0.3)
    for name, kw in [("1차 ZOH, 지연 0", dict(servo2=False, servo_model="zoh1", delay_steps=0)),
                     ("1차 ZOH, 지연 3", dict(servo2=False, servo_model="zoh1", delay_steps=3)),
                     ("2차, 지연 1", dict(servo2=True, servo_model="zoh2", delay_steps=1)),
                     ("기존 앱 재현", dict(servo2=False, servo_model="euler1", delay_steps=0, timing="legacy"))]:
        r = ns["consistency_check"](seg, prm, dict(base, **kw))
        d = float(r["차이(%)"].max())
        report(f"V13 새 앱 튜닝 루프 = 실시간 루프 ({name}, 노이즈·바이어스·오염 포함)", d < 1e-6,
               f"RMS비 {r['튜닝 평가 RMS비'].iloc[0]:.6f} vs {r['실시간 RMS비'].iloc[0]:.6f}, 차이 {d:.1e}%")
    # V15 실시간 가상 모드(virtual_motion)와 일괄 계산(virtual_window)이 같은 물리 운동을 만드는지
    P_ = ns["phys"].default_params(); C_ = ns["phys"].coefficients(P_)
    w_ = ns["virtual_window"](3.25, 9.0, 0, 60.0, 1.0, 70.0, phys_p=P_)
    comps = ns["phys"].wave_components_phys(9.0, 3.25, ns["PHYS_COMPONENTS"], seed=123)
    tm = ns["phys"].component_terms(comps, 70.0, P_, C_)
    e = 0.0
    for k in range(0, len(w_["t"]), 97):
        mo = ns["virtual_motion"](w_["t"][k], comps, 70.0, 1.0, [], tm, C_, P_["imu_h"])
        e = max(e, abs(mo["roll"] - w_["ship"][0][k]), abs(mo["pitch"] - w_["ship"][1][k]), abs(mo["roll_rate"] - w_["rate"][0][k]),
                abs(vs.accel_tilt_deg(0.0, mo["ay"]) - w_["acc"][0][k]), abs(vs.accel_tilt_deg(0.0, -mo["ax"]) - w_["acc"][1][k]))
    report("V15 실시간 가상 모드 = 일괄 계산 (물리 모델, 각도·각속도·가속도 오염)", e < 1e-9, f"최대 차이 {e:.1e}")
    for name, kw in [("1차 ZOH, 지연 1, kᵢ 0.005", dict(servo2=False, servo_model="zoh1", delay_steps=1, ki=0.005)),
                     ("2차, 지연 2, kᵢ 0.01", dict(servo2=True, servo_model="zoh2", delay_steps=2, ki=0.01))]:
        r = ns["consistency_check"](seg, dict(prm, alpha=0.998), dict(base, **kw))
        d = float(r["차이(%)"].max())
        report(f"V14 새 앱 튜닝 루프 = 실시간 루프 ({name}, α 0.998)", d < 1e-6,
               f"RMS비 {r['튜닝 평가 RMS비'].iloc[0]:.6f} vs {r['실시간 RMS비'].iloc[0]:.6f}, 차이 {d:.1e}%")
    # V16 불감대: 문턱(불연속) 요소라 10⁻¹⁶ 수준의 반올림 차이가 수십 초 뒤 문턱 판단 시점을 바꾼다(초기값 민감성).
    #   그래서 (a) 같은 입력 배열로 처음 20초는 완전히 같은지, (b) 240초 전체 RMS는 통계적으로 같은지(1% 이내) 두 가지로 본다.
    inp = ns["window_inputs"](seg.assign(roll_rate=np.gradient(seg["ship_roll"], t), pitch_rate=np.gradient(seg["ship_pitch"], t)))
    cut_ = lambda n: {k: (v[..., :n] if isinstance(v, np.ndarray) else v) for k, v in inp.items()}
    for name, kw in [("1차 ZOH, 지연 1, kᵢ 0.005, 불감대 0.27°", dict(servo2=False, servo_model="zoh1", delay_steps=1, ki=0.005, deadband=0.27)),
                     ("2차, 지연 2, 불감대 0.5°", dict(servo2=True, servo_model="zoh2", delay_steps=2, deadband=0.5))]:
        fx = dict(base, accel_disturb=0.0, **kw); pp = dict(prm, alpha=0.998)
        sim = ns["new_sim_state"]((inp["ship"][0, 0], inp["ship"][1, 0]), seed=77); rows = []
        for k in range(inp["t"].size):
            rows.append(ns["control_step"](sim, {"roll": inp["ship"][0, k], "pitch": inp["ship"][1, k], "roll_rate": inp["rate"][0, k],
                                                 "pitch_rate": inp["rate"][1, k]}, dict(pp, **fx), True, 0.0, DT))
        live = pd.DataFrame(rows)
        def gap(n):
            m = ns["simulate_batch"]([cut_(n)], [77], [pp], fx)
            return max(abs(m[f"{a}_rms"][0, 0] - float(np.sqrt(np.mean(live[f"plate_{a}"].to_numpy()[:n]**2))))
                       / float(np.sqrt(np.mean(live[f"plate_{a}"].to_numpy()[:n]**2))) for a in ("roll", "pitch"))
        g20, gall = gap(1000), gap(inp["t"].size)
        report(f"V16 새 앱 튜닝 루프 = 실시간 루프 ({name}): 처음 20초 완전 일치", g20 < 1e-9, f"상판 RMS 상대 차이 {g20:.1e}")
        report(f"V16 새 앱 튜닝 루프 ≈ 실시간 루프 ({name}): 240초 RMS 1% 이내", gall < 1e-2, f"상판 RMS 상대 차이 {gall:.1e} (반올림 차이가 문턱에서 커진 것)")


if len(sys.argv) > 2:
    batch_check(sys.argv[2])

print("-" * 78)
print("V12 (참고) 대표 조건에서 RMS비 변화: 선박 0.12+0.2 Hz 혼합, 노이즈·바이어스, 가속도 오염 1°")
t = np.arange(int(600/DT))*DT
roll = 3*np.sin(2*math.pi*0.12*t) + 1.5*np.sin(2*math.pi*0.2*t+0.5)
rr = 3*2*math.pi*0.12*np.cos(2*math.pi*0.12*t) + 1.5*2*math.pi*0.2*np.cos(2*math.pi*0.2*t+0.5)
pitch = 0.6*roll[::-1].copy(); prr = -0.6*rr[::-1].copy()
sens = dict(gyro_noise=0.05, gyro_bias=0.3, acc_noise=0.2)
for name, kw in [("기존 앱과 같음 (euler, 시점 혼합)", dict(servo_model="euler1", timing="legacy")),
                 ("시점 일치만 고침", dict(servo_model="euler1", timing="consistent")),
                 ("시점 일치 + ZOH 서보", dict(servo_model="zoh1")),
                 ("+ 지연 1샘플(20 ms)", dict(servo_model="zoh1", delay_steps=1)),
                 ("+ 지연 3샘플(60 ms)", dict(servo_model="zoh1", delay_steps=3))]:
    vals = [vs.rms_ratio(vs.run(roll, pitch, rr, prr, vs.params(**sens, **kw), seed=sd, accel_disturb=1.0))[0]
            for sd in (1, 2, 3)]
    print(f"   {name:<28s} RMS비 {np.mean(vals):.4f}  (시드 3개: {', '.join(f'{v:.4f}' for v in vals)})")

print("=" * 78)
n_ok = sum(ok for _, ok in results)
print(f"결과: {n_ok}/{len(results)} PASS")
