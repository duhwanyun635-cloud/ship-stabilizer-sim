"""R/V Gunnerus 실측 자료(1 Hz)를 시뮬레이터의 '관찰 구간' 목록으로 바꾼다.

자료 (data/gunnerus/ 폴더):
  gunnerus_1hz.csv.gz                      — 아래 일별 기록에서 롤·피치·속도·위치만 뽑아 합친 파일 (write_compact)
  virtual/data/replay-2023-MM-DD-1hz.json  — NUC 로거 1 Hz 일별 기록 원본 (shiplab/gunnerus, CC BY-NC 4.0)
  buoy_wave_params_trial.csv               — E39 파랑 부이 10분 값 Hm0·Tp (MET Norway, NLOD/CC BY 3.0 NO)

순서: ① 일별 파일 해독 → ② 부두 구간 제외 → ③ 4분 관찰 구간으로 자르고 평균(정적 경사) 제거
      → ④ 가장 가까운 부이의 Hm0·Tp로 WMO 단계 부여 → app.py의 real_limit_by_wmo()에 그대로 넣을 수 있는 목록.
"""
from __future__ import annotations

import glob
import json
import math
import os

import numpy as np
import pandas as pd

GUNNERUS = {"name": "R/V Gunnerus", "L": 33.90, "B": 9.60, "T": 2.50, "LOA": 36.25,
            "source": "shiplab/gunnerus Main particulars — LOA 36.25 m, Lpp 33.90 m, B 9.60 m, T 2.50 m"}
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "gunnerus")
BUOY_MAX_KM = 20.0      # 이보다 먼 부이 값은 붙이지 않음
BUOY_MAX_MIN = 15.0     # 이보다 시간 차이가 큰 부이 값은 붙이지 않음
TOPICS = {"roll": "gunnerus/nav/mru/roll", "pitch": "gunnerus/nav/mru/pitch", "sog": "gunnerus/nav/gps/sog",
          "lat": "gunnerus/nav/gps/lat", "lon": "gunnerus/nav/gps/lon"}


COMPACT = "gunnerus_1hz.csv.gz"   # 일별 JSON에서 필요한 신호(롤·피치·속도·위치)만 뽑아 합친 파일 (약 2.5 MB)


def available(data_dir: str = DATA_DIR) -> bool:
    return os.path.exists(os.path.join(data_dir, COMPACT)) or \
        bool(glob.glob(os.path.join(data_dir, "virtual", "data", "replay-*-1hz.json")))


def iter_days(data_dir: str = DATA_DIR):
    """(이름, 하루치 DataFrame) 을 차례로 돌려준다. 합친 CSV가 있으면 그것을, 없으면 원본 일별 JSON을 읽는다."""
    p = os.path.join(data_dir, COMPACT)
    if os.path.exists(p):
        all_ = pd.read_csv(p, parse_dates=["timestamp"])
        for day, g in all_.groupby(all_["timestamp"].dt.date):
            g = g.reset_index(drop=True)
            g["elapsed_s"] = (g["timestamp"] - g["timestamp"].iloc[0]).dt.total_seconds()
            yield f"gunnerus-{day}", g
        return
    for f in sorted(glob.glob(os.path.join(data_dir, "virtual", "data", "replay-*-1hz.json"))):
        yield os.path.basename(f), load_day(f)


def write_compact(data_dir: str = DATA_DIR) -> str:
    """원본 일별 JSON(약 35 MB)을 합친 CSV(약 2.5 MB)로 만든다. 웹 업로드 용량 문제를 피하려고 쓴다."""
    fs = sorted(glob.glob(os.path.join(data_dir, "virtual", "data", "replay-*-1hz.json")))
    df = pd.concat([load_day(f) for f in fs], ignore_index=True)[["timestamp", "roll", "pitch", "sog", "lat", "lon"]]
    df = df.round({"roll": 2, "pitch": 2, "sog": 2, "lat": 6, "lon": 6})
    p = os.path.join(data_dir, COMPACT)
    df.to_csv(p, index=False, compression="gzip", date_format="%Y-%m-%d %H:%M:%S")
    return p


def _decode(d: dict, topic: str) -> np.ndarray:
    """변화 기록(changes) 형식을 초당 한 값 배열로 푼다 (shiplab/gunnerus virtual/README.md의 방법)."""
    e, scale = d["data"][topic], d["topics"][topic]["scale"]
    x = np.full(d["n"], np.nan)
    t = np.cumsum(e["t"])
    for k, (s, v) in enumerate(zip(t, e["v"])):
        end = t[k + 1] if k + 1 < len(t) else d["n"]
        if v is not None:
            x[s:end] = v / 10 ** scale
    return x


def load_day(path: str) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    t0 = pd.Timestamp(d["t0"]).tz_localize(None) if pd.Timestamp(d["t0"]).tzinfo else pd.Timestamp(d["t0"])
    df = pd.DataFrame({k: _decode(d, v) for k, v in TOPICS.items()})
    df["timestamp"] = t0 + pd.to_timedelta(np.arange(d["n"]) * d["dt"], unit="s")
    df["elapsed_s"] = np.arange(d["n"], dtype=float) * d["dt"]
    return df


def load_buoys(data_dir: str = DATA_DIR) -> pd.DataFrame | None:
    p = os.path.join(data_dir, "buoy_wave_params_trial.csv")
    if not os.path.exists(p):
        return None
    b = pd.read_csv(p, parse_dates=["time"])
    return b.dropna(subset=["Hm0"])


def _km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _nearest_buoy(ts, lat, lon, buoys: pd.DataFrame | None):
    if buoys is None or not np.isfinite(lat) or not np.isfinite(lon):
        return None
    best = None
    for name, g in buoys.groupby("buoy"):
        dt_min = (g["time"] - ts).abs().dt.total_seconds() / 60.0
        i = dt_min.idxmin()
        if dt_min[i] > BUOY_MAX_MIN:
            continue
        r = g.loc[i]
        km = _km(lat, lon, float(r["latitude"]), float(r["longitude"]))
        if km <= BUOY_MAX_KM and (best is None or km < best["km"]):
            best = {"buoy": name, "Hs": float(r["Hm0"]), "Tp": float(r["Tp"]), "km": km}
    return best


UPSAMPLE_DT = 0.1   # s


def _smooth_window(w: pd.DataFrame) -> pd.DataFrame:
    """1 Hz 구간을 0.1 s 간격의 매끄러운 곡선으로 바꾼다.
    - 로거는 값이 바뀔 때만 기록해 같은 값이 이어진 칸(약 16%)이 있다 → 그 칸은 빼고
    - 남은 점을 3차 스플라인으로 이어 0.1 s로 다시 뽑는다 (Gunnerus 롤 주기 약 6 s라 1 Hz 직선 보간은 꼭짓점과 각속도를 왜곡)
    - 평균(정적 경사)을 빼고, 각속도는 매끄러운 곡선의 미분."""
    from scipy.interpolate import CubicSpline
    x = np.arange(len(w), dtype=float)
    xs = np.arange(0.0, x[-1] + 1e-9, UPSAMPLE_DT)
    out = {"elapsed_s": xs, "timestamp": w["timestamp"].iloc[0] + pd.to_timedelta(xs, unit="s")}
    for src, dst in (("roll", "ship_roll"), ("pitch", "ship_pitch")):
        v = w[src].to_numpy(float).copy()
        v[np.r_[False, np.diff(v) == 0]] = np.nan
        g = np.isfinite(v)
        y = CubicSpline(x[g], v[g])(xs) if g.sum() >= 4 else np.interp(xs, x, w[src].to_numpy(float))
        out[dst] = y - y.mean()
    df = pd.DataFrame(out)
    df["roll_rate"] = np.gradient(df["ship_roll"].to_numpy(), xs)
    df["pitch_rate"] = np.gradient(df["ship_pitch"].to_numpy(), xs)
    return df


def make_gunnerus_pack(classify_sea_state, data_dir: str = DATA_DIR, window_s: int = 240,
                       max_windows: int = 160, seed_base: int = 2026) -> dict:
    """관찰 구간 목록을 만든다. classify_sea_state는 app.py의 함수(Hs → (WMO 코드, 이름))."""
    if not available(data_dir):
        raise FileNotFoundError(f"Gunnerus 자료가 없습니다: {data_dir}/{COMPACT}")
    buoys = load_buoys(data_dir)
    cands = []
    for f, day in iter_days(data_dir):
        n = len(day)
        for s in range(0, n - window_s + 1, window_s):
            w = day.iloc[s:s + window_s]
            if w[["roll", "pitch"]].isna().any().any():
                continue                                       # 기록이 끊긴 구간 제외
            moving = float(np.nanmedian(w["sog"])) if w["sog"].notna().any() else 0.0
            if moving < 0.3 and float(w["roll"].std()) < 0.15:
                continue                                       # 부두에 서 있던 구간 제외
            cands.append((f, s, w))
    if not cands:
        raise ValueError("조건에 맞는 4분 관찰 구간이 없습니다.")
    if len(cands) > max_windows:                               # 기간 전체에서 고르게
        pick = sorted(set(np.linspace(0, len(cands) - 1, max_windows).round().astype(int)))
        cands = [cands[i] for i in pick]
    items = []
    for j, (f, s, w) in enumerate(cands):
        df = _smooth_window(w)
        mid = w.iloc[len(w) // 2]
        wave = _nearest_buoy(mid["timestamp"], float(mid["lat"]), float(mid["lon"]), buoys)
        it = {"df": df, "member": f, "validation": (j % 5 == 0), "id": j, "seed": seed_base + j,
              "date": df["timestamp"].iloc[0].strftime("%Y-%m-%d"),
              "start_time": df["timestamp"].iloc[0].strftime("%H:%M:%S"),
              "sog_kn": float(np.nanmedian(w["sog"])),
              "roll_rms": float(np.sqrt(np.mean(df["ship_roll"] ** 2))),
              "pitch_rms": float(np.sqrt(np.mean(df["ship_pitch"] ** 2)))}
        if wave:
            it.update(wave_ok=True, Hs=wave["Hs"], Tp=wave["Tp"], buoy=wave["buoy"], buoy_km=wave["km"], delta_max=0.0, boundary=False)
            it["wmo"], it["wmo_name"] = classify_sea_state(wave["Hs"])
        else:
            it.update(wave_ok=False, Hs=np.nan, Tp=np.nan, buoy=None, buoy_km=np.nan, delta_max=np.nan, boundary=False,
                      wmo=None, wmo_name="파랑 자료 없음")
        items.append(it)
    return {"items": items, "n_windows": len(items), "days_used": len({it["date"] for it in items}),
            "n_wave": sum(it["wave_ok"] for it in items)}


def roll_period(data_dir: str = DATA_DIR, min_sog: float = 0.3) -> float:
    """항해 중 롤 기록 스펙트럼 첨두 주기(s). 4분 구간 스펙트럼의 평균에서 찾는다."""
    specs = []
    for _, day in iter_days(data_dir):
        for s in range(0, len(day) - 256 + 1, 256):
            w = day.iloc[s:s + 256]
            if w["roll"].isna().any() or float(np.nanmedian(w["sog"])) < min_sog:
                continue
            x = w["roll"].to_numpy(float); x = (x - x.mean()) * np.hanning(len(x))
            specs.append(np.abs(np.fft.rfft(x)) ** 2)
    if not specs:
        return float("nan")
    fr = np.fft.rfftfreq(256, 1.0); m = np.mean(specs, axis=0); band = (fr > 1 / 30) & (fr < 0.45)
    return float(1.0 / fr[band][np.argmax(m[band])])
