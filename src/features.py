"""Window sensor/touch data and extract features.

Each session is cut into 5-second windows with 50% overlap.
Output: data/features.csv with one row per window.
"""
import os
import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq

FS = 50
WIN_SEC = 5
WIN = WIN_SEC * FS          # 250 samples per window
STEP = WIN // 2             # 50% overlap

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def _stats(x):
    """Return 7 time-domain stats + 1 frequency stat for a 1-D signal."""
    x = np.asarray(x, dtype=float)
    mean, std = x.mean(), x.std()
    rms = np.sqrt(np.mean(x ** 2))
    # zero-crossing rate on the mean-centred signal
    zc = np.mean(np.diff(np.signbit(x - mean)).astype(int))
    # dominant FFT frequency (ignore DC bin)
    spec = np.abs(rfft(x - mean))
    freqs = rfftfreq(len(x), d=1.0 / FS)
    dom = freqs[1 + np.argmax(spec[1:])] if len(spec) > 1 else 0.0
    return [mean, std, x.min(), x.max(), rms, zc, dom]


SENSOR_COLS = ["ax", "ay", "az", "gx", "gy", "gz"]
STAT_NAMES = ["mean", "std", "min", "max", "rms", "zcr", "domfreq"]


def sensor_features(win_df):
    """Compute stats on each axis + accel/gyro magnitudes."""
    feats, names = [], []
    for c in SENSOR_COLS:
        feats += _stats(win_df[c].values)
        names += [f"{c}_{s}" for s in STAT_NAMES]
    amag = np.sqrt(win_df["ax"] ** 2 + win_df["ay"] ** 2 + win_df["az"] ** 2)
    gmag = np.sqrt(win_df["gx"] ** 2 + win_df["gy"] ** 2 + win_df["gz"] ** 2)
    feats += _stats(amag.values)
    names += [f"amag_{s}" for s in STAT_NAMES]
    feats += _stats(gmag.values)
    names += [f"gmag_{s}" for s in STAT_NAMES]
    return feats, names


def touch_features(touch_df, t_start, t_end):
    """Aggregate touch events that fall inside the window."""
    m = (touch_df["timestamp"] >= t_start) & (touch_df["timestamp"] < t_end)
    sub = touch_df[m]
    taps = sub[sub["event_type"] == "tap"]
    swipes = sub[sub["event_type"] == "swipe"]
    return [
        len(taps),
        len(swipes),
        taps["duration"].mean() if len(taps) else 0.0,
        sub["pressure"].mean() if len(sub) else 0.0,
        swipes["speed"].mean() if len(swipes) else 0.0,
        swipes["length"].mean() if len(swipes) else 0.0,
    ], ["tap_count", "swipe_count", "mean_tap_dur",
        "mean_pressure", "mean_swipe_speed", "mean_swipe_length"]


def main():
    """Build data/features.csv from sensor_data.csv and touch_data.csv."""
    sdf = pd.read_csv(os.path.join(DATA_DIR, "sensor_data.csv"))
    tdf = pd.read_csv(os.path.join(DATA_DIR, "touch_data.csv"))
    rows, colnames = [], None
    for (user, sess), g in sdf.groupby(["user", "session"], sort=False):
        g = g.reset_index(drop=True)
        t_user = tdf[(tdf["user"] == user) & (tdf["session"] == sess)]
        wid = 0
        for start in range(0, len(g) - WIN + 1, STEP):
            w = g.iloc[start:start + WIN]
            t0, t1 = w["timestamp"].iloc[0], w["timestamp"].iloc[-1]
            sf, sn = sensor_features(w)
            tf, tn = touch_features(t_user, t0, t1)
            if colnames is None:
                colnames = ["user", "session", "window_id"] + sn + tn
            rows.append([user, sess, wid] + sf + tf)
            wid += 1
    fdf = pd.DataFrame(rows, columns=colnames)
    fdf.to_csv(os.path.join(DATA_DIR, "features.csv"), index=False)
    print(f"Saved {len(fdf)} windows with {len(fdf.columns) - 3} features.")


if __name__ == "__main__":
    main()
