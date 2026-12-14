"""Synthetic sensor + touch data generator for 10 users.

Each user has a hidden behaviour profile (walking frequency, tap duration, etc.).
Profiles OVERLAP so classification is realistic (~90-96%), not 100%.
"""
import os
import numpy as np
import pandas as pd

SEED = 42
N_USERS = 10
N_SESSIONS = 8
SESSION_SECONDS = 120
FS = 50  # sensor sampling frequency (Hz)

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def make_profiles(rng):
    """Create a hidden behaviour profile per user (with deliberate overlap)."""
    profiles = []
    for i in range(N_USERS):
        profiles.append({
            "step_hz": rng.uniform(1.4, 2.4),         # walking step frequency
            "accel_amp": rng.uniform(0.8, 1.6),       # accel amplitude
            "gyro_noise": rng.uniform(0.05, 0.25),    # gyro noise level
            "tap_dur_ms": rng.uniform(80, 180),       # typical tap duration
            "pressure": rng.uniform(0.3, 0.9),        # touch pressure
            "swipe_speed": rng.uniform(200, 800),     # pixels/sec
            "swipe_length": rng.uniform(150, 500),    # pixels
        })
    return profiles


def gen_sensor_session(profile, rng):
    """Generate accel + gyro samples for one session using sine + noise."""
    n = SESSION_SECONDS * FS
    t = np.arange(n) / FS
    # random drift so sessions differ slightly even for the same user
    f = profile["step_hz"] * rng.uniform(0.95, 1.05)
    amp = profile["accel_amp"] * rng.uniform(0.9, 1.1)
    ax = amp * np.sin(2 * np.pi * f * t) + rng.normal(0, 0.08, n)
    ay = 0.5 * amp * np.sin(2 * np.pi * f * t + 0.5) + rng.normal(0, 0.08, n)
    az = 9.8 + 0.3 * amp * np.cos(2 * np.pi * f * t) + rng.normal(0, 0.08, n)
    g_noise = profile["gyro_noise"]
    gx = 0.4 * np.sin(2 * np.pi * f * t + 1.0) + rng.normal(0, g_noise, n)
    gy = 0.3 * np.cos(2 * np.pi * f * t) + rng.normal(0, g_noise, n)
    gz = rng.normal(0, g_noise, n)
    return t, ax, ay, az, gx, gy, gz


def gen_touch_session(profile, rng):
    """Generate touch events at random times within one session."""
    n_events = rng.integers(30, 60)
    times = np.sort(rng.uniform(0, SESSION_SECONDS, n_events))
    rows = []
    for ts in times:
        if rng.random() < 0.7:  # 70% taps, 30% swipes
            rows.append({
                "timestamp": ts,
                "event_type": "tap",
                "duration": max(20, rng.normal(profile["tap_dur_ms"], 25)),
                "pressure": np.clip(rng.normal(profile["pressure"], 0.1), 0, 1),
                "speed": 0.0,
                "length": 0.0,
            })
        else:
            rows.append({
                "timestamp": ts,
                "event_type": "swipe",
                "duration": max(50, rng.normal(profile["tap_dur_ms"] * 2, 50)),
                "pressure": np.clip(rng.normal(profile["pressure"], 0.1), 0, 1),
                "speed": max(50, rng.normal(profile["swipe_speed"], 100)),
                "length": max(50, rng.normal(profile["swipe_length"], 80)),
            })
    return rows


def main():
    """Produce data/sensor_data.csv and data/touch_data.csv."""
    os.makedirs(DATA_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    profiles = make_profiles(rng)
    sensor_rows, touch_rows = [], []
    for u in range(N_USERS):
        user = f"user_{u}"
        for s in range(N_SESSIONS):
            t, ax, ay, az, gx, gy, gz = gen_sensor_session(profiles[u], rng)
            for i in range(len(t)):
                sensor_rows.append((t[i], user, s, ax[i], ay[i], az[i],
                                    gx[i], gy[i], gz[i]))
            for ev in gen_touch_session(profiles[u], rng):
                ev.update({"user": user, "session": s})
                touch_rows.append(ev)
    sdf = pd.DataFrame(sensor_rows, columns=[
        "timestamp", "user", "session", "ax", "ay", "az", "gx", "gy", "gz"])
    tdf = pd.DataFrame(touch_rows)[
        ["timestamp", "user", "session", "event_type",
         "duration", "pressure", "speed", "length"]]
    sdf.to_csv(os.path.join(DATA_DIR, "sensor_data.csv"), index=False)
    tdf.to_csv(os.path.join(DATA_DIR, "touch_data.csv"), index=False)
    print(f"Saved {len(sdf)} sensor rows and {len(tdf)} touch rows.")


if __name__ == "__main__":
    main()
