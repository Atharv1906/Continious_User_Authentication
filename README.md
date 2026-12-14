# Continuous User Authentication using Mobile Sensor Data

A simple, beginner-friendly project that continuously decides whether the person
holding a phone is the real owner, using accelerometer, gyroscope and touch
behaviour.

## Architecture

```
  ┌──────────────┐    ┌────────────┐    ┌───────────────┐
  │  Sensors +   │──▶ │  Windowing │──▶ │  Feature      │
  │  Touch data  │    │  5s / 50%  │    │  extraction   │
  └──────────────┘    └────────────┘    └──────┬────────┘
                                               │
                                               ▼
  ┌──────────────┐    ┌────────────┐    ┌───────────────┐
  │  Streamlit   │◀── │  Trust     │◀── │  RandomForest │
  │  dashboard   │    │  engine    │    │  (owner vs.   │
  │  (LOCK/PIN)  │    │  EMA 0.7   │    │   others)     │
  └──────────────┘    └────────────┘    └───────────────┘
```

## Setup

```bash
pip install -r requirements.txt
```

## Run order

```bash
python src/generate_data.py          # synthesise 10 users x 8 sessions
python src/features.py               # 5s windows -> features.csv
python src/train.py --owner user_0   # train RF/SVM/MLP, keep best
python src/evaluate.py --owner user_0 # metrics, ROC, confusion, impostor time
streamlit run app.py                 # live demo
```

## What each file does

| File | Purpose |
| --- | --- |
| `src/generate_data.py` | Synthetic accelerometer/gyroscope/touch for 10 users |
| `src/features.py` | Cut sessions into 5-second windows and compute features |
| `src/train.py` | Train owner-vs-others classifier, split by session |
| `src/trust_engine.py` | Exponential moving average of owner probability |
| `src/evaluate.py` | Accuracy, F1, FAR, FRR, EER, ROC-AUC, impostor-lock time |
| `app.py` | Streamlit dashboard with Live demo, Results, How-it-works |

## Limitations

- Data is **synthetic** — real behavioural data (HMOG, BBMAS) is noisier.
- Only **10 users**, no cross-device variation, no gait transitions.
- No **on-device** inference — runs on laptop CPU in Python.
- Thresholds (0.7 / 0.4) are fixed, not adapted to each user.

## Future work

- Train on real datasets (HMOG, UCI HAR, BBMAS).
- Replace hand-crafted features with **1-D CNN** or **LSTM** on raw windows.
- Export to **TensorFlow Lite** for on-device inference.
- **Adaptive thresholds** per user / per context (walking vs. sitting).
- **Federated learning** so the model trains on-device without uploading data.
