"""Evaluate the trained model: metrics, plots, impostor-detection time."""
import argparse
import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_curve, auc)

sys.path.insert(0, os.path.dirname(__file__))
from train import build_models, load_split, TEST_SESSIONS  # noqa: E402
from trust_engine import TrustEngine  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")
WIN_SEC = 2.5  # 5-s window with 50% overlap -> new window every 2.5 s


def eer_from_roc(fpr, tpr):
    """Equal Error Rate: point where FAR == FRR (= 1 - TPR)."""
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


def impostor_time(model, owner, df, feats):
    """Simulate impostor takeover halfway through a test session; count windows to LOCK."""
    te = df[df["session"].isin(TEST_SESSIONS)]
    owner_w = te[te["user"] == owner].reset_index(drop=True)
    others = te[te["user"] != owner].reset_index(drop=True)
    if owner_w.empty or others.empty:
        return None, None
    half = max(1, len(owner_w) // 2)
    stream = pd.concat([owner_w.iloc[:half], others.iloc[:half]], ignore_index=True)
    probs = model.predict_proba(stream[feats])[:, 1]
    te_engine = TrustEngine()
    for i, p in enumerate(probs):
        _, st, _ = te_engine.update(p)
        if i >= half and st == "LOCKED":
            n = i - half + 1
            return n, n * WIN_SEC
    return None, None


def main():
    """Produce metrics, ROC + confusion plots, model_comparison.csv, impostor time."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default="user_0")
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)

    bundle = joblib.load(os.path.join(MODELS, f"model_{args.owner}.joblib"))
    model, feats = bundle["model"], bundle["features"]
    Xtr, ytr, Xte, yte, _ = load_split(args.owner)

    pred = model.predict(Xte)
    proba = model.predict_proba(Xte)[:, 1]
    acc = accuracy_score(yte, pred)
    prec = precision_score(yte, pred)
    rec = recall_score(yte, pred)
    f1 = f1_score(yte, pred)
    cm = confusion_matrix(yte, pred)
    tn, fp, fn, tp = cm.ravel()
    far = fp / (fp + tn) if (fp + tn) else 0.0  # false accept rate
    frr = fn / (fn + tp) if (fn + tp) else 0.0  # false reject rate
    fpr, tpr, _ = roc_curve(yte, proba)
    roc_auc = auc(fpr, tpr)
    eer = eer_from_roc(fpr, tpr)

    # ROC plot
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"ROC — {args.owner}")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(RES, "roc_curve.png"), dpi=120); plt.close()

    # Confusion matrix plot
    plt.figure()
    plt.imshow(cm, cmap="Blues")
    plt.xticks([0, 1], ["other", "owner"]); plt.yticks([0, 1], ["other", "owner"])
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")
    plt.title("Confusion matrix"); plt.tight_layout()
    plt.savefig(os.path.join(RES, "confusion_matrix.png"), dpi=120); plt.close()

    # Compare three models
    rows = []
    for name, pipe in build_models().items():
        pipe.fit(Xtr, ytr)
        pr = pipe.predict(Xte)
        rows.append({"model": name,
                     "accuracy": accuracy_score(yte, pr),
                     "f1": f1_score(yte, pr),
                     "precision": precision_score(yte, pr),
                     "recall": recall_score(yte, pr)})
    pd.DataFrame(rows).to_csv(os.path.join(RES, "model_comparison.csv"), index=False)

    df = pd.read_csv(os.path.join(DATA, "features.csv"))
    n_win, secs = impostor_time(model, args.owner, df, feats)

    metrics = {"owner": args.owner, "accuracy": acc, "precision": prec,
               "recall": rec, "f1": f1, "FAR": far, "FRR": frr,
               "EER": eer, "ROC_AUC": roc_auc,
               "impostor_lock_windows": n_win,
               "impostor_lock_seconds": secs}
    pd.DataFrame([metrics]).to_csv(os.path.join(RES, "metrics.csv"), index=False)
    print("Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
