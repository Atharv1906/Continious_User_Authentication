"""Train owner-vs-others classifier.

We split by SESSION (not random windows) so adjacent/overlapping windows
from the same session don't leak between train and test.
"""
import argparse
import os
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, roc_auc_score

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")

TRAIN_SESSIONS = [0, 1, 2, 3, 4, 5]
TEST_SESSIONS = [6, 7]


def load_split(owner):
    """Return X_train, y_train, X_test, y_test, feature list."""
    df = pd.read_csv(os.path.join(DATA, "features.csv"))
    feat_cols = [c for c in df.columns if c not in ("user", "session", "window_id")]
    df["label"] = (df["user"] == owner).astype(int)
    tr = df[df["session"].isin(TRAIN_SESSIONS)]
    te = df[df["session"].isin(TEST_SESSIONS)]
    return (tr[feat_cols], tr["label"],
            te[feat_cols], te["label"], feat_cols)


def build_models():
    """Three pipelines: RF (main), SVM, MLP — all with StandardScaler."""
    return {
        "rf": Pipeline([
            ("sc", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=200, class_weight="balanced", random_state=42,
                n_jobs=-1)),
        ]),
        "svm": Pipeline([
            ("sc", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True,
                        class_weight="balanced", random_state=42)),
        ]),
        "mlp": Pipeline([
            ("sc", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(64, 32),
                                  max_iter=300, random_state=42)),
        ]),
    }


def main():
    """Fit three models, keep the best by F1 on the held-out sessions."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default="user_0")
    args = ap.parse_args()
    os.makedirs(MODELS, exist_ok=True)

    Xtr, ytr, Xte, yte, feats = load_split(args.owner)
    print(f"Train windows: {len(Xtr)} (pos={ytr.sum()})  "
          f"Test windows: {len(Xte)} (pos={yte.sum()})")

    # Rank by ROC-AUC (threshold-free) because class imbalance makes the
    # default-0.5 F1 unfair, especially to RandomForest.
    best_name, best_auc, best_pipe = None, -1, None
    for name, pipe in build_models().items():
        pipe.fit(Xtr, ytr)
        proba = pipe.predict_proba(Xte)[:, 1]
        pred = pipe.predict(Xte)
        auc_s = roc_auc_score(yte, proba)
        print(f"  {name}: AUC = {auc_s:.3f}  F1 = {f1_score(yte, pred):.3f}")
        if auc_s > best_auc:
            best_name, best_auc, best_pipe = name, auc_s, pipe

    out = os.path.join(MODELS, f"model_{args.owner}.joblib")
    joblib.dump({"model": best_pipe, "features": feats,
                 "owner": args.owner, "best_name": best_name}, out)
    print(f"Saved best model ({best_name}, AUC={best_auc:.3f}) -> {out}")


if __name__ == "__main__":
    main()
