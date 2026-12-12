import warnings
warnings.filterwarnings("ignore", message="Unknown solver options")
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")  # save charts to files, don't open windows
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score,
                             confusion_matrix, classification_report)
from sklearn.inspection import permutation_importance

from data import load_glass


def make_models():
    return {
        "Majority-class baseline": DummyClassifier(strategy="most_frequent"),
        # scaler lives inside the Pipeline, so it is fit on training folds only
        "Logistic regression": Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000)),
        ]),
        "Random forest": RandomForestClassifier(
            n_estimators=500, class_weight="balanced", random_state=42),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-containers", action="store_true")
    args = parser.parse_args()

    X, y = load_glass(keep_containers=args.keep_containers)
    y = y.to_numpy()
    classes = sorted(set(y))

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    models = make_models()
    scores = {name: {"acc": [], "f1": []} for name in models}

    rf_true, rf_pred = [], []
    cm_sum = np.zeros((len(classes), len(classes)), dtype=int)
    importances = []

    print("\nRunning 5-fold CV x 5 repeats (25 folds). This takes a minute...")
    for i, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        for name, model in models.items():
            m = clone(model).fit(X_tr, y_tr)
            pred = m.predict(X_te)
            scores[name]["acc"].append(accuracy_score(y_te, pred))
            scores[name]["f1"].append(
                f1_score(y_te, pred, average="macro", zero_division=0))

            if name == "Random forest":
                rf_true.extend(y_te)
                rf_pred.extend(pred)
                cm_sum += confusion_matrix(y_te, pred, labels=classes)
                if i < 5:  # permutation importance on the first repeat's 5 test folds
                    r = permutation_importance(
                        m, X_te, y_te, scoring="f1_macro",
                        n_repeats=10, random_state=42)
                    importances.append(r.importances_mean)

    # ---- Results table ----
    print("\n=== Results (mean +/- std over 25 folds) ===")
    for name, s in scores.items():
        print(f"{name:26s} accuracy {np.mean(s['acc']):.3f} +/- {np.std(s['acc']):.3f}"
              f" | macro F1 {np.mean(s['f1']):.3f} +/- {np.std(s['f1']):.3f}")

    print("\n=== Random forest: per-class precision and recall (all folds pooled) ===")
    print(classification_report(rf_true, rf_pred, labels=classes,
                                digits=3, zero_division=0))

    # ---- Confusion matrix (black, white, gray) ----
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm_sum, cmap="Greys")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted source")
    ax.set_ylabel("True source")
    ax.set_title("Random forest confusion matrix (summed across folds)")
    for r_ in range(len(classes)):
        for c_ in range(len(classes)):
            color = "white" if cm_sum[r_, c_] > cm_sum.max() / 2 else "black"
            ax.text(c_, r_, cm_sum[r_, c_], ha="center", va="center", color=color)
    fig.tight_layout()
    fig.savefig("confusion_matrix.png", dpi=200)
    plt.close(fig)

    # ---- Permutation importance chart ----
    imp = np.array(importances)
    mean_imp, std_imp = imp.mean(axis=0), imp.std(axis=0)
    order = np.argsort(mean_imp)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.barh(np.array(X.columns)[order], mean_imp[order], xerr=std_imp[order],
            color="gray", edgecolor="black", ecolor="black")
    ax.set_xlabel("Drop in macro F1 when feature is shuffled")
    ax.set_title("Random forest permutation importance")
    fig.tight_layout()
    fig.savefig("feature_importance.png", dpi=200)
    plt.close(fig)

    print("Saved confusion_matrix.png and feature_importance.png")


if __name__ == "__main__":
    main()
