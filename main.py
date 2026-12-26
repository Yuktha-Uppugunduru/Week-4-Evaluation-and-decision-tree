"""Week 04 practical: Decision-tree evaluation and model selection."""
from pathlib import Path
import json
import numpy as np
import sklearn
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (confusion_matrix, classification_report, f1_score,
                             accuracy_score, mean_absolute_error, mean_squared_error,
                             r2_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42

def main():
    wine = load_wine()
    X, y = wine.data, wine.target
    X_train_dev, X_test, y_train_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_dev, y_train, y_dev = train_test_split(
        X_train_dev, y_train_dev, test_size=0.25, random_state=RANDOM_STATE,
        stratify=y_train_dev
    )

    # Decision trees do not require feature scaling; the pipeline documents this.
    pipe = Pipeline([("tree", DecisionTreeClassifier(random_state=RANDOM_STATE))])

    lines = [
        "WEEK 04 — DECISION TREE EVALUATION",
        f"scikit-learn version: {sklearn.__version__}",
        f"Dataset: sklearn.datasets.load_wine ({X.shape[0]} rows, {X.shape[1]} features)",
        "Split: stratified 60% train / 20% development / 20% held-out test",
        "Random state: 42",
        "Pipeline: DecisionTreeClassifier; no scaling (trees are scale-insensitive)",
        ""
    ]

    # Required depth comparison on training folds (5-fold stratified CV).
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    lines.append("DEPTH COMPARISON — 5-FOLD CV ON TRAINING PORTION")
    depth_scores = {}
    for depth in [1, 3, 5]:
        model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro")
        depth_scores[depth] = scores
        lines.append(f"max_depth={depth}: fold macro-F1={np.round(scores, 4).tolist()}, mean={scores.mean():.4f}")

    # Compare shallow and unrestricted trees on train and development.
    lines += ["", "SHALLOW VS UNRESTRICTED — FIT ON TRAIN, SCORE ON TRAIN/DEVELOPMENT"]
    comparisons = {}
    for label, depth in [("shallow (depth=1)", 1), ("unrestricted (None)", None)]:
        model = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        model.fit(X_train, y_train)
        tr = f1_score(y_train, model.predict(X_train), average="macro")
        dv = f1_score(y_dev, model.predict(X_dev), average="macro")
        comparisons[label] = {"train_macro_f1": tr, "development_macro_f1": dv}
        lines.append(f"{label}: train macro-F1={tr:.4f}; development macro-F1={dv:.4f}")

    # Small grid search using development folds within train+development data.
    lines += ["", "GRID SEARCH — DEVELOPMENT FOLDS (TRAIN + DEVELOPMENT ONLY)"]
    X_search = np.concatenate([X_train, X_dev], axis=0)
    y_search = np.concatenate([y_train, y_dev], axis=0)
    search_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    param_grid = {
        "tree__max_depth": [1, 3, 5, None],
        "tree__min_samples_leaf": [1, 2, 4]
    }
    search = GridSearchCV(pipe, param_grid, scoring="f1_macro", cv=search_cv, n_jobs=-1, refit=True)
    search.fit(X_search, y_search)
    for params, mean, std in zip(search.cv_results_["params"],
                                 search.cv_results_["mean_test_score"],
                                 search.cv_results_["std_test_score"]):
        lines.append(f"{params}: mean macro-F1={mean:.4f} (+/- {std:.4f})")
    lines.append(f"Selected configuration: {search.best_params_}; CV macro-F1={search.best_score_:.4f}")

    # The held-out test set is used exactly once, after selection.
    best = search.best_estimator_
    pred = best.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=[0, 1, 2])
    macro = f1_score(y_test, pred, average="macro")
    lines += ["", "FINAL HELD-OUT TEST EVALUATION",
              f"Accuracy: {accuracy_score(y_test, pred):.4f}",
              f"Macro F1: {macro:.4f}",
              "Confusion matrix (rows=true, columns=predicted; classes 0,1,2):",
              str(cm),
              "Per-class report:",
              classification_report(y_test, pred, target_names=wine.target_names, digits=4, zero_division=0)]

    # Explain one actual error if present.
    wrong = np.flatnonzero(y_test != pred)
    if len(wrong):
        i = int(wrong[0])
        lines.append(
            f"Example mistake: test row {i} was truly '{wine.target_names[y_test[i]]}' "
            f"but predicted '{wine.target_names[pred[i]]}'. This shows that some wine "
            "classes overlap in the measured feature space; a tree's decision boundaries "
            "do not perfectly separate every sample."
        )
    else:
        lines.append("No test mistakes occurred in this run; inspect the confusion matrix for the observed class-wise result.")

    # Separate regression-metrics example (not part of the wine classifier).
    y_true = np.array([3.0, -0.5, 2.0, 7.0])
    y_pred = np.array([2.5, 0.0, 2.0, 8.0])
    lines += ["", "SEPARATE REGRESSION METRICS EXAMPLE",
              f"y_true={y_true.tolist()}",
              f"y_pred={y_pred.tolist()}",
              f"MAE={mean_absolute_error(y_true, y_pred):.4f}",
              f"MSE={mean_squared_error(y_true, y_pred):.4f}",
              f"RMSE={np.sqrt(mean_squared_error(y_true, y_pred)):.4f}",
              f"R2={r2_score(y_true, y_pred):.4f}",
              "", "Tuning note: the final test set was not used for model selection or threshold/depth choices."]
    output = "\n".join(lines)
    (OUT / "week04_output.txt").write_text(output, encoding="utf-8")
    (OUT / "metrics.json").write_text(json.dumps({
        "split": {"train": len(y_train), "development": len(y_dev), "test": len(y_test)},
        "depth_cv_macro_f1": {str(k): [float(v) for v in vals] for k, vals in depth_scores.items()},
        "train_development_comparison": comparisons,
        "best_params": search.best_params_,
        "best_cv_macro_f1": float(search.best_score_),
        "test_accuracy": float(accuracy_score(y_test, pred)),
        "test_macro_f1": float(macro),
        "confusion_matrix": cm.tolist()
    }, indent=2), encoding="utf-8")

    # Create screenshot-style output image.
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        im = ax.imshow(cm)
        ax.set_title("Held-out Test Confusion Matrix")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_xticks([0,1,2], wine.target_names, rotation=15)
        ax.set_yticks([0,1,2], wine.target_names)
        for r in range(3):
            for c in range(3):
                ax.text(c, r, str(cm[r,c]), ha="center", va="center")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(ROOT / "screenshots" / "confusion_matrix.png", dpi=160)
        plt.close(fig)
    except Exception as exc:
        (ROOT / "screenshots" / "README.txt").write_text(f"Plot unavailable: {exc}")

    print(output)

if __name__ == "__main__":
    main()
