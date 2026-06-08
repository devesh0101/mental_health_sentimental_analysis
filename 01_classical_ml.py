"""
01_classical_ml.py
──────────────────
Trains and evaluates 4 classical ML models on BOTH datasets:
  - Logistic Regression
  - Multinomial Naïve Bayes
  - Random Forest
  - Extra Trees Classifier

For each model × dataset:
  • Grid search CV (5-fold) on training set
  • Full evaluation on held-out test set
  • Per-class precision / recall / F1
  • 95% bootstrap confidence intervals
  • Saves pickled model + TF-IDF vectorizer

Outputs:
  outputs/stats/ml_results.json
  outputs/models/ml/<model>_<dataset>.pkl
  outputs/models/ml/<model>_<dataset>_tfidf.pkl

Usage:
  python 01_classical_ml.py
"""

import time
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import LabelEncoder

import config
import utils

config.ML_MODELS_DIR.mkdir(parents=True, exist_ok=True)
config.STATS_DIR.mkdir(parents=True, exist_ok=True)


# ── Model definitions ─────────────────────────────────────────────────────────

MODELS = {
    "LogisticRegression":     LogisticRegression(),
    "MultinomialNB":          MultinomialNB(),
    "RandomForestClassifier": RandomForestClassifier(random_state=config.RANDOM_SEED, n_jobs=-1),
    "ExtraTreesClassifier":   ExtraTreesClassifier(random_state=config.RANDOM_SEED, n_jobs=-1),
}


def train_model(
    model_name: str,
    clf,
    X_train: list,
    y_train: np.ndarray,
    X_val: list,
    y_val: np.ndarray,
    X_test: list,
    y_test: np.ndarray,
    class_names: list,
    dataset_name: str,
    label_encoder: LabelEncoder,
) -> dict:
    """
    Build a TF-IDF → classifier pipeline, run GridSearchCV,
    evaluate on test set, return a full result dict.
    """
    utils.print_header(f"{model_name}  |  {dataset_name.upper()}")

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(**config.TFIDF_PARAMS)),
        ("clf",   clf),
    ])

    # MultinomialNB requires non-negative features — TF-IDF with sublinear_tf
    # gives log(1+tf) ≥ 0 so this is safe.

    param_grid = config.ML_GRIDS.get(model_name, {})
    print(f"  Grid search ({config.CV_FOLDS}-fold CV)  params: {param_grid or 'default'}")

    t0 = time.time()

    if param_grid:
        search = GridSearchCV(
            pipe,
            param_grid,
            cv=config.CV_FOLDS,
            scoring="f1_macro",
            n_jobs=-1,
            verbose=0,
        )
        search.fit(X_train, y_train)
        best_pipe   = search.best_estimator_
        best_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
        cv_results  = {
            "best_cv_f1_macro":  round(float(search.best_score_), 4),
            "cv_scores_mean":    round(float(search.cv_results_["mean_test_score"].mean()), 4),
            "cv_scores_std":     round(float(search.cv_results_["std_test_score"].mean()), 4),
            "best_params":       best_params,
        }
        print(f"  Best CV F1 macro: {cv_results['best_cv_f1_macro']:.4f}  "
              f"Params: {best_params}")
    else:
        pipe.fit(X_train, y_train)
        best_pipe   = pipe
        cv_results  = {}
        best_params = {}

    training_time = time.time() - t0

    # ── Evaluation on test set ────────────────────────────────────────────────
    y_pred_enc = best_pipe.predict(X_test)
    # y_pred_enc are encoded integer labels
    y_pred_raw = y_pred_enc  # already ints from label-encoded y_test

    metrics = utils.compute_all_metrics(y_test, y_pred_raw, class_names)
    ci      = utils.bootstrap_ci(y_test, y_pred_raw)

    # ── Val set metrics ───────────────────────────────────────────────────────
    y_val_pred = best_pipe.predict(X_val)
    val_metrics = utils.compute_all_metrics(y_val, y_val_pred, class_names)

    result = {
        "model_name":      model_name,
        "model_type":      "ml",
        "dataset":         dataset_name,
        "split":           "test",
        # Overall metrics
        "accuracy":        metrics["accuracy"],
        "accuracy_ci":     list(ci["accuracy"]),
        "precision_macro": metrics["precision_macro"],
        "precision_weighted": metrics["precision_weighted"],
        "recall_macro":    metrics["recall_macro"],
        "recall_weighted": metrics["recall_weighted"],
        "f1_macro":        metrics["f1_macro"],
        "f1_weighted":     metrics["f1_weighted"],
        "f1_macro_ci":     list(ci["f1_macro"]),
        # Per-class
        "per_class":       metrics["per_class"],
        "confusion_matrix":metrics["confusion_matrix"],
        "class_names":     class_names,
        # Val metrics
        "val_accuracy":    val_metrics["accuracy"],
        "val_f1_macro":    val_metrics["f1_macro"],
        # CV
        "cv_results":      cv_results,
        "best_params":     best_params,
        # Predictions (needed for McNemar)
        "predictions":     y_pred_raw.tolist(),
        "true_labels":     y_test.tolist(),
        # Timing
        "training_time_s": round(training_time, 2),
    }

    utils.print_result_summary(result)

    # ── Save model ────────────────────────────────────────────────────────────
    tag = f"{model_name}_{dataset_name}"
    with open(config.ML_MODELS_DIR / f"{tag}.pkl", "wb") as f:
        pickle.dump(best_pipe, f)
    print(f"  Model saved → outputs/models/ml/{tag}.pkl")

    return result


def prepare_twitter_data():
    """Load and encode Twitter data. Returns encoded train/val/test."""
    print("\n── Preparing Twitter data...")
    train_df, val_df = utils.load_twitter_data()
    # Use validation CSV as test set (matches original paper setup)
    # Hold out 15% of train as internal val
    from sklearn.model_selection import train_test_split
    train_sub, _ = train_test_split(
        train_df, test_size=0.15,
        stratify=train_df["label"],
        random_state=config.RANDOM_SEED
    )

    le = LabelEncoder()
    le.fit(config.TWITTER_CLASSES)
    class_names = list(le.classes_)

    X_train_raw = utils.batch_preprocess(train_df["text"],  utils.preprocess_classical, "Twitter train")
    X_val_raw   = utils.batch_preprocess(val_df["text"],    utils.preprocess_classical, "Twitter val")

    y_train = le.transform(train_df["label"])
    y_val   = le.transform(val_df["label"])

    # For Twitter: train on full train, val = provided val, test = provided val
    # (Twitter doesn't have a separate held-out test; we use val as test for
    #  consistency with the original paper.)
    return X_train_raw, y_train, X_val_raw, y_val, X_val_raw, y_val, class_names, le


def prepare_mh_data():
    """Load and encode mental health splits. Returns encoded train/val/test."""
    print("\n── Preparing Mental Health data...")
    train_df, val_df, test_df = utils.load_mental_health_splits()

    le = LabelEncoder()
    le.fit(config.MH_CLASSES)
    class_names = list(le.classes_)

    X_train_raw = utils.batch_preprocess(train_df["text"], utils.preprocess_classical, "MH train")
    X_val_raw   = utils.batch_preprocess(val_df["text"],   utils.preprocess_classical, "MH val")
    X_test_raw  = utils.batch_preprocess(test_df["text"],  utils.preprocess_classical, "MH test")

    y_train = le.transform(train_df["label"])
    y_val   = le.transform(val_df["label"])
    y_test  = le.transform(test_df["label"])

    return X_train_raw, y_train, X_val_raw, y_val, X_test_raw, y_test, class_names, le


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    utils.print_header("01 — CLASSICAL ML TRAINING")

    all_results = []

    datasets = {
        "twitter":       prepare_twitter_data,
        "mental_health": prepare_mh_data,
    }

    for dataset_name, prep_fn in datasets.items():
        X_train, y_train, X_val, y_val, X_test, y_test, class_names, le = prep_fn()

        dataset_results = []
        for model_name, clf in MODELS.items():
            result = train_model(
                model_name, clf,
                X_train, y_train,
                X_val,   y_val,
                X_test,  y_test,
                class_names, dataset_name, le,
            )
            dataset_results.append(result)
            all_results.append(result)

        # ── McNemar tests within this dataset ────────────────────────────────
        print(f"\n── McNemar pairwise tests ({dataset_name}) ──")
        mcnemar_results = utils.run_all_mcnemar_tests(dataset_results)
        for t in mcnemar_results:
            sig = "✓ significant" if t["significant"] else "✗ not significant"
            print(f"  {t['model_a']} vs {t['model_b']}: "
                  f"p={t['pvalue']:.4f}  {sig}")

        # Attach McNemar results to each model entry
        for r in dataset_results:
            r["mcnemar_tests"] = [
                t for t in mcnemar_results
                if t["model_a"] == r["model_name"] or t["model_b"] == r["model_name"]
            ]

    # ── Save all results ──────────────────────────────────────────────────────
    # Overwrite (don't append) so reruns are clean
    import json
    config.STATS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.ML_STATS_FILE, "w") as f:
        json.dump(all_results, f, indent=2, default=utils._json_serialise)
    print(f"\n  All ML results saved → {config.ML_STATS_FILE.relative_to(config.ROOT)}")

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n" + "═"*70)
    print(f"  {'Model':<30} {'Dataset':<15} {'Accuracy':>9} {'F1-Macro':>9}")
    print("─"*70)
    for r in all_results:
        print(f"  {r['model_name']:<30} {r['dataset']:<15} "
              f"{r['accuracy']:>9.4f} {r['f1_macro']:>9.4f}")
    print("═"*70)
    print("\n  Script 01 complete. Run 02_deep_learning.py next.")


if __name__ == "__main__":
    main()
