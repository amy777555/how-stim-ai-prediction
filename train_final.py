import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results/final_v1"

LABELS = ["low", "medium", "high"]

VISUAL = [
    "cuts_per_minute",
    "mean_visual_change",
]

ORIGINAL_AUDIO = [
    "audio_level_std_db",
    "quiet_audio_proportion",
]

EXPANDED_AUDIO = ORIGINAL_AUDIO + [
    "mean_audio_level_dbfs",
    "audio_onsets_per_minute",
]

ALL_AUDIO = EXPANDED_AUDIO + [
    "words_per_minute",
]

ORIGINAL = VISUAL + ORIGINAL_AUDIO
SIX_FEATURES = VISUAL + EXPANDED_AUDIO
ALL_FEATURES = VISUAL + ALL_AUDIO


def logistic():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0,
            max_iter=2000,
            random_state=42,
        ),
    )


def experiments():
    return {
        "majority_baseline": (
            DummyClassifier(strategy="most_frequent"),
            ORIGINAL,
        ),
        "logistic_original": (
            logistic(),
            ORIGINAL,
        ),
        "logistic_visual_only": (
            logistic(),
            VISUAL,
        ),
        "logistic_audio_only": (
            logistic(),
            ALL_AUDIO,
        ),
        "logistic_without_speech": (
            logistic(),
            SIX_FEATURES,
        ),
        "logistic_all": (
            logistic(),
            ALL_FEATURES,
        ),
        "random_forest_all": (
            RandomForestClassifier(
                n_estimators=100,
                max_depth=3,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=1,
            ),
            ALL_FEATURES,
        ),
    }


def validate_dataset(df):
    required = {
        "clip_id",
        "series",
        "group_id",
        "source_video_id",
        "dataset_split",
        "label",
        "valid_raters",
        *ALL_FEATURES,
    }

    if not required.issubset(df.columns):
        raise ValueError("Missing required columns")

    if df[list(required)].isna().any().any():
        raise ValueError("Missing required values")

    if not 1 <= len(df) <= 100:
        raise ValueError("Invalid labeled dataset size")

    if df["clip_id"].nunique() != len(df):
        raise ValueError("Duplicate clip IDs")

    if not df["label"].isin(LABELS).all():
        raise ValueError("Invalid labels")

    if not df["valid_raters"].eq(4).all():
        raise ValueError("Expected four valid raters")

    if not np.isfinite(
        df[ALL_FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite feature values")

    counts = df["dataset_split"].value_counts().to_dict()

    if set(counts) != {"development", "test"}:
        raise ValueError("Invalid dataset partition")

    if not 1 <= counts["development"] <= 80:
        raise ValueError("Invalid development size")

    if not 1 <= counts["test"] <= 20:
        raise ValueError("Invalid test size")

    development = df[
        df["dataset_split"] == "development"
    ].reset_index(drop=True)

    test = df[
        df["dataset_split"] == "test"
    ].reset_index(drop=True)

    if development["group_id"].nunique() != 20:
        raise ValueError("Expected 20 development groups")

    if test["group_id"].nunique() != 5:
        raise ValueError("Expected five test groups")

    if set(development["group_id"]) & set(test["group_id"]):
        raise ValueError("Group leakage detected")

    if (
        set(development["source_video_id"])
        & set(test["source_video_id"])
    ):
        raise ValueError("Source video leakage detected")

    if set(development["label"]) != set(LABELS):
        raise ValueError(
            "Development dataset lacks a class"
        )

    return development, test


def calculate_metrics(actual, predicted):
    return {
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "macro_f1": float(
            f1_score(
                actual,
                predicted,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "classification_report": classification_report(
            actual,
            predicted,
            labels=LABELS,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            actual,
            predicted,
            labels=LABELS,
        ).tolist(),
    }


def cross_validate(development, template, features):
    X = development[features].to_numpy(dtype=float)
    y = development["label"].to_numpy()
    groups = development["group_id"].to_numpy()

    splits = LeaveOneGroupOut().split(X, y, groups)

    predictions = np.empty(len(y), dtype=object)
    coverage = np.zeros(len(y), dtype=int)
    folds = []

    for train, validation in splits:
        if set(groups[train]) & set(groups[validation]):
            raise ValueError("Cross-validation leakage")

        if set(y[train]) != set(LABELS):
            raise ValueError(
                "Training fold lacks a class. "
                "Inspect development class distribution."
            )

        model = clone(template)

        model.fit(X[train], y[train])

        predicted = model.predict(X[validation])

        predictions[validation] = predicted
        coverage[validation] += 1

        folds.append({
            "held_out_group": str(groups[validation][0]),
            "training_clips": len(train),
            "validation_clips": len(validation),
            "accuracy": float(
                accuracy_score(
                    y[validation], predicted
                )
            ),
        })

    if not np.all(coverage == 1):
        raise ValueError("Invalid prediction coverage")

    result = calculate_metrics(
        y, predictions.tolist()
    )

    result["features"] = features
    result["predictions"] = predictions.tolist()
    result["folds"] = folds

    return result


def prediction_table(df, predictions):
    columns = [
        "clip_id",
        "series",
        "group_id",
        "source_video_id",
        "label",
    ]

    table = df[columns].copy()

    if "consensus_score" in df.columns:
        table["consensus_score"] = df["consensus_score"]

    for feature in ALL_FEATURES:
        table[feature] = df[feature]

    table = table.rename(
        columns={"label": "actual_label"}
    )

    table["predicted_label"] = predictions

    table["correct"] = (
        table["actual_label"]
        == table["predicted_label"]
    )

    order = {"low": 0, "medium": 1, "high": 2}

    table["ordinal_error"] = (
        table["actual_label"].map(order)
        - table["predicted_label"].map(order)
    ).abs()

    return table


def run_experiments(df, output, synthetic=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    development, test = validate_dataset(df)

    configurations = experiments()

    results = {}
    comparison = []

    print("\nDEVELOPMENT CROSS-VALIDATION")

    for name, (model, features) in configurations.items():
        print(f"Evaluating {name}...", flush=True)

        result = cross_validate(
            development, model, features
        )

        results[name] = result
        report = result["classification_report"]

        comparison.append({
            "experiment": name,
            "feature_count": (
                0 if name == "majority_baseline"
                else len(features)
            ),
            "accuracy": result["accuracy"],
            "macro_f1": result["macro_f1"],
            "low_precision": report["low"]["precision"],
            "low_recall": report["low"]["recall"],
            "low_f1": report["low"]["f1-score"],
            "medium_precision": report["medium"]["precision"],
            "medium_recall": report["medium"]["recall"],
            "medium_f1": report["medium"]["f1-score"],
            "high_precision": report["high"]["precision"],
            "high_recall": report["high"]["recall"],
            "high_f1": report["high"]["f1-score"],
        })

    comparison = pd.DataFrame(comparison)

    comparison.to_csv(
        output / "model_comparison.csv",
        index=False,
    )

    # Selection is based only on development predictions.
    # Tie-break: accuracy, fewer features, logistic regression.
    candidates = comparison[
        comparison["experiment"] != "majority_baseline"
    ].copy()

    candidates["complexity"] = (
        candidates["experiment"] == "random_forest_all"
    ).astype(int)

    ranked = candidates.sort_values(
        [
            "macro_f1",
            "accuracy",
            "feature_count",
            "complexity",
            "experiment",
        ],
        ascending=[False, False, True, True, True],
    )

    selected = ranked.iloc[0]["experiment"]

    print("\nSELECTED MODEL:", selected)

    template, features = configurations[selected]

    final_model = clone(template)

    final_model.fit(
        development[features].to_numpy(dtype=float),
        development["label"].to_numpy(),
    )

    # The independent test set is evaluated only after selection.
    test_predictions = final_model.predict(
        test[features].to_numpy(dtype=float)
    )

    test_metrics = calculate_metrics(
        test["label"], test_predictions
    )

    development_predictions = prediction_table(
        development,
        results[selected]["predictions"],
    )

    test_table = prediction_table(
        test, test_predictions
    )

    development_predictions.to_csv(
        output / "development_predictions.csv",
        index=False,
    )

    test_table.to_csv(
        output / "test_predictions.csv",
        index=False,
    )

    test_table[
        ~test_table["correct"]
    ].to_csv(
        output / "test_errors.csv",
        index=False,
    )

    test_table[
        (test_table["actual_label"] == "medium")
        & (~test_table["correct"])
    ].to_csv(
        output / "medium_class_errors.csv",
        index=False,
    )

    report = pd.DataFrame(
        test_metrics["classification_report"]
    ).transpose()

    report.to_csv(
        output / "test_classification_report.csv"
    )

    matrix = pd.DataFrame(
        test_metrics["confusion_matrix"],
        index=LABELS,
        columns=LABELS,
    )

    matrix.to_csv(
        output / "test_confusion_matrix.csv"
    )

    # Never save a synthetic model as the final model.
    model_name = (
        "SYNTHETIC_model.joblib"
        if synthetic else "final_model.joblib"
    )

    joblib.dump({
        "model": final_model,
        "model_name": selected,
        "feature_order": features,
        "label_order": LABELS,
        "training_clips": len(development),
        "training_groups": development["group_id"].nunique(),
        "extractor_version": "0.2",
        "speech_extractor_version": "1.0",
        "synthetic": synthetic,
    }, output / model_name)

    summary = {
        "synthetic": synthetic,
        "development_clips": len(development),
        "test_clips": len(test),
        "development_groups": development["group_id"].nunique(),
        "test_groups": test["group_id"].nunique(),
        "cross_validation": "Leave-one-group-out",
        "selection_metric": "Macro F1",
        "selected_model": selected,
        "selected_features": features,
        "label_order": LABELS,
        "experiments": results,
        "independent_test": test_metrics,
    }

    (output / "experiment.json").write_text(
        json.dumps(
            summary, indent=2, allow_nan=False
        ) + "\n"
    )

    print("\nMODEL COMPARISON")

    print(
        comparison[
            ["experiment", "accuracy", "macro_f1"]
        ].round(4).to_string(index=False)
    )

    print("\nINDEPENDENT TEST RESULTS")
    print("Accuracy:", test_metrics["accuracy"])
    print("Macro F1:", test_metrics["macro_f1"])

    print("\nConfusion matrix:")
    print(matrix)

    print("\nSaved results to:", output)

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--final",
        action="store_true",
        help="Run the real final experiment",
    )

    args = parser.parse_args()

    if not args.final:
        parser.error(
            "Use --final only when the real "
            "human ratings have been processed."
        )

    df = pd.read_csv(
        OUTPUT / "labeled_dataset.csv"
    )

    run_experiments(df, OUTPUT)


if __name__ == "__main__":
    main()
