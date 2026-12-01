"""Calibrate forest scores and detect inputs outside the training feature ranges."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
PROFILE_NAME = "detection_profile.json"
MIN_ALERT_PRECISION = 0.95
MIN_ALERTS_FOR_THRESHOLD = 100
INCONCLUSIVE = "Inconclusive"


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_detection_profiles(processed_dir: Path, models_dir: Path, modes) -> dict:
    """Only use calibration and bounds for the exact artifacts they describe."""
    try:
        profile = json.loads((processed_dir / PROFILE_NAME).read_text(encoding="utf-8"))
        if profile["version"] != 1 or profile["scaler_sha256"] != file_digest(models_dir / "scaler.joblib"):
            return {}
        return {
            mode: {"bounds": profile["bounds"], "validated_input": profile["validated_input"], **profile["models"][mode]}
            for mode in modes
            if mode in profile["models"]
            and profile["models"][mode]["model_sha256"] == file_digest(models_dir / f"model_{mode}.joblib")
        }
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def outside_training_ranges(features: pd.DataFrame, bounds: dict) -> np.ndarray:
    lower = pd.Series(bounds["min"]).reindex(features.columns)
    upper = pd.Series(bounds["max"]).reindex(features.columns)
    tolerance = 1e-6 + (upper - lower).abs() * 1e-6
    return ((features < lower - tolerance) | (features > upper + tolerance) | lower.isna() | upper.isna()
            | ~np.isfinite(features)).any(axis=1).to_numpy()


def assess_predictions(features, scores, profile, *, input_kind="csv"):
    """Return calibrated scores and the reason, if any, for abstaining."""
    if profile is None:
        return scores, np.full(len(features), "profile_unavailable", dtype=object)

    calibrated = np.interp(scores, profile["score_knots"], profile["accuracy_knots"])
    threshold = profile["threshold"]
    accepted = np.zeros(len(features), dtype=bool) if threshold is None else calibrated >= threshold
    reasons = np.where(accepted, "", "low_confidence").astype(object)
    if input_kind != profile["validated_input"]:
        reasons[:] = "unvalidated_input"
    reasons[outside_training_ranges(features, profile["bounds"])] = "outside_training_range"
    return calibrated, reasons


def select_threshold(scores, predicted, truth, supported, benign_class):
    """Choose the highest-coverage cutoff reaching the target validation precision."""
    attack = supported & (predicted != benign_class)
    for threshold in np.unique(scores[attack]):
        accepted = attack & (scores >= threshold)
        if accepted.sum() < MIN_ALERTS_FOR_THRESHOLD:
            break
        if np.mean(predicted[accepted] == truth[accepted]) >= MIN_ALERT_PRECISION:
            return float(threshold)
    return None


def _audit(predicted, truth, accepted, benign_class):
    alerts = accepted & (predicted != benign_class)
    benign = truth == benign_class
    return {
        "flows": len(truth),
        "coverage": float(np.mean(accepted)),
        "alert_precision": float(np.mean(predicted[alerts] == truth[alerts])) if alerts.any() else None,
        "benign_false_alert_rate": float(np.mean(alerts[benign])),
        "attack_class_recall": float(np.mean((accepted & (predicted == truth))[~benign])),
    }


def main():
    import joblib
    from src.federated import load_federated_model

    processed_dir = ROOT / "data" / "processed"
    models_dir = ROOT / "models"
    training_chunks = pd.read_csv(processed_dir / "X_train.csv", chunksize=50_000)
    extrema = [(chunk.min(), chunk.max()) for chunk in training_chunks]
    bounds = {
        "min": pd.DataFrame([low for low, _ in extrema]).min().to_dict(),
        "max": pd.DataFrame([high for _, high in extrema]).max().to_dict(),
    }
    test = pd.read_csv(processed_dir / "X_test.csv")
    labels = pd.read_csv(processed_dir / "y_test.csv").iloc[:, 0].to_numpy()
    encoder = joblib.load(models_dir / "label_encoder.joblib")
    benign_class = int(encoder.transform(["Benign"])[0])
    calibration, remainder = train_test_split(
        np.arange(len(test)), test_size=2 / 3, stratify=labels, random_state=42
    )
    tuning, audit = train_test_split(remainder, test_size=0.5, stratify=labels[remainder], random_state=42)
    profile = {
        "version": 1,
        "source": "CIC-IoT 2023 balanced benchmark CSV",
        "validated_input": "csv",
        "scaler_sha256": file_digest(models_dir / "scaler.joblib"),
        "validation_target_alert_precision": MIN_ALERT_PRECISION,
        "bounds": bounds,
        "models": {},
    }
    supported = ~outside_training_ranges(test, bounds)
    for mode, loader in (("master", joblib.load), ("federated", load_federated_model)):
        path = models_dir / f"model_{mode}.joblib"
        if mode == "federated" and not path.exists():
            continue
        model = loader(path)
        probabilities = model.predict_proba(test)
        predicted = model.classes_[probabilities.argmax(axis=1)]
        scores = probabilities.max(axis=1)
        calibrator = IsotonicRegression(out_of_bounds="clip").fit(
            scores[calibration], (predicted == labels)[calibration]
        )
        calibrated = calibrator.predict(scores)
        threshold = select_threshold(
            calibrated[tuning], predicted[tuning], labels[tuning], supported[tuning], benign_class
        )
        accepted = supported & (calibrated >= threshold) if threshold is not None else np.zeros_like(supported)
        profile["models"][mode] = {
            "model_sha256": file_digest(path),
            "threshold": threshold,
            "score_knots": calibrator.X_thresholds_.tolist(),
            "accuracy_knots": calibrator.y_thresholds_.tolist(),
            "audit_baseline": _audit(predicted[audit], labels[audit], np.ones(len(audit), dtype=bool), benign_class),
            "audit_guarded": _audit(predicted[audit], labels[audit], accepted[audit], benign_class),
        }
    output = processed_dir / PROFILE_NAME
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({mode: details["audit_guarded"] for mode, details in profile["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
