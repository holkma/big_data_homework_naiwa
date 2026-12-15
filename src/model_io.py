"""Save a team classifier with its feature order and run one local prediction."""

from collections.abc import Mapping
from importlib import metadata
from pathlib import Path
from tempfile import NamedTemporaryFile

from joblib import dump, load
import numpy as np
import pandas as pd


DIRECTIONS = {0: "跌", 1: "平", 2: "涨"}


def save_model(path: Path, model, features, *, target: str, trained_through: str) -> None:
    path = Path(path)
    features = tuple(features)
    if not features or any(not isinstance(name, str) or not name for name in features) or len(set(features)) != len(features):
        raise ValueError("Features must be nonempty, unique column names in training order")
    if target not in {"y_next", "y_next5"}:
        raise ValueError("Choose y_next or y_next5")
    if not pd.notna(pd.to_datetime(trained_through, format="%Y-%m-%d", errors="raise")):
        raise ValueError("Provide the training cut-off date")
    if hasattr(model, "feature_names_in_") and tuple(model.feature_names_in_) != features:
        raise ValueError("The supplied features differ from the fitted model's feature order")
    if getattr(model, "n_features_in_", len(features)) != len(features):
        raise ValueError("The feature count differs from the fitted model's input")
    if not callable(getattr(model, "predict", None)):
        raise TypeError("The model must provide predict")
    versions = {}
    for name in ("joblib", "numpy", "pandas", "scikit-learn", "xgboost", "lightgbm"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    artifact = {
        "model": model, "features": features, "target": target, "trained_through": trained_through,
        "format_version": 1, "libraries": versions,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        dump(artifact, temporary, compress=3)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_trusted_model(path: Path) -> dict:
    """Read a local joblib artifact made by the project team or this notebook."""
    artifact = load(path)
    if not isinstance(artifact, dict) or artifact.get("format_version") != 1:
        raise ValueError("Unsupported model artifact format")
    return artifact


def predict_one(artifact: dict, row: Mapping) -> dict:
    """Run a single feature row in training order and return labeled probabilities if available."""
    features = artifact["features"]
    required = set(features)
    actual = set(row)
    if required != actual:
        missing = sorted(required - actual)
        unexpected = sorted(actual - required, key=str)
        raise ValueError(f"Feature mismatch: missing={missing}, unexpected={unexpected}")
    frame = pd.DataFrame([{feature: row[feature] for feature in features}], columns=features)
    model = artifact["model"]
    label = np.asarray(model.predict(frame)).item()
    if label not in DIRECTIONS:
        raise ValueError("The fitted estimator must predict codes 0, 1 or 2")
    result = {"target": artifact["target"], "label": int(label), "direction": DIRECTIONS[label]}
    if callable(getattr(model, "predict_proba", None)):
        classes = np.asarray(model.classes_).tolist()
        probabilities = np.asarray(model.predict_proba(frame))
        if (probabilities.shape != (1, len(classes)) or not set(classes).issubset(DIRECTIONS)
                or not np.isfinite(probabilities).all() or not np.isclose(probabilities.sum(), 1)
                or np.any(probabilities < 0) or np.any(probabilities > 1)):
            raise ValueError("Estimator returned invalid probabilities or class codes")
        result["probabilities"] = {
            DIRECTIONS[code]: float(probability) for code, probability in zip(classes, probabilities[0], strict=True)
        }
    return result
