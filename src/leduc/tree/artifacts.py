from pathlib import Path

import joblib

from .. import model_spec as spec


def load_artifact(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing tree artifact: {path}")
    if path.name != "model.joblib":
        raise ValueError("Expected a fresh model.joblib tree artifact")
    payload = joblib.load(path)
    required = {"format", "feature_version", "scope", "features", "action_model",
                "action_alpha", "sizing_model", "sizing_representatives"}
    if not isinstance(payload, dict) or not required <= set(payload):
        raise ValueError("Invalid tree artifact payload")
    if payload["format"] != spec.MODEL_FORMAT_VERSION:
        raise ValueError("Incompatible tree model format")
    layouts = [spec.ORIGINAL_FEATURES, spec.COMPACT_FEATURES]
    if payload["feature_version"] == "tree-features/1":
        layouts = [[key for key in layout if key != "hand_strength"] for layout in layouts]
    elif payload["feature_version"] != spec.FEATURE_SPEC_VERSION:
        raise ValueError("Incompatible tree feature version")
    if payload["scope"] != "heads_up":
        raise ValueError("Tree artifact is not heads-up")
    if payload["features"] not in layouts:
        raise ValueError("Tree artifact feature order is invalid")
    return payload
