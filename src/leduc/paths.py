import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def safe_id(value):
    if not isinstance(value, str) or not SAFE_ID.fullmatch(value):
        raise ValueError("Artifact ID must use letters, digits, '.', '_' or '-'")
    if value in {".", ".."}:
        raise ValueError("Unsafe artifact ID")
    return value


def root_log(root=None):
    return Path(root or PROJECT_ROOT) / "games.jsonl"


def tree_models(root=None):
    return Path(root or PROJECT_ROOT) / "TREE_MODELS"


def predictor_memory(root=None):
    return Path(root or PROJECT_ROOT) / "PREDICTORS_MEMORY"


def foundations(root=None):
    return predictor_memory(root) / "_foundations"


def simulation_runs(root=None):
    return Path(root or PROJECT_ROOT) / "SIMULATIONS"


def tree_artifact(strategy, root=None):
    return tree_models(root) / safe_id(strategy) / "heads_up"


def predictor_path(predictor_id, root=None):
    return predictor_memory(root) / safe_id(predictor_id)
