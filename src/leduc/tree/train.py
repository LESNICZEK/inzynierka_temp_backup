import hashlib
import json
import platform
import random
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, log_loss, precision_recall_fscore_support)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

from .. import model_spec as spec
from ..paths import tree_artifact
from ..records import read_jsonl
from .features import extract_record_rows


def frame(rows, features):
    return pd.DataFrame([{name: row[name] for name in features} for row in rows],
                        columns=features)


def make_pipeline(rows, features, params=None, seed=spec.ACTION_SEED,
                  target_field="target"):
    categorical = [name for name in features if name in spec.COMPACT_CATEGORICAL]
    numeric = [name for name in features if name in spec.COMPACT_NUMERIC]
    processor = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numeric", "passthrough", numeric),
    ])
    tree = DecisionTreeClassifier(random_state=seed, **(params or {}))
    from sklearn.pipeline import Pipeline
    return Pipeline([("features", processor), ("tree", tree)]).fit(
        frame(rows, features), [row[target_field] for row in rows])


def smoothed_proba(pipeline, rows, features, alpha=0):
    transformed = pipeline.named_steps["features"].transform(frame(rows, features))
    tree_model = pipeline.named_steps["tree"]
    leaves = tree_model.apply(transformed)
    tree = tree_model.tree_
    root_values = tree.value[0, 0]
    root_prior = np.asarray(root_values, dtype=float)
    root_prior /= root_prior.sum()
    output = []
    for leaf in leaves:
        counts = np.asarray(tree.value[leaf, 0], dtype=float)
        counts = counts / counts.sum() * tree.weighted_n_node_samples[leaf]
        probabilities = (counts + alpha * root_prior) / (counts.sum() + alpha)
        output.append(probabilities)
    return np.asarray(output)


def merge_size_labels(rows, minimum=5):
    counts = Counter(row["size_target"] for row in rows)
    mapping = {}
    for all_in in [False, True]:
        labels = [f"{name}|{str(all_in).lower()}" for name in spec.SIZE_BUCKETS]
        present = [label for label in labels if counts[label]]
        current = None
        for index, label in enumerate(present):
            if current is None:
                current = label
            if counts[current] < minimum and index + 1 < len(present):
                mapping[label] = present[index + 1]
                current = present[index + 1]
            else:
                mapping[label] = current
                current = None
    for row in rows:
        row["size_target"] = mapping.get(row["size_target"], row["size_target"])
    ratios = {}
    for label in sorted(set(row["size_target"] for row in rows)):
        values = [row["size_ratio"] for row in rows if row["size_target"] == label]
        ratios[label] = float(np.median(values))
    return mapping, ratios


def action_metrics(y_true, classes, probabilities, y_pred):
    labels = list(classes)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    true_indices = [labels.index(value) for value in y_true]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "log_loss": log_loss(y_true, probabilities, labels=labels),
        "mean_true_probability": float(np.mean([
            probabilities[index, target] for index, target in enumerate(true_indices)])),
        "per_class_precision_recall_f1": {
            label: {"precision": float(precision[index]), "recall": float(recall[index]),
                    "f1": float(f1[index])} for index, label in enumerate(labels)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "majority_class_accuracy": max(Counter(y_true).values()) / len(y_true),
        "uniform_probability_log_loss": float(np.log(len(labels))),
    }


def split_hands(rows, seed=44):
    games = sorted(set(row["game_id"] for row in rows))
    if len(games) < 5:
        return rows, [], False
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    indices = np.arange(len(rows))
    groups = [row["game_id"] for row in rows]
    train, test = next(splitter.split(indices, groups=groups))
    return [rows[index] for index in train], [rows[index] for index in test], True


def select_parameters(rows, features, quick=False, seed=spec.ACTION_SEED):
    if len(set(row["game_id"] for row in rows)) < 3:
        return {}, 0, 0.0, "insufficient_hands"
    rng = random.Random(seed)
    keys = list(spec.TREE_SEARCH_SPACE)
    count = spec.QUICK_CONFIGURATIONS if quick else spec.SEARCH_CONFIGURATIONS
    configs = [{key: rng.choice(spec.TREE_SEARCH_SPACE[key]) for key in keys}
               for _ in range(count)]
    configs.insert(0, {})
    groups = [row["game_id"] for row in rows]
    folds = min(3, len(set(groups)))
    best = None
    for params in configs:
        scores = []
        try:
            for train, valid in GroupKFold(folds).split(rows, groups=groups):
                fit_rows = [rows[index] for index in train]
                valid_rows = [rows[index] for index in valid]
                model = make_pipeline(fit_rows, features, params, seed)
                predicted = model.predict(frame(valid_rows, features))
                scores.append(accuracy_score([row["target"] for row in valid_rows], predicted))
        except ValueError:
            continue
        score = float(np.mean(scores))
        error = float(np.std(scores) / np.sqrt(len(scores)))
        candidate = (score, -error, params)
        if best is None or score > best[0] + 1e-12:
            best = (score, error, params)
        elif score >= best[0] - best[1]:
            old = best[2]
            old_complexity = (old.get("max_depth") or 100,
                              old.get("max_leaf_nodes") or 10000)
            new_complexity = (params.get("max_depth") or 100,
                              params.get("max_leaf_nodes") or 10000)
            if new_complexity < old_complexity:
                best = (score, error, params)
    return best[2], best[0], best[1], "grouped_cv"


def importance(pipeline, features, path):
    processor = pipeline.named_steps["features"]
    names = processor.get_feature_names_out()
    values = pipeline.named_steps["tree"].feature_importances_
    pd.DataFrame({"feature": names, "importance": values}).sort_values(
        "importance", ascending=False).to_csv(path, index=False)


def train_tree(log_path, name, strategy=None, root=None, output=None, quick=False,
               source_kind="human"):
    records, issues = read_jsonl(log_path, require_cards=True, expected_players=2)
    rows = []
    exclusions = Counter("malformed" for _ in issues)
    for record in records:
        targets = [player for player in record["players"]
                   if player.get("participated", True)
                   and player["name"].strip().casefold() == name.strip().casefold()]
        if len(targets) != 1:
            exclusions["nickname_not_unique_or_absent"] += 1
            continue
        target = targets[0]
        if source_kind == "human" and target.get("kind") != "human":
            exclusions["wrong_kind"] += 1
            continue
        if source_kind == "heuristic" and target.get("bot_type") != "heuristic":
            exclusions["wrong_kind"] += 1
            continue
        if target.get("bot_type") == "tree":
            exclusions["generated_tree"] += 1
            continue
        try:
            rows.extend(extract_record_rows(record, target["seat"]))
        except (ValueError, KeyError, IndexError):
            exclusions["invalid_replay"] += 1
    if len(rows) < 6 or len(set(row["target"] for row in rows)) < 2:
        raise ValueError("Not enough eligible target decisions")
    train_rows, test_rows, holdout = split_hands(rows)
    candidates = {}
    for feature_name, features in [("original", spec.ORIGINAL_FEATURES),
                                   ("compact", spec.COMPACT_FEATURES)]:
        params, score, error, method = select_parameters(
            train_rows, features, quick=quick)
        candidates[feature_name] = {"params": params, "selection_accuracy": score,
                                    "standard_error": error, "method": method,
                                    "feature_count": len(features)}
    chosen = "compact" if (candidates["compact"]["selection_accuracy"] >=
                           candidates["original"]["selection_accuracy"] -
                           candidates["original"]["standard_error"]) else "original"
    features = spec.COMPACT_FEATURES if chosen == "compact" else spec.ORIGINAL_FEATURES
    params = candidates[chosen]["params"]
    model = make_pipeline(train_rows, features, params)
    metrics = {"dataset": {"eligible_decisions": len(rows),
                           "unique_hands": len(set(row["game_id"] for row in rows)),
                           "raises": sum(row["target"] == "raise" for row in rows),
                           "exclusions": dict(exclusions), "issues": issues,
                           "action_counts": dict(Counter(row["target"] for row in rows))},
               "feature_comparison": candidates, "selected_feature_set": chosen,
               "selected_feature_count": len(features), "selected_parameters": params,
               "evaluation_label": "untouched_test" if holdout else "model-selection estimate"}
    if test_rows:
        probabilities = smoothed_proba(model, test_rows, features)
        predicted = model.named_steps["tree"].classes_[probabilities.argmax(axis=1)]
        metrics["action"] = action_metrics([row["target"] for row in test_rows],
                                            model.named_steps["tree"].classes_,
                                            probabilities, predicted)
    deployment = make_pipeline(rows, features, params)
    raise_rows = [dict(row) for row in rows if row["target"] == "raise"]
    size_model = None
    size_representatives = {}
    size_classes = []
    if raise_rows:
        merges, size_representatives = merge_size_labels(raise_rows)
        size_classes = sorted(set(row["size_target"] for row in raise_rows))
        if len(size_classes) > 1:
            size_model = make_pipeline(raise_rows, features, params, spec.SIZING_SEED,
                                       target_field="size_target")
    payload = {"format": spec.MODEL_FORMAT_VERSION,
               "feature_version": spec.FEATURE_SPEC_VERSION, "scope": "heads_up",
               "feature_set": chosen, "features": features,
               "action_model": deployment, "action_alpha": 0,
               "sizing_model": size_model, "sizing_representatives": size_representatives,
               "sizing_classes": size_classes, "parameters": params}
    destination = Path(output) if output else tree_artifact(strategy or name, root)
    destination.mkdir(parents=True, exist_ok=True)
    model_path = destination / "model.joblib"
    joblib.dump(payload, model_path)
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    source_hash = hashlib.sha256(Path(log_path).read_bytes()).hexdigest()
    provenance = {"source_path": str(Path(log_path).resolve()), "source_sha256": source_hash,
                  "game_manifest_hash": hashlib.sha256("\n".join(sorted(set(
                      row["game_id"] for row in rows))).encode()).hexdigest(),
                  "configuration": {"quick": quick, "name": name, "kind": source_kind,
                                    "action_seed": spec.ACTION_SEED,
                                    "sizing_seed": spec.SIZING_SEED},
                  "feature_specification_version": spec.FEATURE_SPEC_VERSION,
                  "model_format_version": spec.MODEL_FORMAT_VERSION,
                  "versions": {"python": platform.python_version(), "numpy": np.__version__,
                               "pandas": pd.__version__, "sklearn": sklearn.__version__,
                               "joblib": joblib.__version__},
                  "deployment_model_sha256": model_hash}
    (destination / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (destination / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    report = [f"Strategy: {name}", f"Decisions: {len(rows)}", f"Features: {chosen} ({len(features)})",
              f"Evaluation: {metrics['evaluation_label']}"]
    if "action" in metrics:
        report.append(f"Action accuracy: {metrics['action']['accuracy']:.4f}")
    (destination / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    for prefix, fitted in [("action", deployment), ("sizing", size_model)]:
        if fitted is not None:
            tree = fitted.named_steps["tree"]
            (destination / f"{prefix}_tree.txt").write_text(export_text(tree), encoding="utf-8")
            importance(fitted, features, destination / f"{prefix}_feature_importance.csv")
        else:
            (destination / f"{prefix}_tree.txt").write_text("No sizing tree\n", encoding="utf-8")
            (destination / f"{prefix}_feature_importance.csv").write_text("feature,importance\n", encoding="utf-8")
    metrics["tree_depth"] = int(deployment.named_steps["tree"].get_depth())
    metrics["leaf_count"] = int(deployment.named_steps["tree"].get_n_leaves())
    metrics["provenance"] = provenance
    (destination / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return payload, metrics
