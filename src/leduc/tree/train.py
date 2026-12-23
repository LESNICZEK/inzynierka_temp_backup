import hashlib
import json
import platform
import random
from datetime import datetime, timezone
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, confusion_matrix, log_loss,
                             precision_recall_fscore_support)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

from .. import model_spec as spec
from ..paths import tree_artifact
from ..progress import log_progress
from ..records import read_jsonl
from .features import extract_record_rows


def frame(rows, features):
    return pd.DataFrame([{name: row[name] for name in features} for row in rows],
                        columns=features)


def strength_weights(rows, target_field):
    if target_field != "target":
        return None
    counts = Counter(row["hand_strength"] for row in rows)
    # Partially balance rare hands without prescribing how to play them.
    return [(len(rows) / counts[row["hand_strength"]]) ** 0.5 for row in rows]


def encoder(features):
    categorical = [name for name in features if name in spec.COMPACT_CATEGORICAL]
    numeric = [name for name in features if name in spec.COMPACT_NUMERIC]
    return ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ("numeric", "passthrough", numeric),
    ])


def make_pipeline(rows, features, params=None, seed=spec.ACTION_SEED,
                  target_field="target"):
    params = {key: value for key, value in (params or {}).items()
              if key != "_smoothing_alpha"}
    tree = DecisionTreeClassifier(random_state=seed, **params)
    from sklearn.pipeline import Pipeline
    return Pipeline([("features", encoder(features)), ("tree", tree)]).fit(
        frame(rows, features), [row[target_field] for row in rows],
        tree__sample_weight=strength_weights(rows, target_field))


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
        "balanced_accuracy": float(np.mean([
            recall[index] for index, label in enumerate(labels)
            if list(y_true).count(label)])),
        "log_loss": log_loss(y_true, probabilities, labels=labels) if len(labels) > 1 else 0.0,
        "mean_true_probability": float(np.mean([
            probabilities[index, target] for index, target in enumerate(true_indices)])),
        "per_class_precision_recall_f1": {
            label: {"precision": float(precision[index]), "recall": float(recall[index]),
                    "f1": float(f1[index])} for index, label in enumerate(labels)},
        "confusion_matrix": (confusion_matrix(y_true, y_pred, labels=labels).tolist()
                             if len(labels) > 1 else [[len(y_true)]]),
        "majority_class_accuracy": max(Counter(y_true).values()) / len(y_true),
        "uniform_probability_log_loss": float(np.log(len(labels))),
    }


def sizing_metrics(model, classes, representatives, mapping, rows, features, alpha=0):
    rows = [dict(row) for row in rows if row["target"] == "raise"]
    for row in rows:
        row["size_target"] = mapping.get(row["size_target"], row["size_target"])
    rows = [row for row in rows if row["size_target"] in classes]
    if not rows:
        return {"examples": 0}, [], []
    if model is None:
        probabilities = np.ones((len(rows), 1))
        predicted = np.asarray(classes * len(rows))
    else:
        probabilities = smoothed_proba(model, rows, features, alpha)
        predicted = model.named_steps["tree"].classes_[probabilities.argmax(axis=1)]
    actual = [row["size_target"] for row in rows]
    metrics = action_metrics(actual, classes, probabilities, predicted)
    errors = [abs(representatives[prediction] - row["size_ratio"])
              for prediction, row in zip(predicted, rows)]
    metrics.update({"examples": len(rows), "pot_relative_raise_mae": float(np.mean(errors)),
                    "pot_relative_raise_median_ae": float(np.median(errors))})
    return metrics, predicted, [row["game_id"] for row in rows]


def split_hands(rows, seed=44):
    games = sorted(set(row["game_id"] for row in rows))
    if len(games) < 5:
        return rows, [], False
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    indices = np.arange(len(rows))
    groups = [row["game_id"] for row in rows]
    train, test = next(splitter.split(indices, groups=groups))
    return [rows[index] for index in train], [rows[index] for index in test], True


def grouped_splits(rows, target_field, groups, folds, repeats, seed):
    labels = [row[target_field] for row in rows]
    stratified = min(Counter(labels).values()) >= 2
    for repeat in range(repeats):
        if stratified:
            folds = min(folds, min(Counter(labels).values()))
            splitter = StratifiedGroupKFold(
                n_splits=folds, shuffle=True, random_state=seed + repeat)
        else:
            splitter = GroupKFold(
                n_splits=folds, shuffle=True, random_state=seed + repeat)
        yield from splitter.split(rows, labels, groups)


def select_smoothing(rows, features, params, quick, seed, target_field, merge_sizes):
    groups = [row["game_id"] for row in rows]
    folds = min(3 if quick else spec.CV_FOLDS, len(set(groups)))
    losses = {alpha: [] for alpha in spec.SMOOTHING_GRID}
    for train, valid in grouped_splits(rows, target_field, groups, folds, 1, seed):
        fit_rows = [dict(rows[index]) for index in train]
        valid_rows = [dict(rows[index]) for index in valid]
        if merge_sizes:
            mapping, _ = merge_size_labels(fit_rows)
            for row in valid_rows:
                row[target_field] = mapping.get(row[target_field], row[target_field])
        model = make_pipeline(fit_rows, features, params, seed, target_field)
        classes = list(model.named_steps["tree"].classes_)
        valid_rows = [row for row in valid_rows if row[target_field] in classes]
        if not valid_rows or len(classes) < 2:
            continue
        actual = [row[target_field] for row in valid_rows]
        for alpha in spec.SMOOTHING_GRID:
            probabilities = smoothed_proba(model, valid_rows, features, alpha)
            losses[alpha].append(log_loss(actual, probabilities, labels=classes))
    return min(spec.SMOOTHING_GRID,
               key=lambda alpha: np.mean(losses[alpha]) if losses[alpha] else float("inf"))


def select_parameters(rows, features, quick=False, seed=spec.ACTION_SEED,
                      target_field="target", merge_sizes=False, label="Parameter search"):
    log_progress(f"{label}: preparing search")
    if len(set(row["game_id"] for row in rows)) < 3:
        log_progress(f"{label}: insufficient hands")
        return {}, 0, 0.0, "insufficient_hands"
    rng = random.Random(seed)
    keys = list(spec.TREE_SEARCH_SPACE)
    count = spec.QUICK_CONFIGURATIONS if quick else spec.SEARCH_CONFIGURATIONS
    configs = [{key: rng.choice(spec.TREE_SEARCH_SPACE[key]) for key in keys}
               for _ in range(count)]
    configs.insert(0, {})
    groups = [row["game_id"] for row in rows]
    folds = min(3 if quick else spec.CV_FOLDS, len(set(groups)))
    repeats = 1 if quick else spec.CV_REPEATS
    best = None
    log_progress(f"{label}: 0/{len(configs)} configurations")
    # Encode each training fold once. No validation hand enters the encoder.
    results = [[] for _ in configs]
    for train, valid in grouped_splits(rows, target_field, groups, folds, repeats, seed):
        fit_rows = [dict(rows[i]) for i in train]
        valid_rows = [rows[i] for i in valid]
        mapping = merge_size_labels(fit_rows)[0] if merge_sizes else {}
        processor = encoder(features)
        x = processor.fit_transform(frame(fit_rows, features))
        test = processor.transform(frame(valid_rows, features))
        y = [row[target_field] for row in fit_rows]
        actual = [mapping.get(row[target_field], row[target_field]) for row in valid_rows]
        weights = strength_weights(fit_rows, target_field)
        for params, scores in zip(configs, results):
            tree = DecisionTreeClassifier(random_state=seed, **params)
            tree.fit(x, y, sample_weight=weights)
            scores.append(accuracy_score(actual, tree.predict(test)))
    for index, (params, scores) in enumerate(zip(configs, results), 1):
        if scores:
            score = float(np.mean(scores))
            error = float(np.std(scores) / np.sqrt(len(scores)))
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
        if index % 10 == 0 or index == len(configs):
            accuracy = f"{best[0]:.4f}" if best else "unavailable"
            log_progress(f"{label}: {index}/{len(configs)} configurations; "
                         f"best accuracy={accuracy}")
    if best is None:
        return {}, 0.0, 0.0, "grouped_cv_unavailable"
    selected = dict(best[2])
    selected["_smoothing_alpha"] = select_smoothing(
        rows, features, selected, quick, seed, target_field, merge_sizes)
    return selected, best[0], best[1], "grouped_cv"


def importance(pipeline, features, path):
    processor = pipeline.named_steps["features"]
    names = processor.get_feature_names_out()
    values = pipeline.named_steps["tree"].feature_importances_
    pd.DataFrame({"feature": names, "importance": values}).sort_values(
        "importance", ascending=False).to_csv(path, index=False)


def date_cutoff(value):
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def train_tree(log_path, name, strategy=None, root=None, output=None, quick=False,
               source_kind="human", before=None, after=None):
    records, issues = read_jsonl(log_path, require_cards=True, expected_players=2)
    rows = []
    exclusions = Counter("malformed" for _ in issues)
    before = date_cutoff(before)
    after = date_cutoff(after)
    for record in records:
        finished = date_cutoff(record["finished_at"])
        if before and finished >= before:
            exclusions["after_date_limit"] += 1
            continue
        if after and finished < after:
            exclusions["before_date_limit"] += 1
            continue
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
    log_progress(f"Training data: {len(rows)} decisions from "
                 f"{len(set(row['game_id'] for row in rows))} hands")
    train_rows, test_rows, holdout = split_hands(rows)
    candidates = {}
    for feature_name, features in [("original", spec.ORIGINAL_FEATURES),
                                   ("compact", spec.COMPACT_FEATURES)]:
        params, score, error, method = select_parameters(
            train_rows, features, quick=quick,
            label=f"Action search ({feature_name} features)")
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
        probabilities = smoothed_proba(model, test_rows, features,
                                       params.get("_smoothing_alpha", 0))
        predicted = model.named_steps["tree"].classes_[probabilities.argmax(axis=1)]
        action_predicted = predicted
        metrics["action"] = action_metrics([row["target"] for row in test_rows],
                                            model.named_steps["tree"].classes_,
                                            probabilities, predicted)
    size_params = {}
    train_raises = [dict(row) for row in train_rows if row["target"] == "raise"]
    size_mapping = {}
    size_representatives_eval = {}
    eval_size_model = None
    eval_size_classes = []
    if train_raises:
        if len(set(row["size_target"] for row in train_raises)) > 1:
            size_params, _, _, _ = select_parameters(
                train_raises, features, quick=quick, seed=spec.SIZING_SEED,
                target_field="size_target", merge_sizes=True, label="Sizing search")
        size_mapping, size_representatives_eval = merge_size_labels(train_raises)
        eval_size_classes = sorted(set(row["size_target"] for row in train_raises))
        if len(eval_size_classes) > 1:
            eval_size_model = make_pipeline(train_raises, features, size_params,
                                            spec.SIZING_SEED, target_field="size_target")
        if test_rows:
            size_result = sizing_metrics(eval_size_model, eval_size_classes,
                                         size_representatives_eval, size_mapping,
                                         test_rows, features,
                                         size_params.get("_smoothing_alpha", 0))
            metrics["sizing"], size_predicted, _ = size_result
            joint = []
            size_index = 0
            for row, action_prediction in zip(test_rows, action_predicted):
                actual_action = row["target"]
                correct = action_prediction == actual_action
                if actual_action == "raise":
                    mapped = size_mapping.get(row["size_target"], row["size_target"])
                    if action_prediction == "raise":
                        correct = (size_index < len(size_predicted)
                                   and size_predicted[size_index] == mapped)
                    size_index += 1
                joint.append(correct)
            metrics["joint_action_size_accuracy"] = float(np.mean(joint))
    metrics["sizing_parameters"] = size_params
    log_progress("Fitting deployment models and writing artifacts")
    deployment = make_pipeline(rows, features, params)
    raise_rows = [dict(row) for row in rows if row["target"] == "raise"]
    size_model = None
    size_representatives = {}
    size_classes = []
    if raise_rows:
        merges, size_representatives = merge_size_labels(raise_rows)
        size_classes = sorted(set(row["size_target"] for row in raise_rows))
        if len(size_classes) > 1:
            size_model = make_pipeline(raise_rows, features, size_params, spec.SIZING_SEED,
                                       target_field="size_target")
    payload = {"format": spec.MODEL_FORMAT_VERSION,
               "feature_version": spec.FEATURE_SPEC_VERSION, "scope": "heads_up",
               "feature_set": chosen, "features": features,
               "action_model": deployment,
               "action_alpha": params.get("_smoothing_alpha", 0),
               "sizing_alpha": size_params.get("_smoothing_alpha", 0),
               "sizing_model": size_model, "sizing_representatives": size_representatives,
               "sizing_classes": size_classes, "parameters": params,
               "sizing_parameters": size_params}
    destination = Path(output) if output else tree_artifact(strategy or name, root)
    destination.mkdir(parents=True, exist_ok=True)
    model_path = destination / "model.joblib"
    joblib.dump(payload, model_path)
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    source_hash = hashlib.sha256(Path(log_path).read_bytes()).hexdigest()
    provenance = {"source_path": str(Path(log_path).resolve()), "source_sha256": source_hash,
                  "game_manifest_hash": hashlib.sha256("\n".join(sorted(set(
                      row["game_id"] for row in rows))).encode()).hexdigest(),
                  "configuration": {"action_weighting": "inverse sqrt strength frequency",
                                    "quick": quick, "name": name, "kind": source_kind,
                                    "before": before.isoformat() if before else None,
                                    "after": after.isoformat() if after else None,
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
        report.append(f"Action log loss: {metrics['action']['log_loss']:.4f}")
    if metrics.get("sizing", {}).get("examples"):
        report.append(f"Sizing accuracy: {metrics['sizing']['accuracy']:.4f}")
        report.append(f"Sizing pot-ratio MAE: {metrics['sizing']['pot_relative_raise_mae']:.4f}")
    if "joint_action_size_accuracy" in metrics:
        report.append(f"Joint action+size accuracy: {metrics['joint_action_size_accuracy']:.4f}")
    (destination / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    for prefix, fitted in [("action", deployment), ("sizing", size_model)]:
        if fitted is not None:
            tree = fitted.named_steps["tree"]
            names = list(fitted.named_steps["features"].get_feature_names_out())
            (destination / f"{prefix}_tree.txt").write_text(
                export_text(tree, feature_names=names), encoding="utf-8")
            importance(fitted, features, destination / f"{prefix}_feature_importance.csv")
        else:
            (destination / f"{prefix}_tree.txt").write_text("No sizing tree\n", encoding="utf-8")
            (destination / f"{prefix}_feature_importance.csv").write_text("feature,importance\n", encoding="utf-8")
    metrics["tree_depth"] = int(deployment.named_steps["tree"].get_depth())
    metrics["leaf_count"] = int(deployment.named_steps["tree"].get_n_leaves())
    metrics["provenance"] = provenance
    (destination / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return payload, metrics
