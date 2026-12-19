import random

import numpy as np
import pytest

from leduc.game import Game
from leduc.observations import decision_view
from leduc.tree.fast import FastModel
from leduc.tree.features import build_features
from leduc.tree.train import frame, make_pipeline, smoothed_proba
from leduc.tree_player import TreePlayer


def apply_random(game, rng, view):
    action = rng.choice(view["legal_actions"])
    if action == "raise":
        target = rng.randint(view["min_raise_to"], view["max_raise_to"])
        game.apply({"action": action, "target": target})
    else:
        game.apply({"action": action})


def synthetic_rows():
    rows = []
    for seed in range(12):
        rng = random.Random(seed)
        game = Game([25 + seed, 35 + seed], dealer=seed % 2, rng=rng)
        while not game.complete:
            view = decision_view(game)
            row = build_features(view)
            row["target"] = "raise" if view["private_card"][0] == "K" else "continue"
            rows.append(row)
            apply_random(game, rng, view)
    return rows


def reference_action(payload, view):
    row = build_features(view)
    features = payload["features"]
    model = payload["action_model"]
    probabilities = smoothed_proba(model, [row], features,
                                   payload["action_alpha"])[0]
    action = model.named_steps["tree"].classes_[probabilities.argmax()]
    if action == "continue":
        return {"action": "check_call"}
    if action == "fold":
        if "fold" in view["legal_actions"]:
            return {"action": "fold"}
        return {"action": "check_call"}
    if "raise" not in view["legal_actions"]:
        return {"action": "check_call"}
    sizing = payload["sizing_model"]
    if sizing is not None:
        probabilities = smoothed_proba(sizing, [row], features)[0]
        outcome = sizing.named_steps["tree"].classes_[probabilities.argmax()]
    else:
        outcomes = payload["sizing_classes"]
        if not outcomes:
            return {"action": "check_call"}
        outcome = outcomes[0]
    bucket, all_in = outcome.rsplit("|", 1)
    if all_in == "true":
        target = view["max_raise_to"]
    else:
        ratio = payload["sizing_representatives"][outcome]
        target = view["current_bet"] + round(view["pot"] * ratio)
    target = max(view["min_raise_to"], min(view["max_raise_to"], target))
    return {"action": "raise", "target": target}


@pytest.mark.parametrize("sparse", [False, True])
def test_direct_preprocessing_matches_dense_and_sparse_pipelines(sparse):
    rows = synthetic_rows()
    features = list(rows[0])
    features.remove("target")
    pipeline = make_pipeline(rows, features, {"max_depth": 4, "min_samples_leaf": 2})
    pipeline.set_params(features__categorical__sparse_output=sparse,
                        features__sparse_threshold=1.0)
    pipeline.fit(frame(rows, features), [row["target"] for row in rows])
    for alpha in [0, 0.75]:
        fast = FastModel(pipeline, features, alpha)
        for original in rows + [dict(rows[0], history_full="never-seen")]:
            expected_matrix = pipeline.named_steps["features"].transform(
                frame([original], features))
            if sparse:
                expected_matrix = expected_matrix.toarray()
            assert np.array_equal(fast.transform(original), expected_matrix)
            expected = smoothed_proba(pipeline, [original], features, alpha)[0]
            assert np.array_equal(fast.probabilities(original), expected)


def test_tree_actions_match_pipeline_on_many_seeded_legal_decisions():
    rows = synthetic_rows()
    features = list(rows[0])
    features.remove("target")
    action_model = make_pipeline(rows, features, {"max_depth": 4})
    sizing_rows = []
    for row in rows:
        if row["target"] == "raise":
            sized = dict(row)
            sized["size_target"] = "big|false" if row["private_rank"] == "K" else "small|false"
            sizing_rows.append(sized)
    sizing_model = make_pipeline(sizing_rows, features, {"max_depth": 3},
                                 target_field="size_target")
    payload = {"features": features, "action_model": action_model, "action_alpha": 0.5,
               "sizing_model": sizing_model, "sizing_classes": ["small|false", "big|false"],
               "sizing_representatives": {"small|false": 0.3, "big|false": 0.8}}
    player = TreePlayer("Tree", payload=payload)
    decisions = 0
    for seed in range(20):
        rng = random.Random(900 + seed)
        game = Game([30 + seed, 45 + seed], dealer=seed % 2, rng=rng)
        while not game.complete:
            view = decision_view(game)
            assert player.choose_action(view) == reference_action(payload, view)
            decisions += 1
            apply_random(game, rng, view)
    assert decisions >= 50
