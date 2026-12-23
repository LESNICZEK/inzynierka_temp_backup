import json
import math

import joblib
import pytest

from leduc import model_spec as spec
from leduc.game import Game
from leduc.observations import decision_view, observer_record
from leduc.range.evaluation import evaluate_predictions, prediction_error
from leduc.range.foundation import atomic_gzip_json
from leduc.range.model import CountModel
from leduc.tree.features import build_features
from leduc.tree.train import make_pipeline


def make_inputs(root):
    foundation = root / "foundation"
    foundation.mkdir()
    atomic_gzip_json(foundation / "model.json.gz", {
        "format": "leduc-range/1", "version": "test",
        "models": {name: CountModel().counts
                   for name in ["population", "Dominik", "heuristic"]}})
    rows = []
    for seed in range(12):
        game = Game([25 + seed, 35 - seed], hole_cards=["Ks", "Qh"], board="Jh")
        while not game.complete:
            view = decision_view(game)
            row = build_features(view)
            row["target"] = {"J": "fold", "Q": "continue", "K": "raise"}[
                row["private_rank"]]
            rows.append(row)
            if "raise" in view["legal_actions"]:
                game.apply({"action": "raise", "target": view["min_raise_to"]})
            else:
                game.apply({"action": "check_call"})
    model = make_pipeline(rows, spec.COMPACT_FEATURES, {"max_depth": 4})
    payload = {"format": spec.MODEL_FORMAT_VERSION,
               "feature_version": spec.FEATURE_SPEC_VERSION, "scope": "heads_up",
               "features": spec.COMPACT_FEATURES, "action_model": model,
               "action_alpha": 0, "sizing_model": None,
               "sizing_classes": ["big|false"],
               "sizing_representatives": {"big|false": 0.8}}
    destination = root / "TREE_MODELS" / "DominikOctober" / "heads_up"
    destination.mkdir(parents=True)
    joblib.dump(payload, destination / "model.joblib")
    return foundation


def test_prediction_error_is_zero_for_exact_and_one_for_missing_rank():
    assert prediction_error({"J": 1, "Q": 0, "K": 0}, "J") == 0
    assert prediction_error({"J": 0, "Q": 0.5, "K": 0.5}, "J") == 1
    assert math.isclose(prediction_error(
        {"J": 0.5, "Q": 0.25, "K": 0.25}, "J"), 0.5)


def test_prequential_evaluation_outputs_and_reproducibility(tmp_path):
    foundation = make_inputs(tmp_path)
    first = evaluate_predictions(4, foundation, "heuristic", "tree:DominikOctober",
                                 "Heuristic", "TreeDominik", seed=7, log_every=2,
                                 output_dir=tmp_path / "first", root=tmp_path)
    second = evaluate_predictions(4, foundation, "heuristic", "tree:DominikOctober",
                                  "Heuristic", "TreeDominik", seed=7, log_every=2,
                                  output_dir=tmp_path / "second", root=tmp_path)
    assert first["rows"] == second["rows"]
    assert first["summary"] == second["summary"]
    assert len(first["rows"]) == 4
    assert first["rows"][0]["archetype"] == "none"
    assert first["rows"][0]["population_weight"] == 1
    assert first["rows"][1]["archetype"] in ("Dominik", "heuristic")
    for row in first["rows"]:
        assert 0 <= row["error"] <= 1
        assert math.isclose(sum(row["predicted_" + rank] for rank in "JQK"), 1)
        assert math.isclose(row["population_weight"] + row["archetype_weight"] +
                            row["personal_weight"], 1)
    output = first["output_dir"]
    assert len((output / "games.jsonl").read_text().splitlines()) == 4
    assert len((output / "predictions.csv").read_text().splitlines()) == 5
    assert "<svg" in (output / "prediction_error.svg").read_text()
    server = {json.loads(line)["game_id"]: json.loads(line)
              for line in (output / "games.jsonl").read_text().splitlines()}
    observed_path = output / "PREDICTORS_MEMORY" / "evaluation" / "observer_games.jsonl"
    for line in observed_path.read_text().splitlines():
        observed = json.loads(line)
        if server[observed["game_id"]]["result"]["reason"] == "fold":
            assert observed["target"]["private_card"] is None


def test_existing_predictor_is_reused_and_duplicate_seed_is_rejected(tmp_path):
    foundation = make_inputs(tmp_path)
    first = evaluate_predictions(2, foundation, "heuristic", "tree:DominikOctober",
                                 "Heuristic", "TreeDominik", seed=11, predictor="shared",
                                 output_dir=tmp_path / "third", root=tmp_path)
    resumed = evaluate_predictions(2, foundation, "heuristic", "tree:DominikOctober",
                                   "Heuristic", "TreeDominik", seed=12, predictor="shared",
                                   output_dir=tmp_path / "fourth", root=tmp_path)
    assert first["summary"]["starting_target_hands"] == 0
    assert resumed["summary"]["starting_target_hands"] == 2
    assert resumed["summary"]["next_target_hands"] == 4
    assert resumed["rows"][0]["archetype"] in ("Dominik", "heuristic")
    memory_path = tmp_path / "PREDICTORS_MEMORY" / "shared" / "observer_games.jsonl"
    assert len(memory_path.read_text().splitlines()) == 4
    with pytest.raises(ValueError, match="already in predictor memory"):
        evaluate_predictions(2, foundation, "heuristic", "tree:DominikOctober",
                             "Heuristic", "TreeDominik", seed=12, predictor="shared",
                             output_dir=tmp_path / "duplicate", root=tmp_path)


def test_paused_evaluation_never_changes_memory(tmp_path):
    foundation = make_inputs(tmp_path)
    evaluate_predictions(2, foundation, "heuristic", "tree:DominikOctober",
                         "Heuristic", "TreeDominik", seed=20, predictor="shared",
                         output_dir=tmp_path / "training", root=tmp_path)
    memory_path = tmp_path / "PREDICTORS_MEMORY" / "shared" / "observer_games.jsonl"
    before = memory_path.read_bytes()
    paused = evaluate_predictions(4, foundation, "heuristic", "tree:DominikOctober",
                                  "Heuristic", "TreeDominik", seed=21, predictor="shared",
                                  no_learn=True, output_dir=tmp_path / "paused", root=tmp_path)
    assert memory_path.read_bytes() == before
    assert paused["summary"]["starting_target_hands"] == 2
    assert paused["summary"]["next_target_hands"] == 2
    assert len({row["archetype"] for row in paused["rows"]}) == 1
    assert len({row["population_weight"] for row in paused["rows"]}) == 1
    assert len({row["archetype_weight"] for row in paused["rows"]}) == 1
    assert len({row["personal_weight"] for row in paused["rows"]}) == 1
    fresh = evaluate_predictions(2, foundation, "heuristic", "tree:DominikOctober",
                                 "Heuristic", "TreeDominik", seed=21, no_learn=True,
                                 output_dir=tmp_path / "fresh", root=tmp_path)
    assert all(row["archetype"] == "none" for row in fresh["rows"])
    assert all(row["population_weight"] == 1 for row in fresh["rows"])


@pytest.mark.parametrize("target", ["DominikTree", "HeuristicBot"])
def test_action_benchmark_frozen_and_reproducible(tmp_path, target, monkeypatch):
    from leduc.range import action_evaluation as evaluation

    foundation = make_inputs(tmp_path)
    seen = []
    score = evaluation.score_hand

    def track(record, rank, models, data, groups):
        seen.append((record["game_id"], data.get("hand_count", 0)))
        return score(record, rank, models, data, groups)

    monkeypatch.setattr(evaluation, "score_hand", track)
    fresh = evaluation.evaluate_actions(foundation, target, 0, hands=6, root=tmp_path)
    trained = evaluation.evaluate_actions(foundation, target, 24, hands=6, root=tmp_path)
    assert trained == evaluation.evaluate_actions(foundation, target, 24, hands=6, root=tmp_path)
    assert [n for _, n in seen] == [0] * 6 + [24] * 12
    assert [game for game, _ in seen] == [game for game, _ in seen[:6]] * 3
    assert fresh["decisions"] == trained["decisions"] >= 6
    assert not (tmp_path / "PREDICTORS_MEMORY").exists()
    for mode in ["known_rank", "estimated_range"]:
        assert 0 <= trained[mode]["accuracy"] <= 1
        assert 0 < trained[mode]["mean_true_probability"] <= 1
        assert trained[mode]["log_loss"] >= 0


def test_uniform_guess_uses_legal_outcomes_at_each_decision():
    from leduc.range.action_evaluation import blind_metrics, metrics

    samples = [("call", {"fold": 0.1, "call": 0.9}),
               ("check", {"check": 0.2, "big": 0.6, "very_big": 0.2})]
    guess = blind_metrics(samples)
    assert guess["accuracy"] == (1 / 2 + 1 / 3) / 2
    assert guess["mean_true_probability"] == guess["accuracy"]
    assert guess["log_loss"] == pytest.approx(math.log(6) / 2)
    result = metrics(samples)
    assert result["accuracy"] == 0.5
    assert result["mean_true_probability"] == pytest.approx(0.55)
    assert result["log_loss"] == pytest.approx(-math.log(0.18) / 2)


def test_action_groups_score_final_range_and_count_only_facing_folds():
    from collections import defaultdict
    from leduc.range.action_evaluation import score_hand, group_metrics
    from leduc.range.evaluation import final_prediction

    game = Game([20, 20], dealer=0, hole_cards=["Kh", "Qs"], board="Qh")
    for _ in range(3):
        game.apply({"action": "check_call"})
    game.apply({"action": "raise", "target": 19})
    game.apply({"action": "check_call"})
    observed = observer_record(game.server_record(), 0)
    models = {"population": CountModel()}
    groups = defaultdict(list)
    assert len(list(score_hand(observed, "Q", models, {}, groups))) == 3
    assert groups["final_rank"] == [("Q", final_prediction(observed, models, {})[0])]
    summary = group_metrics(groups)
    assert summary["nuts"]["count"] == 2
    assert summary["nuts"]["facing"] == 1
    assert summary["nuts"]["folds"] == 0
    assert summary["facing_all_in"]["count"] == 1
    assert summary["preflop"]["count"] == 1
