import json

import joblib
import pytest

from leduc import model_spec as spec
from leduc.game import Game
from leduc.players import Player
from leduc.records import append_jsonl
from leduc.session import play_hand
from leduc.tree.artifacts import load_artifact
from leduc.tree.train import merge_size_labels, split_hands, train_tree
from leduc.tree_player import TreePlayer


class PatternPlayer(Player):
    def __init__(self, nickname, target):
        super().__init__(nickname)
        self.target = target

    def choose_action(self, view):
        if view["seat"] != self.target:
            return {"action": "check_call"}
        mode = view["game_id"]
        return {"action": "check_call"}


def make_log(path):
    for index in range(18):
        game = Game([30, 30], dealer=0,
                    hole_cards=["Ks", "Qh"], board="Jh",
                    names=["Dominik", "Bot"], player_kinds=["human", "bot"],
                    bot_types=[None, "heuristic"])
        mode = index % 3
        if mode == 0:
            game.apply({"action": "raise", "target": 2})
            game.apply({"action": "fold"})
        elif mode == 1:
            game.apply({"action": "check_call"})
            game.apply({"action": "raise", "target": 2 + index % 4})
            game.apply({"action": "check_call"})
            while not game.complete:
                game.apply({"action": "check_call"})
        else:
            while not game.complete:
                game.apply({"action": "check_call"})
        append_jsonl(path, game.server_record())


def test_hand_disjoint_split():
    rows = [{"game_id": str(index // 2)} for index in range(20)]
    train, test, holdout = split_hands(rows)
    assert holdout
    assert not {row["game_id"] for row in train} & {row["game_id"] for row in test}


def test_rare_merging_never_crosses_all_in():
    rows = []
    for bucket in spec.SIZE_BUCKETS:
        for all_in in [False, True]:
            rows.append({"size_target": f"{bucket}|{str(all_in).lower()}",
                         "size_ratio": 0.3})
    merge_size_labels(rows)
    for original, row in zip([f"{bucket}|{str(all_in).lower()}"
                              for bucket in spec.SIZE_BUCKETS for all_in in [False, True]], rows):
        assert row["size_target"].rsplit("|", 1)[1] == original.rsplit("|", 1)[1]


def test_fast_training_artifact_metrics_and_deterministic_player(tmp_path, capsys):
    log = tmp_path / "games.jsonl"
    make_log(log)
    output = tmp_path / "TREE_MODELS" / "Dominik" / "heads_up"
    payload, metrics = train_tree(log, "Dominik", output=output, quick=True)
    progress = capsys.readouterr().out
    assert "Training data:" in progress
    assert "Action search (original features): 0/9 configurations" in progress
    assert "Action search (original features): 9/9 configurations" in progress
    assert "Action search (compact features): 9/9 configurations" in progress
    assert "Fitting deployment models and writing artifacts" in progress
    assert metrics["dataset"]["eligible_decisions"] > 10
    assert metrics["selected_feature_set"] in ("original", "compact")
    for key in ["feature_specification_version", "model_format_version",
                "source_sha256", "deployment_model_sha256", "versions"]:
        assert key in metrics["provenance"]
    for filename in ["model.joblib", "metrics.json", "report.txt", "action_tree.txt",
                     "sizing_tree.txt", "provenance.json"]:
        assert (output / filename).is_file()
    assert "feature_14" not in (output / "action_tree.txt").read_text()
    assert "categorical__" in (output / "action_tree.txt").read_text()
    assert load_artifact(output / "model.joblib")["scope"] == "heads_up"
    game = Game([30, 30], dealer=0, hole_cards=["Ks", "Qh"], board="Jh")
    players = [TreePlayer("Dominik", output / "model.joblib"),
               TreePlayer("Bot", output / "model.joblib")]
    record = play_hand(game, players)
    assert game.complete
    assert sum(record["result"]["payoffs"]) == 0
    from leduc.simulation import run_simulation
    run = run_simulation(1, ["heuristic", "tree:Dominik"], ["Bot", "Tree"],
                         seed=7, workers=2, root=tmp_path, run_id="tree-sim")
    assert run["results"]["completed_hands"] == 2


def test_date_filter_selects_october_only(tmp_path):
    log = tmp_path / "games.jsonl"
    make_log(log)
    records = []
    import json
    for index, line in enumerate(log.read_text().splitlines()):
        record = json.loads(line)
        record["finished_at"] = ("2026-10-15T00:00:00+00:00" if index % 2
                                 else "2026-11-15T00:00:00+00:00")
        records.append(record)
    log.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    _, metrics = train_tree(log, "Dominik", output=tmp_path / "october",
                            quick=True, before="2026-11-01")
    assert metrics["dataset"]["unique_hands"] == 9
    assert metrics["dataset"]["exclusions"]["after_date_limit"] == 9
    assert metrics["provenance"]["configuration"]["before"].startswith("2026-11-01")


def test_incompatible_artifact_is_loud(tmp_path):
    path = tmp_path / "model.joblib"
    joblib.dump({"format": "old"}, path)
    with pytest.raises(ValueError):
        load_artifact(path)
    with pytest.raises(FileNotFoundError):
        load_artifact(tmp_path / "missing.joblib")


def test_rare_strength_gets_more_weight_independently_of_action():
    from leduc.tree.train import strength_weights

    rows = [{"hand_strength": "preflop", "target": "continue"} for _ in range(8)]
    rows += [{"hand_strength": "nuts", "target": move} for move in ["fold", "raise"]]
    weights = strength_weights(rows, "target")
    assert weights[-1] == weights[-2] == 2 * weights[0]
    assert strength_weights(rows, "size_target") is None
