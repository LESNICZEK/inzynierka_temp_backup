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


def test_fast_training_artifact_metrics_and_deterministic_player(tmp_path):
    log = tmp_path / "games.jsonl"
    make_log(log)
    output = tmp_path / "TREE_MODELS" / "Dominik" / "heads_up"
    payload, metrics = train_tree(log, "Dominik", output=output, quick=True)
    assert metrics["dataset"]["eligible_decisions"] > 10
    assert metrics["selected_feature_set"] in ("original", "compact")
    for key in ["feature_specification_version", "model_format_version",
                "source_sha256", "deployment_model_sha256", "versions"]:
        assert key in metrics["provenance"]
    for filename in ["model.joblib", "metrics.json", "report.txt", "action_tree.txt",
                     "sizing_tree.txt", "provenance.json"]:
        assert (output / filename).is_file()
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


def test_incompatible_artifact_is_loud(tmp_path):
    path = tmp_path / "model.joblib"
    joblib.dump({"format": "old"}, path)
    with pytest.raises(ValueError):
        load_artifact(path)
    with pytest.raises(FileNotFoundError):
        load_artifact(tmp_path / "missing.joblib")
