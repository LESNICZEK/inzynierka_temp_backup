import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from leduc.game import Game
from leduc.observations import observer_record
from leduc.range.foundation import atomic_gzip_json
from leduc.range.memory import PredictorMemory
from leduc.range.model import CountModel


def foundation(tmp_path):
    path = tmp_path / "foundation"
    path.mkdir(exist_ok=True)
    atomic_gzip_json(path / "model.json.gz", {
        "format": "leduc-range/1", "version": "test",
        "models": {name: CountModel().counts for name in ["population", "Dominik", "heuristic"]}})
    return path


def server_record(target_card="Js", showdown=False):
    game = Game([20, 20], dealer=0, hole_cards=["Qh", target_card], board="Kh",
                names=["Observer", "Target"], player_kinds=["human", "bot"],
                bot_types=[None, "heuristic"])
    if showdown:
        while not game.complete:
            game.apply({"action": "check_call"})
    else:
        game.apply({"action": "raise", "target": 2})
        game.apply({"action": "fold"})
    return game.server_record()


def test_explicit_import_is_redacted_idempotent_and_isolated(tmp_path):
    first = PredictorMemory("one", foundation(tmp_path), root=tmp_path)
    second = PredictorMemory("two", foundation(tmp_path), root=tmp_path)
    record = server_record()
    assert not first.contains(record["game_id"])
    added = first.import_hand(record, 0)
    assert added["changed"]
    assert added["record"]["observer"]["private_card"] == "Qh"
    assert added["record"]["target"]["private_card"] is None
    assert "Js" not in json.dumps(added["record"])
    assert first.import_hand(record, 0)["status"] == "already_in_predictor"
    assert len(first.records()) == 1
    assert second.records() == []
    assert first.stats_path.is_file()
    assert first.models_path.is_file()


def test_showdown_reveal_and_three_player_rejection(tmp_path):
    memory = PredictorMemory("one", foundation(tmp_path), root=tmp_path)
    shown = memory.import_hand(server_record("Js", True), 0)["record"]
    assert shown["target"]["private_card"] == "Js"
    game = Game([20, 20, 20], hole_cards=["Qh", "Js", "Kh"], board="Qs")
    game.apply({"action": "raise", "target": 2})
    game.apply({"action": "fold"})
    game.apply({"action": "fold"})
    with pytest.raises(ValueError, match="heads-up"):
        memory.import_hand(game.server_record(), 0)


def test_no_memory_is_created_without_explicit_import(tmp_path):
    memory = PredictorMemory("one", foundation(tmp_path), root=tmp_path)
    assert memory.records() == []
    assert not memory.games_path.exists()
    assert memory.targets() == {}


def test_concurrent_imports_are_serialized_across_instances(tmp_path):
    shared_foundation = foundation(tmp_path)
    first = PredictorMemory("one", shared_foundation, root=tmp_path)
    second = PredictorMemory("one", shared_foundation, root=tmp_path)
    record = server_record()
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(
            lambda memory: memory.import_hand(record, 0), [first, second]))
    assert sum(result["changed"] for result in results) == 1
    assert len(first.records()) == 1
    assert first.stats_path.is_file()
    assert first.models_path.is_file()
