import json

from leduc.game import Game
from leduc.observations import spectator_record
from leduc.range.evaluation import final_prediction, prediction_error
from leduc.range.foundation import atomic_gzip_json
from leduc.range.memory import PredictorMemory
from leduc.range.model import CountModel
from leduc.range.observe import observe_hands
from leduc.records import append_jsonl


def foundation(tmp_path):
    path = tmp_path / "foundation"
    path.mkdir()
    atomic_gzip_json(path / "model.json.gz", {
        "format": "leduc-range/1", "version": "test",
        "models": {name: CountModel().counts
                   for name in ["population", "Dominik", "heuristic"]}})
    return path


def watched_game(game_id="watch", showdown=True):
    game = Game([20, 20], dealer=1, hole_cards=["Ks", "Qh"], board="Jh",
                names=["X", "Y"], player_kinds=["bot", "bot"],
                bot_types=["heuristic", "heuristic"])
    game.game_id = game_id
    if showdown:
        game.apply({"action": "raise", "target": 2})
        game.apply({"action": "check_call"})
        while not game.complete:
            game.apply({"action": "check_call"})
    else:
        game.apply({"action": "raise", "target": 2})
        game.apply({"action": "fold"})
    return game.server_record()


def test_spectator_import_trains_both_players_without_hidden_cards(tmp_path):
    memory = PredictorMemory("audience", foundation(tmp_path), root=tmp_path)
    result = memory.import_spectator_hand(watched_game(showdown=False))
    assert result["changed"]
    assert len(result["records"]) == 2
    assert {record["target"]["name"] for record in result["records"]} == {"X", "Y"}
    for record in result["records"]:
        assert record["observer"]["role"] == "spectator"
        assert record["observer"]["private_card"] is None
        assert record["target"]["private_card"] is None
    assert not memory.import_spectator_hand(watched_game(showdown=False))["changed"]
    assert len(memory.records()) == 2
    assert set(memory.targets()) == {"X", "Y"}
    assert all(data["hand_count"] == 1 for data in memory.targets().values())
    assert "Ks" not in json.dumps(result["records"])
    assert "Qh" not in json.dumps(result["records"])


def test_spectator_learning_improves_held_out_rank_prediction(tmp_path):
    source = tmp_path / "watched.jsonl"
    for index in range(12):
        append_jsonl(source, watched_game(f"watch-{index:02d}"))
    foundation_path = foundation(tmp_path)
    run = observe_hands(source, "audience", foundation_path, 12, root=tmp_path)
    assert run["summary"]["targets"] == {"X": 12, "Y": 12}
    memory = run["memory"]
    target_data = memory.targets()["X"]
    observed = spectator_record(watched_game("held-out"), 0)
    trained, _ = final_prediction(observed, memory.foundations, target_data)
    fresh, _ = final_prediction(observed, memory.foundations, None)
    trained_error = prediction_error(trained, "K")
    fresh_error = prediction_error(fresh, "K")
    assert trained_error < fresh_error
    assert trained["K"] > fresh["K"]


def test_spectator_showdown_is_the_only_reveal(tmp_path):
    memory = PredictorMemory("audience", foundation(tmp_path), root=tmp_path)
    result = memory.import_spectator_hand(watched_game(showdown=True))
    assert all(record["target"]["revealed"] for record in result["records"])
    assert {record["target"]["private_card"] for record in result["records"]} == {"Ks", "Qh"}
    assert all(record["observer"]["private_card"] is None
               for record in result["records"])
