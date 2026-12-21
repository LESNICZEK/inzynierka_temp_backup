from leduc.gui.predictor import PredictorWindow
from leduc.range.foundation import atomic_gzip_json
from leduc.range.memory import PredictorMemory
from leduc.game import Game


def make_memory(tmp_path):
    foundation = tmp_path / "foundation"
    foundation.mkdir()
    atomic_gzip_json(foundation / "model.json.gz", {
        "format": "leduc-range/1",
        "models": {name: {} for name in ("population", "Dominik", "heuristic")}})
    return PredictorMemory("one", foundation, tmp_path)


def test_empty_predictor_browser_has_no_automatic_hands(qtbot, tmp_path):
    memory = make_memory(tmp_path)
    window = PredictorWindow(memory)
    qtbot.addWidget(window)
    assert window.list.count() == 0
    assert memory.records() == []


def test_history_import_keeps_active_prediction_and_updates_browser(qtbot, tmp_path):
    memory = make_memory(tmp_path)
    for index in range(2):
        game = Game([20, 20], names=["Observer", "Target"])
        while not game.complete:
            game.apply({"action": "check_call"})
        memory.import_hand(game.server_record(), 0)
        if index == 0:
            active = memory.snapshot("Target")
    window = PredictorWindow(memory)
    qtbot.addWidget(window)
    assert window.list.count() == 2
    assert active["model"].hand_count == 1
    assert memory.snapshot("Target")["model"].hand_count == 2
