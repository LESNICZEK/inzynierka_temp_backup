import json
import threading

from leduc.game import Game
from leduc.gui.controller import GameController
from leduc.gui.history import HistoryWindow
from leduc.gui.predictor import PredictorWindow
from leduc.range.foundation import atomic_gzip_json
from leduc.range.memory import PredictorMemory
from leduc.range.model import CountModel
from leduc.records import append_jsonl


def test_history_and_predictor_views_are_different(qtbot, tmp_path):
    game = Game([20, 20], hole_cards=["Qh", "Js"], board="Kh",
                names=["Human", "Target"], player_kinds=["human", "bot"])
    game.apply({"action": "raise", "target": 2})
    game.apply({"action": "fold"})
    record = game.server_record()
    log = tmp_path / "games.jsonl"
    append_jsonl(log, record)
    foundation = tmp_path / "foundation"
    foundation.mkdir()
    atomic_gzip_json(foundation / "model.json.gz", {
        "format": "leduc-range/1", "models": {
            name: CountModel().counts for name in ["population", "Dominik", "heuristic"]}})
    memory = PredictorMemory("one", foundation, root=tmp_path)
    control = GameController(["Human", "Target"], [20, 20], ["human", "heuristic"],
                             log, predictor=memory)
    history = HistoryWindow(log, control)
    qtbot.addWidget(history)
    assert history.table.seats[1].cards.text() == "J♠"
    assert "Target bets 2." not in history.details.toPlainText()
    history.next.click()
    assert "Target bets 2." in history.details.toPlainText()
    history.next.click()
    assert "Human folds." in history.details.toPlainText()
    history.pot_filter.setValue(100)
    assert history.list.count() == 0
    history.pot_filter.setValue(0)
    history.id_filter.setText(record["game_id"])
    assert history.list.count() == 1
    history.id_filter.setText("missing-id")
    assert history.list.count() == 0
    history.id_filter.setText("Target")
    assert history.list.count() == 1
    started = threading.Event()
    release = threading.Event()
    original_import = memory.import_hand

    def slow_import(server_record, observer_seat):
        started.set()
        release.wait(3)
        return original_import(server_record, observer_seat)

    memory.import_hand = slow_import
    history.add.click()
    qtbot.waitUntil(started.is_set, timeout=1000)
    assert history.add.text() == "Adding..."
    assert not history.add.isEnabled()
    assert not control.new_hand()
    release.set()
    qtbot.waitUntil(lambda: history.add.text() == "Added", timeout=3000)
    predictor = PredictorWindow(memory)
    qtbot.addWidget(predictor)
    assert "Js" not in predictor.details.toPlainText()
    assert "Qh" in predictor.details.toPlainText()
    assert not history.add.isEnabled()
    control.close()
