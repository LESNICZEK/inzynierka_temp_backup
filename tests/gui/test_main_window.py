import threading

import pytest
from PyQt6.QtCore import Qt

from leduc.game import Game
from leduc.gui.controller import GameController
from leduc.gui.main_window import MainWindow


def controller(tmp_path, players=2):
    names = ["Human", "Bot", "Third"][:players]
    return GameController(names, [30] * players, ["human"] + ["heuristic"] * (players - 1),
                          tmp_path / "games.jsonl", seed=4)


def finish_hand(qtbot, window):
    for _ in range(20):
        if window.controller.record:
            return
        qtbot.waitUntil(lambda: window.controller.human.awaiting or window.controller.record,
                        timeout=3000)
        if window.controller.human.awaiting:
            assert window.controller.submit({"action": "check_call"})
            qtbot.wait(50)
    try:
        qtbot.waitUntil(lambda: window.controller.record is not None, timeout=3000)
    except Exception:
        raise AssertionError(window.status.text() +
                             " " + str(window.controller.game.events) +
                             f" queue={window.controller.human.actions.qsize()} closed={window.controller.human.closed} running={window.controller.thread.isRunning()}")


@pytest.mark.parametrize("players", [2, 3])
def test_startup_layout_and_clean_completion(qtbot, tmp_path, players):
    control = controller(tmp_path, players)
    window = MainWindow(control)
    qtbot.addWidget(window)
    control.start()
    qtbot.waitUntil(lambda: control.human.awaiting, timeout=3000)
    # The worker may start waiting before Qt processes its queued signal.
    qtbot.waitUntil(window.call_button.isEnabled, timeout=3000)
    assert window.raise_input.isEnabled()
    window.show()
    qtbot.wait(20)
    assert window.centralWidget().sizes()[1] > window.centralWidget().sizes()[0]
    assert not window.range_bars["J"].isVisibleTo(window)
    if players == 3:
        assert "heads-up only" in window.reasons.text()
    finish_hand(qtbot, window)
    assert control.record
    assert "is dealt in on the button" in window.action_feed.toPlainText()
    assert "checks" in window.action_feed.toPlainText()
    window.close()


def test_duplicate_click_and_short_call_text(qtbot, tmp_path):
    control = controller(tmp_path)
    window = MainWindow(control)
    qtbot.addWidget(window)
    window.decision = {"legal_actions": ["fold", "check_call"], "to_call": 10,
                       "min_raise_to": None, "max_raise_to": None}
    window.update_state({"public": {"pot": 12, "board": None, "dealer": 0,
                                    "stacks": [1, 20], "street_bets": [0, 10],
                                    "folded": [False, False], "actor": 0,
                                    "game_id": "test", "events": []},
                         "decision": window.decision})
    assert window.call_button.text() == "Call 1"
    assert not control.submit({"action": "check_call"})
    window.close()


def test_new_hand_carries_stacks_and_restart_resets(qtbot, tmp_path):
    control = controller(tmp_path)
    window = MainWindow(control)
    qtbot.addWidget(window)
    control.record = {"result": {"final_stacks": [24, 36]}}
    final = control.record["result"]["final_stacks"]
    previous_dealer = control.dealer
    control.new_hand()
    assert control.game.starting_stacks == final
    assert control.dealer != previous_dealer
    control.close()
    control.restart()
    assert control.game.starting_stacks == [30, 30]
    assert control.dealer == 0
    window.close()


def test_range_panel_shows_expert_weights_and_precise_evidence(qtbot, tmp_path):
    from leduc.range.model import CountModel, RangeInference
    model = CountModel()
    control = controller(tmp_path)
    control.foundation = model
    window = MainWindow(control)
    qtbot.addWidget(window)
    spot = {"street": "preflop", "board_rank": "none", "position": "first",
            "facing": "yes", "call_to_pot_bucket": "(0,.25]", "spr_bucket": "8+",
            "raise_count": "0", "last_aggressor": "observer",
            "preflop_aggressor": "observer", "preflop_closer": "none",
            "can_raise": True, "history_full": "preflop:observer:bet:false:very_small",
            "history_last_3": "preflop:observer:bet:false:very_small",
            "history_last_2": "preflop:observer:bet:false:very_small",
            "history_last_1": "preflop:observer:bet:false:very_small",
            "pot": 4, "to_call": 1}
    for _ in range(20):
        model.add(spot, "J", "call")
        model.add(spot, "Q", "fold")
        model.add(spot, "K", "fold")
    control.inference = RangeInference(model, "Qh")
    control.inference.update(spot, "call", ["fold", "call"], event={
        "action": "call", "paid": 1, "pot_before": 4})
    window.update_range(control.inference.range())
    assert window.expert_cells["population"][1].text() == "100.0%"
    assert not window.evidence_table.isHidden()
    assert window.reasons.isHidden()
    assert window.evidence_table.rowCount() == 1
    headers = [window.evidence_table.horizontalHeaderItem(column).text()
               for column in range(3)]
    assert headers == ["Situation", "Impact %", "What Happened"]
    situation = window.evidence_table.item(0, 0).text()
    assert "PREFLOP" in situation
    assert "SMALL CALL" in situation
    assert window.evidence_table.item(0, 1).text().endswith("%")
    movement = window.evidence_table.item(0, 2).text()
    assert movement.count("→") == 3
    assert all(rank + ":" in movement for rank in "JQK")
    policy = window.evidence_table.verticalScrollBarPolicy()
    assert policy == Qt.ScrollBarPolicy.ScrollBarAsNeeded
    window.close()


def test_predictor_import_runs_in_background_and_upgrades_next_hand(qtbot, tmp_path):
    from leduc.range.foundation import atomic_gzip_json
    from leduc.range.memory import PredictorMemory
    from leduc.range.model import CountModel
    foundation_path = tmp_path / "foundation"
    foundation_path.mkdir()
    atomic_gzip_json(foundation_path / "model.json.gz", {
        "format": "leduc-range/1", "models": {
            name: CountModel().counts for name in ["population", "Dominik", "heuristic"]}})
    memory = PredictorMemory("one", foundation_path, root=tmp_path)
    control = controller(tmp_path)
    control.predictor = memory
    control.foundation = memory.foundations["population"]
    control.foundations = memory.foundations
    game = Game([20, 20], hole_cards=["Qh", "Js"], board="Kh",
                names=["Human", "Bot"], player_kinds=["human", "bot"])
    while not game.complete:
        game.apply({"action": "check_call"})
    control.record = game.server_record()
    window = MainWindow(control)
    qtbot.addWidget(window)
    window.add_button.setEnabled(True)
    started = threading.Event()
    release = threading.Event()
    original_import = memory.import_hand

    def slow_import(record, observer_seat):
        started.set()
        release.wait(3)
        return original_import(record, observer_seat)

    memory.import_hand = slow_import
    window.add_button.click()
    qtbot.waitUntil(started.is_set, timeout=1000)
    assert window.add_button.text() == "Adding..."
    assert not window.new_button.isEnabled()
    assert not control.new_hand()
    release.set()
    qtbot.waitUntil(lambda: window.add_button.text() == "Added", timeout=3000)
    assert window.new_button.isEnabled()
    assert control.new_hand()
    assert control.range_hand_count == 1
    window.close()


def test_close_cancels_pending_human(qtbot, tmp_path):
    control = controller(tmp_path)
    window = MainWindow(control)
    qtbot.addWidget(window)
    control.start()
    qtbot.waitUntil(lambda: control.human.awaiting, timeout=3000)
    window.close()
    assert not control.thread.isRunning()


def hover_table(qtbot, window, widget):
    qtbot.mouseMove(window.table)
    qtbot.waitUntil(window.forecast.isHidden)
    qtbot.mouseMove(widget)
    qtbot.waitUntil(window.forecast.isVisible)
    grid = window.forecast.grid
    assert window.rect().contains(window.forecast.geometry())
    return [grid.itemAt(i).widget().text() for i in range(grid.count())]


def test_action_hover_on_rank_and_whole_range(qtbot, tmp_path):
    from leduc.range.model import CountModel

    control = controller(tmp_path)
    control.foundation = CountModel()
    control.dealer = 1
    window = MainWindow(control)
    qtbot.addWidget(window)
    window.show()
    control.start()
    qtbot.waitUntil(window.call_button.isEnabled)
    for rank in "JQK":
        cells = hover_table(qtbot, window, window.range_labels[rank])
        assert cells == hover_table(qtbot, window, window.range_bars[rank])
        assert f"Opponent replies · {rank}" in cells
        assert "Your action" in cells and cells.count("Check") == 2
        assert any(text.startswith("Bet to") for text in cells)
        assert any(text.endswith("%") and "." in text for text in cells)
    cells = hover_table(qtbot, window, window.range_hover)
    assert "Opponent replies · Full range" in cells
    assert "Bet / raise\n110%–200%" in cells
    assert "Bet / raise\n≥200%" in cells
    finish_hand(qtbot, window)
    qtbot.waitUntil(window.forecast.isHidden)
    qtbot.mouseMove(window.range_bars["J"])
    assert window.forecast.isHidden()
    window.close()


def test_hover_after_opponent_checks_two_chip_pot(qtbot, tmp_path):
    from leduc.observations import decision_view, public_state
    from leduc.range.model import CountModel, RangeInference

    control = controller(tmp_path)
    control.foundation = CountModel()
    game = Game([100, 100], dealer=0, hole_cards=["Ks", "Jh"], board="Qs")
    for _ in range(3):
        game.apply({"action": "check_call"})
    control.game = game
    control.inference = RangeInference(control.foundation, "Ks", "Qs")
    window = MainWindow(control)
    qtbot.addWidget(window)
    window.show()
    window.update_state({"public": public_state(game), "decision": decision_view(game)})
    cells = hover_table(qtbot, window, window.range_bars["K"])
    assert "Check" in cells and "Ends the round · no reply" in cells
    assert cells.count("Bet to 4 · 200%") == 1
    assert "Bet to 5 · 250%" in cells
    assert not any("All-in" in cell for cell in cells)
    assert "Fold" in cells and "Call" in cells
    grid = window.forecast.grid
    for row in (1, 3, 4):
        for column in range(3):
            style = grid.itemAtPosition(row, column).widget().styleSheet()
            assert "border-right" in style and "border-bottom" in style
    assert grid.itemAtPosition(3, 0).widget().text() == "Bet to 4 · 200%"
    assert grid.itemAtPosition(3, 1).widget().text() == "33.3%"
    assert grid.itemAtPosition(4, 2).widget().text() == "33.3%"
    window.raise_input.setValue(8)
    cells = hover_table(qtbot, window, window.range_hover)
    assert "Bet to 8 · 400%" not in cells
    assert len(game.events) == 4 and game.pot == 2
    window.close()
