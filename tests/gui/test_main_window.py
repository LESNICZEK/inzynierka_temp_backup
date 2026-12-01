import pytest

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
        raise AssertionError(window.activity.toPlainText() + " " + window.status.text() +
                             " " + str(window.controller.game.events) +
                             f" queue={window.controller.human.actions.qsize()} closed={window.controller.human.closed} running={window.controller.thread.isRunning()}")


@pytest.mark.parametrize("players", [2, 3])
def test_startup_layout_and_clean_completion(qtbot, tmp_path, players):
    control = controller(tmp_path, players)
    window = MainWindow(control)
    qtbot.addWidget(window)
    control.start()
    qtbot.waitUntil(lambda: control.human.awaiting, timeout=3000)
    assert window.call_button.isEnabled()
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


def test_close_cancels_pending_human(qtbot, tmp_path):
    control = controller(tmp_path)
    window = MainWindow(control)
    qtbot.addWidget(window)
    control.start()
    qtbot.waitUntil(lambda: control.human.awaiting, timeout=3000)
    window.close()
    assert not control.thread.isRunning()
