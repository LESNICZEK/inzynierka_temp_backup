from leduc.game import Game
from leduc.gui.narration import (card_text, deal_lines, event_line,
                                 record_state, result_lines)


def complete_record():
    game = Game([20, 20], dealer=0, hole_cards=["Qh", "Js"], board="Kh",
                names=["Dominik", "Kuba"])
    game.apply({"action": "check_call"})
    game.apply({"action": "raise", "target": 2})
    game.apply({"action": "check_call"})
    while not game.complete:
        game.apply({"action": "check_call"})
    return game.server_record()


def test_readable_deal_actions_and_result():
    record = complete_record()
    lines = deal_lines(record)
    assert lines == ["Kuba is dealt in on the button−1.",
                     "Dominik is dealt in on the button."]
    actions = [event_line(event) for event in record["events"]]
    assert actions[:3] == ["Kuba checks.", "Dominik bets 2.", "Kuba calls 2."]
    assert "Public card: K♥." in actions
    assert result_lines(record)


def test_replay_reconstructs_each_prefix():
    record = complete_record()
    initial = record_state(record, 0)
    assert initial["pot"] == 2
    assert initial["board"] is None
    assert initial["actor"] == 1
    first = record_state(record, 1)
    assert first["actor"] == 0
    assert first["pot"] == 2
    bet = record_state(record, 2)
    assert bet["street_bets"] == [2, 0]
    assert bet["pot"] == 4
    board = record_state(record, 4)
    assert board["board"] == "Kh"
    assert board["street_bets"] == [0, 0]
    final = record_state(record, len(record["events"]))
    assert final["actor"] is None
    assert card_text("Qh") == "Q♥"
