import json
import random

import pytest

from leduc.game import Game, hand_value
from leduc.observations import decision_view, observer_record


def make_game(stacks, dealer=0, holes=None, board="Kh"):
    count = len(stacks)
    holes = holes or ["Js", "Qh", "Ks"][:count]
    return Game(stacks, dealer=dealer, hole_cards=holes, board=board)


def check(game):
    game.apply({"action": "check_call"})


def raise_to(game, target):
    game.apply({"action": "raise", "target": target})


@pytest.mark.parametrize(
    "stacks,dealer,order",
    [
        ([20, 20], 0, [1, 0]),
        ([20, 20], 1, [0, 1]),
        ([20, 20, 20], 0, [1, 2, 0]),
        ([20, 20, 20], 1, [2, 0, 1]),
        ([20, 20, 20], 2, [0, 1, 2]),
    ],
)
def test_dealer_acts_last_on_both_streets(stacks, dealer, order):
    game = make_game(stacks, dealer=dealer)
    assert game.order == order
    assert game.pot == len(stacks)
    assert game.street_bets == [0] * len(stacks)
    for seat in order:
        assert game.actor == seat
        check(game)
    assert game.street == "postflop"
    assert game.board == "Kh"
    for seat in order:
        assert game.actor == seat
        check(game)
    assert game.complete


def test_opening_minima_and_no_limit_maximums():
    game = make_game([20, 21])
    assert game.actor == 1
    assert game.min_raise_to(1) == 2
    assert game.max_raise_to(1) == 20
    with pytest.raises(ValueError):
        raise_to(game, 1)
    raise_to(game, 2)
    check(game)
    assert game.street == "postflop"
    assert game.actor == 1
    assert game.min_raise_to(1) == 4
    assert game.max_raise_to(1) == 18
    with pytest.raises(ValueError):
        raise_to(game, 3)
    raise_to(game, 18)
    assert game.stacks[1] == 0


def test_full_raises_update_the_minimum_increment():
    game = make_game([30, 30])
    raise_to(game, 2)
    assert game.actor == 0
    assert game.min_raise_to(0) == 4
    raise_to(game, 4)
    assert game.actor == 1
    assert game.min_raise_to(1) == 6
    raise_to(game, 6)
    assert game.actor == 0
    assert game.min_raise_to(0) == 8
    assert game.max_raise_to(0) == 29


def test_cumulative_short_all_ins_do_not_reopen_raising():
    game = make_game([5, 20, 4])
    raise_to(game, 2)
    assert game.actor == 2
    assert game.min_raise_to(2) == 3
    raise_to(game, 3)
    assert game.events[-1]["full_raise"] is False
    assert game.actor == 0
    assert game.min_raise_to(0) == 4
    raise_to(game, 4)
    assert game.events[-1]["full_raise"] is False
    assert game.actor == 1
    assert game.to_call() == 2
    assert "raise" not in game.legal_actions()
    check(game)
    assert game.complete
    assert game.result["reason"] == "showdown"
    assert game.board == "Kh"
    assert game.street == "preflop"


def test_short_call_pays_only_remaining_stack_and_runs_out_board():
    game = make_game([2, 20], holes=["Ks", "Qh"], board="Js")
    raise_to(game, 10)
    assert game.actor == 0
    assert game.to_call() == 10
    assert game.stacks[0] == 1
    assert game.legal_actions() == ["fold", "check_call"]
    check(game)
    call = next(event for event in game.events if event.get("action") == "call")
    assert call["paid"] == 1
    assert game.contributed == [2, 11]
    assert game.complete
    assert game.board == "Js"
    assert game.result["reason"] == "showdown"


def test_fold_finishes_without_revealing_future_board():
    game = make_game([20, 20])
    raise_to(game, 2)
    game.apply({"action": "fold"})
    assert game.complete
    assert game.result["reason"] == "fold"
    assert game.result["winner_seats"] == [1]
    assert game.board is None
    assert not any(event["type"] == "board_revealed" for event in game.events)


def test_pair_rank_and_tie_ordering():
    assert hand_value("Js", "Jh") > hand_value("Ks", "Qh")
    assert hand_value("Ks", "Qh") > hand_value("Qs", "Jh")
    assert hand_value("Qs", "Jh") > hand_value("Js", "Kh")
    assert hand_value("Js", "Jh") == hand_value("Jh", "Js")


def test_main_side_split_and_explicit_refund():
    game = make_game([4, 6, 10], holes=["Ks", "Kh", "Qh"], board="Js")
    raise_to(game, 5)
    raise_to(game, 9)
    check(game)
    assert game.complete
    assert game.contributed == [4, 6, 10]
    assert game.paid_out == [6, 10, 4]
    assert game.result["winner_seats"] == [0, 1]
    kinds = [entry["kind"] for entry in game.result["settlements"]]
    assert kinds == ["main_pot", "side_pot", "refund"]
    refund = game.result["settlements"][-1]
    assert refund["contributors"] == [2]
    assert refund["winner_seats"] == []


def test_uncalled_refund_recipient_is_not_a_winner():
    game = make_game([2, 3, 20], holes=["Ks", "Qh", "Js"], board="Kh")
    raise_to(game, 2)
    raise_to(game, 10)
    check(game)
    assert game.complete
    assert game.contributed == [2, 3, 11]
    assert game.paid_out == [6, 2, 8]
    assert game.result["winner_seats"] == [0, 1]
    assert 2 not in game.result["winner_seats"]
    assert game.result["settlements"][-1] == {
        "level": 11,
        "amount": 8,
        "contributors": [2],
        "eligible_seats": [2],
        "winner_seats": [],
        "odd_chip_recipients": [],
        "kind": "refund",
    }


def test_odd_chip_goes_clockwise_after_dealer():
    game = make_game([20, 20, 20], holes=["Ks", "Kh", "Qh"], board="Js")
    raise_to(game, 2)
    check(game)
    check(game)
    for _ in range(3):
        check(game)
    assert game.complete
    assert game.pot == 9
    assert game.result["winner_seats"] == [0, 1]
    assert game.paid_out == [4, 5, 0]
    main = game.result["settlements"][0]
    assert main["odd_chip_recipients"] == [1]


def test_illegal_actions_and_out_of_turn_views_fail():
    game = make_game([20, 20])
    assert game.legal_actions(0) == []
    bad_actions = [
        None,
        {},
        {"action": "unknown"},
        {"action": "fold"},
        {"action": "raise"},
        {"action": "raise", "target": True},
        {"action": "raise", "target": 1},
        {"action": "raise", "target": 100},
    ]
    for action in bad_actions:
        before = (list(game.stacks), list(game.street_bets), game.actor)
        with pytest.raises(ValueError):
            game.apply(action)
        assert (game.stacks, game.street_bets, game.actor) == before
    raise_to(game, 19)
    check(game)
    assert game.complete
    with pytest.raises(ValueError, match="complete"):
        check(game)


def test_decision_view_hides_cards_and_is_deep_copied():
    game = make_game([20, 20, 20])
    view = decision_view(game)
    assert view["seat"] == 1
    assert view["private_card"] == "Qh"
    assert view["board"] is None
    assert "future_board" not in view
    assert "hole_cards" not in view
    assert "Js" not in json.dumps(view)
    assert "Ks" not in json.dumps(view)
    check(game)
    view = decision_view(game)
    view["stacks"][0] = -999
    view["events"][0]["action"] = "changed"
    view["legal_actions"].append("raise")
    assert game.stacks[0] == 19
    assert game.events[0]["action"] == "check"
    assert game.legal_actions() == ["check_call", "raise"]
    with pytest.raises(ValueError):
        decision_view(make_game([1, 1]))


def test_observer_redaction_hides_folded_target_everywhere():
    game = make_game([20, 20], holes=["Js", "Qh"])
    raise_to(game, 2)
    game.apply({"action": "fold"})
    observed = observer_record(game.server_record(), 1)
    assert observed["observer"]["private_card"] == "Qh"
    assert observed["target"]["private_card"] is None
    assert observed["target"]["revealed"] is False
    assert "Js" not in json.dumps(observed)
    assert all("hole_cards" not in player for player in observed["players"])


def test_observer_redaction_reveals_live_target_at_showdown():
    game = make_game([20, 20], holes=["Js", "Qh"], board="Jh")
    for _ in range(4):
        check(game)
    observed = observer_record(game.server_record(), 0)
    assert observed["observer"]["private_card"] == "Js"
    assert observed["target"]["private_card"] == "Qh"
    assert observed["target"]["revealed"] is True


def test_chip_conservation_over_seeded_random_legal_actions():
    for seed in range(120):
        rng = random.Random(seed)
        count = 2 + seed % 2
        stacks = [rng.randint(2, 30) for _ in range(count)]
        game = Game(stacks, dealer=rng.randrange(count), rng=rng)
        for _ in range(200):
            if game.complete:
                break
            action = rng.choice(game.legal_actions())
            if action == "raise":
                target = rng.randint(
                    game.min_raise_to(game.actor), game.max_raise_to(game.actor)
                )
                game.apply({"action": action, "target": target})
            else:
                game.apply({"action": action})
            assert all(stack >= 0 for stack in game.stacks)
        assert game.complete
        record = game.server_record()
        cards = game.hole_cards + ([game.board] if game.board else [])
        assert len(cards) == len(set(cards))
        assert sum(game.paid_out) == game.pot
        assert sum(game.result["payoffs"]) == 0
        assert sum(game.result["final_stacks"]) == sum(stacks)
        for seat in range(count):
            assert game.result["final_stacks"][seat] == (
                stacks[seat] - game.contributed[seat] + game.paid_out[seat]
            )
        assert record["result"]["pot"] == game.pot
