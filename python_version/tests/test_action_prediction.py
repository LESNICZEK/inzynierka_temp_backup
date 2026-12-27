from copy import deepcopy

import pytest

from leduc.game import Game
from leduc.observations import decision_view, observer_record
from leduc.range.actions import forecasts, preview_rows
from leduc.range.action_evaluation import score_hand
from leduc.range.contexts import build_context, legal_range_actions, observer_contexts
from leduc.range.live import LiveBlendedInference
from leduc.range.model import CountModel, RangeInference


def test_preview_preserves_state_and_matches_real_reply():
    game = Game([101, 81], dealer=1)
    game.apply({"action": "raise", "target": 9})
    game.apply({"action": "check_call"})
    inference = RangeInference(CountModel(), game.hole_cards[0], game.board)
    view = decision_view(game)
    before = deepcopy(view)
    rows = preview_rows(view, inference)
    assert view == before
    assert inference.trace == []
    assert [event.get("to") for event, _ in rows] == [None, 4, 6, 10, 15, 20, 30, 40, 50]
    for event, predictions in rows:
        for chances in predictions.values():
            assert sum(chances.values()) == pytest.approx(1)
            assert all("|" not in name for name in chances)
        if event["action"] == "check":
            assert "check" in predictions["Range"]
            assert "call" not in predictions["Range"]
        else:
            assert "call" in predictions["Range"]
            assert "check" not in predictions["Range"]
    assert "fold" in rows[-1][1]["Range"] and "call" in rows[-1][1]["Range"]
    assert not rows[-1][0]["all_in"]
    game.apply({"action": "raise", "target": 10})
    reply = decision_view(game)
    assert rows[3][1] == forecasts(inference, build_context(reply, 1, 0),
                                   legal_range_actions(reply))


def test_short_all_in_and_round_closures():
    game = Game([4, 30], dealer=1)
    inference = RangeInference(CountModel(), None)
    game.apply({"action": "check_call"})
    rows = preview_rows(decision_view(game), inference)
    assert all(event["action"] == "bet" for event, _ in rows)
    game.apply({"action": "raise", "target": 2})
    rows = preview_rows(decision_view(game), inference)
    assert len(rows) == 1
    assert rows[0][0]["to"] == 3
    assert set(rows[0][1]["J"]) == {"call", "fold"}
    game.apply({"action": "raise", "target": 3})
    assert not preview_rows(decision_view(game), inference)
    game.apply({"action": "fold"})
    row = observer_contexts(observer_record(game.server_record(), 0))[-1]
    assert set(row["legal_actions"]) == {"fold", "call"}


def test_blend_conditions_on_earlier_evidence_and_respects_blockers():
    game = Game([20, 20], dealer=1)
    view = decision_view(game)
    context = build_context(view, 0, 1)
    population = CountModel()
    expert = CountModel()
    population.add(context, "Q", "check", weight=10)
    expert.add(context, "Q", "bet", weight=10)
    data = {"archetype": "Dominik", "model": CountModel(),
            "weights": {"population": 0.5, "archetype": 0.5, "personal": 0}}
    models = {"population": population, "Dominik": expert}
    inference = LiveBlendedInference(models, data, "Js", "Jh")
    legal = ["check", "bet"]
    before = forecasts(inference, context, legal)
    assert "J" not in before
    assert before["Q"]["check"] == pytest.approx(0.5)
    inference.update(context, "check", legal)
    after = forecasts(inference, context, legal)
    assert after["Q"]["check"] > 0.9
    for action, probability in after["Range"].items():
        expected = sum(inference.range()[r] * after[r][action] for r in "QK")
        assert probability == pytest.approx(expected)


def test_scoring_uses_only_prefix_and_keeps_all_in_in_size_bucket():
    model = CountModel()
    game = Game([10, 10], dealer=1, hole_cards=["Js", "Ks"], board="Qh")
    context = build_context(decision_view(game), 0, 1)
    model.add(context, "J", "check", weight=20)
    game.apply({"action": "raise", "target": 9})
    game.apply({"action": "check_call"})
    record = observer_record(game.server_record(), 1)
    outcome, known, mixed = next(score_hand(record, "J", {"population": model}, {}))
    assert outcome == "extreme"
    assert known["check"] > mixed["check"]
    assert set(mixed) == {"check", "big", "very_big", "extreme"}
    record["board"] = "Kh"
    record["target"]["private_card"] = None
    assert next(score_hand(record, "J", {"population": model}, {})) == (outcome, known, mixed)


def test_legal_sizes_match_every_legal_chip_amount():
    from leduc.model_spec import range_size
    from leduc.range.actions import legal_sizes

    for pot in range(2, 101):
        for low, high in [(1, 1), (2, 5), (4, 99), (13, 51), (20, 21)]:
            context = {"pot": pot, "current_bet": 5, "min_raise_to": low + 5,
                       "max_raise_to": high + 5}
            expected = {range_size(amount / pot, amount == high)
                        for amount in range(low, high + 1)}
            assert legal_sizes(context) == expected


def test_screenshot_pot_fourteen_preview_and_custom_size():
    game = Game([100, 100], dealer=0, hole_cards=["Kh", "Qs"], board="Qh")
    for target in [2, 6]:
        game.apply({"action": "raise", "target": target})
    for _ in range(2):
        game.apply({"action": "check_call"})
    view = decision_view(game)
    inference = RangeInference(CountModel(), "Kh", "Qh")
    assert view["pot"] == 14
    rows = preview_rows(view, inference, 93)
    assert [event["to"] for event, _ in rows] == [4, 7, 10, 14, 21, 28, 35]
    assert all(not event["all_in"] for event, _ in rows)
    custom = preview_rows(view, inference, 13)
    assert [event["to"] for event, _ in custom].count(13) == 1


def test_preview_cap_uses_increment_and_preserves_affordable_all_in():
    from leduc.range.actions import preview_actions

    for stack, expected in [(100, 15), (13, 12)]:
        game = Game([stack, 100], dealer=0)
        game.apply({"action": "raise", "target": 3})
        view = decision_view(game)
        targets = [a["target"] for a in preview_actions(view)]
        assert targets[0] == 6 and targets[-1] == expected
        assert targets == sorted(set(targets))
        game.apply({"action": "raise", "target": targets[-1]})
        assert game.events[-1]["all_in"] == (stack == 13)


def test_bayesian_split_preserves_tree_features_and_all_in():
    from leduc.model_spec import range_size, size_outcome
    from leduc.range.model import event_size
    from leduc.tree.features import action_token
    for ratio, label in [(1.09, "big"), (1.1, "very_big"), (1.99, "very_big"),
                         (2, "extreme"), (9.6, "extreme")]:
        assert range_size(ratio, False) == label + "|false"
        assert range_size(ratio, True) == label + "|true"
    assert size_outcome(2, True) == "very_big|true"
    game = Game([100, 100], dealer=1)
    game.apply({"action": "raise", "target": 4})
    event = game.events[-1]
    assert event_size(event) == "extreme|false"
    assert action_token(event, 0, [1]).endswith(":very_big")
    context = build_context(decision_view(game), 1, 0)
    assert context["history_full"].endswith(":extreme")
