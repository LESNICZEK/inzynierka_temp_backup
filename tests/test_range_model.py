import math

from leduc import model_spec as spec
from leduc.range.contexts import BACKOFF_FIELDS, context_keys
from leduc.range.model import (CountModel, RangeInference, hand_candidate_weights,
                               normalize, public_hand_nll)


def context(street="preflop"):
    values = {"street": street, "board_rank": "none", "position": "first",
              "facing": "no", "call_to_pot_bucket": "zero", "spr_bucket": "8+",
              "raise_count": "0", "last_aggressor": "none",
              "preflop_aggressor": "none", "preflop_closer": "none",
              "can_raise": True, "history_full": "none", "history_last_3": "none",
              "history_last_2": "none", "history_last_1": "none"}
    return values


def test_empty_and_masked_distributions_are_normalized():
    model = CountModel()
    empty = model.action_distribution("J", context(), ["check", "bet"])
    assert empty == {"check": 0.5, "bet": 0.5}
    for _ in range(8):
        model.add(context(), "K", "bet")
    masked = model.action_distribution("K", context(), ["check", "bet"])
    assert math.isclose(sum(masked.values()), 1)
    assert masked["bet"] > masked["check"]
    assert model.action_distribution("K", context(), ["check"]) == {"check": 1.0}


def test_sparse_context_shrinks_toward_broader_levels():
    model = CountModel()
    fine = context()
    fine["history_full"] = "rare"
    for _ in range(20):
        model.add(context(), "Q", "check")
    model.add(fine, "Q", "bet")
    distribution, trace = model.action_distribution("Q", fine, ["check", "bet"], trace=True)
    assert 0 < distribution["bet"] < 0.5
    assert trace
    assert len(context_keys(fine)) == 11 == len(BACKOFF_FIELDS)


def test_sequential_updates_keep_history_and_freeze_at_fold():
    model = CountModel()
    for _ in range(20):
        model.add(context(), "K", "bet")
        model.add(context(), "J", "check")
    inference = RangeInference(model, "Qh")
    after = inference.update(context(), "bet", ["check", "bet"],
                             spec.size_outcome(0.8, False))
    assert after["K"] > after["J"]
    before_second = after
    inference.update(context(), "check", ["check", "bet"])
    assert inference.range()["J"] > before_second["J"]
    folded = inference.update(context(), "fold", ["fold", "call"])
    assert inference.update(context(), "bet", ["check", "bet"]) == folded


def test_board_blockers_do_not_reset_behavioral_evidence():
    model = CountModel()
    for _ in range(10):
        model.add(context(), "K", "bet")
    inference = RangeInference(model, "Qh")
    inference.update(context(), "bet", ["check", "bet"])
    ratio = inference.weights["Kh"] / inference.weights["Js"]
    inference.reveal_board("Ks")
    assert all(card != "Ks" for card in inference.weights)
    assert math.isclose(inference.weights["Kh"] / inference.weights["Js"], ratio)
    assert math.isclose(sum(inference.range().values()), 1)


def test_observer_card_and_future_board_permissions():
    model = CountModel()
    first = RangeInference(model, "Qh").range()
    second = RangeInference(model, "Qh").range()
    assert first == second
    assert set(RangeInference(model, "Qh", "Ks").weights).isdisjoint({"Qh", "Ks"})


def test_showdown_collapses_and_full_sequence_shares_one_rank():
    model = CountModel()
    for _ in range(10):
        model.add(context(), "J", "check")
        model.add(context(), "K", "bet")
    rows = [{"context": context(), "action": "check", "legal_actions": ["check", "bet"],
             "event": {"action": "check", "pot_before": 2}},
            {"context": context("postflop"), "action": "check", "legal_actions": ["check", "bet"],
             "event": {"action": "check", "pot_before": 2}}]
    weights = hand_candidate_weights(model, "Qh", rows)
    assert weights["Js"] > weights["Ks"]
    assert public_hand_nll(model, "Qh", rows) >= 0
    inference = RangeInference(model, "Qh")
    inference.reveal_target("Kh")
    assert inference.range() == {"J": 0.0, "Q": 0.0, "K": 1.0}


def test_all_in_and_ratio_are_separate_likelihoods():
    model = CountModel()
    small = spec.size_outcome(0.18, True)
    big = spec.size_outcome(1.2, True)
    assert small != big
    model.add(context(), "J", "bet", small)
    model.add(context(), "K", "bet", big)
    assert model.size_probability("J", context(), "bet", small) > 0
    assert model.size_probability("K", context(), "bet", big) > 0


def test_pairs_transfer_across_boards_in_action_size_and_range():
    from leduc.range.actions import forecasts

    base = dict(context("postflop"), facing="yes", current_bet=4,
                min_raise_to=8, max_raise_to=93, pot=18)
    model = CountModel()
    for board in "JK":
        spot = dict(base, board_rank=board)
        model.add(spot, board, "raise", "medium|false", weight=30)
        model.add(spot, "Q", "fold", weight=30)

    spot = dict(base, board_rank="Q")
    legal = ["fold", "call", "raise"]
    inference = RangeInference(model, "Kh", "Qh")
    before = inference.range()
    guesses = forecasts(inference, spot, legal)
    assert 0 < guesses["Q"]["fold"] < 0.05
    assert guesses["Q"]["medium"] > 0.85
    assert guesses["J"]["fold"] > 0.9 and guesses["K"]["fold"] > 0.9
    after = inference.update(spot, "raise", legal, "medium|false")
    assert after["Q"] > before["Q"]
    assert after["Q"] > 0.9
    assert model.action_distribution("Q", context(), ["check", "bet"])["bet"] == 0.5


def test_all_in_uses_continuation_evidence_but_can_learn_pair_folds():
    model = CountModel()
    spot = dict(context("postflop"), board_rank="J", facing="yes")
    model.add(spot, "J", "raise", weight=40)
    facing = dict(spot, board_rank="Q", can_raise=False)
    legal = ["fold", "call"]
    prediction = model.action_distribution("Q", facing, legal)
    assert set(prediction) == set(legal)
    assert 0 < prediction["fold"] < 0.1
    model.add(facing, "Q", "fold", weight=80)
    assert model.action_distribution("Q", facing, legal)["fold"] > 0.9


def test_legacy_foundation_retains_rank_backoff():
    spot = dict(context("postflop"), board_rank="K", facing="yes")
    model = CountModel(legacy=True)
    model.add(spot, "Q", "fold", weight=40)
    same_rank = dict(spot, board_rank="Q")
    assert model.action_probability("Q", same_rank, "fold", ["fold", "call"]) > 0.9
    assert not model.rank_counts("10", "()", "weak")
