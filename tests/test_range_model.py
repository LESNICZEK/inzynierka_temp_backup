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


def test_overbet_counts_learn_separately_and_only_mask_illegal_sizes():
    from leduc.range.contexts import legal_sizes
    spot = dict(context(), pot=10, current_bet=0, min_raise_to=2, max_raise_to=40)
    model = CountModel()
    model.add(spot, "Q", "bet", spec.range_size(1.9, False), weight=100)
    model.add(spot, "K", "bet", spec.range_size(2.0, False), weight=100)
    for rank, preferred in [("Q", "very_big"), ("K", "extreme")]:
        sizes = model.size_distribution(rank, spot, "bet", legal_sizes(spot))
        assert max(sizes, key=sizes.get) == preferred + "|false"
        assert math.isclose(sum(sizes.values()), 1)
    restricted = legal_sizes(dict(spot, max_raise_to=20))
    assert "extreme|true" in restricted and "extreme|false" not in restricted


def test_sparse_final_call_and_shove_smoothing_yield_to_local_evidence():
    legal = ["call", "fold"]
    spot = dict(context("postflop"), board_rank="J", facing="yes",
                can_raise=False, price_factor=.03, call_to_pot_bucket="(0,.25]")
    model = CountModel()
    assert model.action_probability("K", spot, "fold", legal) < .02
    model.add(spot, "K", "fold", weight=200)
    assert model.action_probability("K", spot, "fold", legal) > .9
    sizes = ["big|false", "big|true", "medium|false"]
    spot = dict(context(), facing="yes", shove_factor=.7)
    broader = dict(spot, raise_count="3+", position="last")
    model.add(broader, "K", "raise", "big|false", 50)
    raw = model.size_distribution("K", dict(spot, shove_factor=0), "raise", sizes)
    smoothed = model.size_distribution("K", spot, "raise", sizes)
    assert smoothed["big|true"] > raw["big|true"]
    assert smoothed["medium|false"] == raw["medium|false"]
    assert math.isclose(sum(smoothed.values()), 1)
    model.add(spot, "K", "raise", "big|false", 200)
    assert model.size_distribution("K", spot, "raise", sizes)["big|true"] < .02


def priced_context(bet, stack=100):
    from leduc.game import Game
    from leduc.observations import decision_view
    from leduc.range.contexts import build_context
    game = Game([100, stack], dealer=1, hole_cards=["Qs", "Kh"], board="Jh")
    game.apply({"action": "raise", "target": 10})
    game.apply({"action": "check_call"})
    game.apply({"action": "raise", "target": bet})
    return build_context(decision_view(game), 1, 0)


def test_pot_odds_bands_and_broader_price_backoff():
    cheap, nearby, costly = (priced_context(bet) for bet in (4, 5, 11))
    assert cheap["can_raise"]
    assert cheap["call_price"] == 4 / 30
    assert [c["pot_odds"] for c in (cheap, nearby, costly)] == [15, 20, 25]
    assert [c["price_band"] for c in (cheap, nearby, costly)] == [20, 20, 30]
    keys = context_keys(cheap)
    assert keys[7] != context_keys(nearby)[7]
    assert keys[8] == context_keys(nearby)[8]
    assert keys[9] != context_keys(costly)[9]
    assert keys[10] == context_keys(costly)[10]
    # Facing an overbet with only four chips left, the excess is refunded.
    short = priced_context(45, 15)
    assert short["call_price"] == cheap["call_price"]
    assert short["pot_odds"] == cheap["pot_odds"]
    assert not short["can_raise"]


def test_sparse_open_folds_use_price_and_learn_local_exceptions():
    legal = ["fold", "call", "raise"]
    cheap, expensive = priced_context(4), priced_context(33)
    model = CountModel()
    small = model.action_distribution("K", cheap, legal)
    big = model.action_distribution("K", expensive, legal)
    assert small["fold"] < big["fold"]
    assert math.isclose(sum(small.values()), 1)
    assert math.isclose(small["raise"], small["call"])
    model.add(cheap, "K", "fold", weight=200)
    assert model.action_probability("K", cheap, "fold", legal) > .9
    model.add(expensive, "K", "call", weight=200)
    assert model.action_probability("K", expensive, "fold", legal) < .1


def test_open_calibration_separates_price_and_raising_rights():
    from leduc.range.contexts import calibration_key
    cheap = priced_context(4)
    key = calibration_key(cheap, "K", False)
    assert key != calibration_key(priced_context(5), "K", False)
    assert key != calibration_key(priced_context(45, 15), "K", False)
    legal = ["fold", "call", "raise"]
    model = CountModel(calibration={key: [0, 100]})
    assert model.action_probability("K", cheap, "fold", legal) < .03
    assert model.action_probability("K", priced_context(5), "fold", legal) > .1
    old = CountModel(v3=True)
    assert old.action_distribution("K", cheap, legal) == old.action_distribution(
        "K", priced_context(5), legal)
