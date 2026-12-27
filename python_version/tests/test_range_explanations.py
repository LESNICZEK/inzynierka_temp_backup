import math

from leduc.range.explain import evidence_items, explain_range, range_concentration
from leduc.range.model import CountModel, RangeInference
from leduc.range.explain import impact, rank_changes
from leduc import model_spec as spec


def context():
    return {"street": "preflop", "board_rank": "none", "position": "first",
            "facing": "no", "call_to_pot_bucket": "zero", "spr_bucket": "8+",
            "raise_count": "0", "last_aggressor": "none", "preflop_aggressor": "none",
            "preflop_closer": "none", "can_raise": True, "history_full": "none",
            "history_last_3": "none", "history_last_2": "none", "history_last_1": "none"}


def test_concentration_is_not_an_accuracy_claim():
    assert math.isclose(range_concentration({"J": 1 / 3, "Q": 1 / 3, "K": 1 / 3}),
                        0, abs_tol=1e-12)
    assert range_concentration({"J": 1, "Q": 0, "K": 0}) == 1


def test_explanations_use_actual_movement_and_all_in_size():
    model = CountModel()
    for _ in range(20):
        model.add(context(), "J", "bet", spec.size_outcome(0.18, True))
    inference = RangeInference(model, "Qh")
    inference.update(context(), "bet", ["check", "bet"], spec.size_outcome(0.18, True))
    explanation = explain_range(inference, {"support": 20})
    assert explanation["reasons"]
    assert "all-in" in explanation["reasons"][0]
    assert explanation["technical"]["support"] == 20
    assert "Bayes" not in " ".join(explanation["reasons"])
    items = evidence_items(inference.trace)
    assert items[0]["impact"] > 0
    assert items[0]["before"] != items[0]["after"]


def test_precise_preflop_call_scenario_and_impact():
    model = CountModel()
    spot = context()
    spot.update({"position": "first", "facing": "yes", "to_call": 1, "pot": 4,
                 "call_to_pot_bucket": "(0,.25]",
                 "history_last_1": "preflop:observer:bet:false:very_small"})
    for _ in range(30):
        model.add(spot, "J", "call")
        model.add(spot, "Q", "fold")
        model.add(spot, "K", "fold")
    inference = RangeInference(model, "Qh")
    inference.update(spot, "call", ["fold", "call"], event={
        "action": "call", "paid": 1, "pot_before": 4})
    explanation = explain_range(inference)
    reason = explanation["reasons"][0]
    assert "PREFLOP" in reason
    assert "OUT OF POSITION" in reason
    assert "AFTER YOUR PREFLOP BET" in reason
    assert "small call (25% of the pot)" in reason
    assert "favors J" in reason
    assert "Range impact:" in reason


def test_check_explanation_does_not_use_weakness_stereotype():
    model = CountModel()
    for _ in range(20):
        model.add(context(), "K", "check")
        model.add(context(), "J", "check")
    inference = RangeInference(model, "Qh")
    inference.update(context(), "check", ["check", "bet"])
    text = " ".join(explain_range(inference)["reasons"])
    assert "Their check" in text
    assert "weak" not in text


def test_impact_is_probability_mass_moved():
    before = {"J": 0.3, "Q": 0.3, "K": 0.4}
    after = {"J": 0.5, "Q": 0.2, "K": 0.3}
    assert math.isclose(impact(before, after), 0.2)


def test_table_movement_includes_every_rank_and_small_changes():
    before = {"J": 0.4, "Q": 0.3, "K": 0.3}
    after = {"J": 0.3, "Q": 0.31, "K": 0.39}
    assert rank_changes(before, after).splitlines() == [
        "J: 40.0% → 30.0%", "Q: 30.0% → 31.0%", "K: 30.0% → 39.0%"]


def test_structured_evidence_contains_situation_impact_and_all_ranks():
    model = CountModel()
    for _ in range(20):
        model.add(context(), "J", "check")
        model.add(context(), "Q", "bet")
        model.add(context(), "K", "bet")
    inference = RangeInference(model, "Qh")
    inference.update(context(), "check", ["check", "bet"])
    item = explain_range(inference)["evidence"][0]
    assert "PREFLOP" in item["situation"]
    assert "CHECK" in item["situation"]
    assert item["impact"] > 0
    assert item["what_happened"].count("→") == 3
    assert all(item["what_happened"].count(rank + ":") == 1 for rank in "JQK")
