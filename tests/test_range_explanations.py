from leduc.range.explain import evidence_items, explain_range
from leduc.range.model import CountModel, RangeInference
from leduc import model_spec as spec


def context():
    return {"street": "preflop", "board_rank": "none", "position": "first",
            "facing": "no", "call_to_pot_bucket": "zero", "spr_bucket": "8+",
            "raise_count": "0", "last_aggressor": "none", "preflop_aggressor": "none",
            "preflop_closer": "none", "can_raise": True, "history_full": "none",
            "history_last_3": "none", "history_last_2": "none", "history_last_1": "none"}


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
