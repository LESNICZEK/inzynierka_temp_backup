import math

from leduc.game import Game
from leduc.observations import observer_record
from leduc.range.adapt import blended_candidate_weights
from leduc.range.live import LiveBlendedInference
from leduc.range.model import CountModel, event_size, normalize
from leduc.range.contexts import observer_contexts


def context():
    return {"street": "preflop", "board_rank": "none", "position": "last",
            "facing": "no", "call_to_pot_bucket": "zero", "spr_bucket": "8+",
            "raise_count": "0", "last_aggressor": "none", "preflop_aggressor": "none",
            "preflop_closer": "none", "can_raise": True, "history_full": "none",
            "history_last_3": "none", "history_last_2": "none", "history_last_1": "none"}


def test_live_mixture_combines_unnormalized_expert_weights():
    foundations = {name: CountModel() for name in ["population", "Dominik", "heuristic"]}
    for _ in range(10):
        foundations["population"].add(context(), "J", "check")
        foundations["heuristic"].add(context(), "K", "check")
    personal = CountModel()
    target_data = {"archetype": "heuristic", "model": personal,
                   "weights": {"population": 0.5, "archetype": 0.3, "personal": 0.2}}
    game = Game([20, 20], dealer=0, hole_cards=["Qh", "Js"], board="Kh",
                names=["Observer", "Target"])
    game.apply({"action": "check_call"})
    game.apply({"action": "raise", "target": 2})
    game.apply({"action": "fold"})
    record = observer_record(game.server_record(), 0)
    rows = observer_contexts(record)
    inference = LiveBlendedInference(foundations, target_data, "Qh")
    for row in rows:
        inference.update(row["context"], row["action"], row["legal_actions"],
                         event_size(row["event"]))
    expected_cards = blended_candidate_weights(target_data, foundations, record)
    expected = normalize({rank: sum(weight for card, weight in expected_cards.items()
                                    if card[0] == rank) for rank in "JQK"})
    actual = inference.range()
    assert all(math.isclose(actual[rank], expected[rank]) for rank in "JQK")
    assert math.isclose(sum(actual.values()), 1)
