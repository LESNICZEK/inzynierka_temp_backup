"""Offline Bayesian calibration against a simulated, stationary opponent."""

import random

from ..game import Game
from ..observations import observer_record
from ..players import Player, HeuristicPlayer
from ..model_spec import NON_SHOWDOWN_WEIGHT
from ..session import play_hand
from ..simulation import make_spot, stable_seed
from .adapt import responsibilities
from .model import CountModel, event_size


class Probe(Player):
    """Sample sizes independently of cards. Continue to showdown if possible."""

    def __init__(self, rng):
        super().__init__("Probe")
        self.rng = rng

    def choose_action(self, view):
        if "raise" not in view["legal_actions"] or self.rng.random() < .5:
            return {"action": "check_call"}
        pot = view["pot"]
        price = view["current_bet"]
        low, high = view["min_raise_to"], view["max_raise_to"]
        choices = [low, high, self.rng.randint(low, high)]
        for ratio in (.3, .5, .75, 1, 1.5, 2):
            choices.append(min(high, max(low, price + round(ratio * pot))))
        return {"action": "raise", "target": self.rng.choice(choices)}


def calibrate(models, policy, artifacts, hands, seed):
    if policy.startswith("tree:"):
        from ..tree_player import TreePlayer
        target = TreePlayer("Target", payload=artifacts[policy])
    prior = models["population"]
    model = CountModel(legacy=prior.legacy, v3=prior.v3)
    for index in range(hands):
        spot = make_spot(seed, index, 2)
        if policy == "heuristic":
            target = HeuristicPlayer("Target", seed=stable_seed(seed, index, 0, 0))
        probe = Probe(random.Random(stable_seed(seed, index, "probe")))
        record = play_hand(Game(**spot), [target, probe])
        observed = observer_record(record, 1)
        response, rows = responsibilities(prior, observed)
        weight = 1 if observed["target"]["revealed"] else NON_SHOWDOWN_WEIGHT
        for row in rows:
            for rank, probability in response.items():
                if probability:
                    model.add(row["context"], rank, row["action"],
                              event_size(row["event"]), weight * probability)
    return model
