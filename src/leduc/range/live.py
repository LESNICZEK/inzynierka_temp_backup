from ..game import DECK
from .model import RangeInference, normalize


def start_inference(foundations, target_data, card):
    if target_data:
        return LiveBlendedInference(foundations, target_data, card)
    return RangeInference(foundations["population"], card)


class LiveBlendedInference:
    def __init__(self, foundations, target_data, observer_card, board=None):
        self.models = {"population": foundations["population"],
                       "archetype": foundations[target_data["archetype"]],
                       "personal": target_data["model"]}
        self.mixture = target_data["weights"]
        self.expert_names = {"population": "Population",
                             "archetype": target_data["archetype"],
                             "personal": "Personal"}
        self.observer_card = observer_card
        self.board = board
        available = [card for card in DECK if card != observer_card and card != board]
        self.raw = {name: {card: 1 / len(available) for card in available}
                    for name in self.models}
        self.weights = dict(self.raw["population"])
        self.trace = []
        self.frozen = False

    def range(self):
        combined = {card: sum(self.mixture[name] * self.raw[name].get(card, 0.0)
                              for name in self.models) for card in DECK}
        self.weights = normalize(combined)
        ranks = {rank: 0.0 for rank in "JQK"}
        for card, weight in self.weights.items():
            ranks[card[0]] += weight
        return normalize(ranks)

    def update(self, context, action, legal, size=None, event=None):
        if self.frozen:
            return self.range()
        before = self.range()
        expert_before = self.expert_ranges()
        probabilities = {}
        support = {}
        for name, model in self.models.items():
            probabilities[name] = {}
            support[name] = {}
            for rank in "JQK":
                distribution, matched = model.action_distribution(rank, context, legal, trace=True)
                support[name][rank] = matched[0] if matched else {"level": 10, "support": 0}
                probabilities[name][rank] = {
                    "action": distribution.get(action, 0.0),
                    "size": model.size_probability(rank, context, action, size) if size else None,
                }
            for card in self.raw[name]:
                self.raw[name][card] *= probabilities[name][card[0]]["action"]
        after_action = self.range()
        if action in ("bet", "raise") and size:
            for name in self.models:
                for card in self.raw[name]:
                    self.raw[name][card] *= probabilities[name][card[0]]["size"]
        after = self.range()
        expert_after = self.expert_ranges()
        self.trace.append({"before": before, "after_action": after_action,
                           "after": after, "action": action, "size": size,
                           "context": dict(context), "event": event,
                           "probabilities": probabilities, "support": support,
                           "expert_ranges": {name: {"before": expert_before[name],
                                                    "after": expert_after[name]}
                                             for name in self.models}})
        if action == "fold":
            self.frozen = True
        return after

    def expert_ranges(self):
        output = {}
        for name, weights in self.raw.items():
            normalized = normalize(weights)
            ranks = {rank: 0.0 for rank in "JQK"}
            for card, weight in normalized.items():
                ranks[card[0]] += weight
            output[name] = normalize(ranks)
        return output

    def reveal_board(self, board):
        self.board = board
        for weights in self.raw.values():
            weights.pop(board, None)
        self.range()

    def reveal_target(self, card):
        for weights in self.raw.values():
            for candidate in list(weights):
                if candidate != card:
                    del weights[candidate]
        self.range()
