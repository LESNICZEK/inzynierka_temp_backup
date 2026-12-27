import math
from functools import lru_cache

from .. import model_spec as spec
from ..game import DECK
from .contexts import calibration_key, context_keys, count_label, legal_sizes

SIZE_OUTCOMES = [spec.range_size(ratio, all_in)
                 for ratio in [0.1, *spec.RANGE_SIZE_EDGES] for all_in in [False, True]]


def normalize(weights, allowed=None):
    allowed = set(allowed or weights)
    result = {key: max(0.0, value) for key, value in weights.items() if key in allowed}
    total = sum(result.values())
    if not result or total <= 0:
        if not allowed:
            raise ValueError("No legal outcomes")
        return {key: 1 / len(allowed) for key in allowed}
    return {key: value / total for key, value in result.items()}


@lru_cache(maxsize=16384)
def serialized_key(key):
    # Reuse the same immutable backoff key across ranks and experts.
    return repr(key)


def open_price_adjustment(result, context, trace, rank, calibration):
    # Keep the relative call/raise split. A weak hand may fold even at
    # a low price, so use price and strength specific play where available.
    support = next((row["support"] for row in reversed(trace) if row["level"] <= 7), 0)
    prior = spec.RANGE_ALPHA / (spec.RANGE_ALPHA + support)
    fold = result["fold"]
    # A pot-sized bet needs 1/3 equity. Discount unsupported postflop
    # folds below that price, leaving supported reads free to override.
    target = fold
    if context["street"] == "postflop":
        target *= min(1.0, 3 * context["call_price"])
    if calibration:
        hits, n = calibration.get(calibration_key(context, rank, False), (0, 0))
        target += (hits - n * target) / (n + 2 * spec.RANGE_ALPHA)
    adjusted = fold + prior * (target - fold)
    if fold < 1:
        for action in ("call", "raise"):
            if action in result:
                result[action] *= (1 - adjusted) / (1 - fold)
        result["fold"] = adjusted


def adjust_sparse_predictions(result, context, trace, aggressive, rank, calibration, v3):
    if not aggressive and context["can_raise"]:
        if v3 or "fold" not in result or "pot_odds" not in context:
            return
        open_price_adjustment(result, context, trace, rank, calibration)
        return
    factor = context.get("shove_factor", 0) if aggressive else 1 - context.get("price_factor", 1)
    if not factor:
        return
    # Use one price-specific level, never count the same hands at every level.
    last = 5 if v3 and context["street"] == "preflop" else 7
    support = next((row["support"] for row in reversed(trace)
                    if row["level"] <= last), 0)
    weight = factor * spec.RANGE_ALPHA / (spec.RANGE_ALPHA + support)
    # Simulated play can contribute at most half of the fallback, never
    # personal observations. Shrink small samples towards the default.
    default = .5 if aggressive else 0
    if calibration:
        key = calibration_key(context, rank, aggressive)
        hits, n = calibration.get(key, (0, 0))
        default += .5 * (hits - n * default) / (n + spec.RANGE_ALPHA)
    if aggressive:
        for label in result:
            ordinary = label.replace("|true", "|false")
            if ordinary != label and ordinary in result:
                shift = weight * (default * (result[ordinary] + result[label]) - result[label])
                result[ordinary] -= shift
                result[label] += shift
    elif "fold" in result and "call" in result:
        # Fade unsupported fold estimates towards zero at a free showdown.
        shift = (result["fold"] - default * context["price_factor"]) * weight
        result["fold"] -= shift
        result["call"] += shift


class CountModel:
    def __init__(self, data=None, legacy=False, calibration=None, v3=False):
        self.v3 = v3
        self.calibration = calibration
        self.legacy = legacy
        self.counts = data or {}

    def add(self, context, rank, action, size=None, weight=1.0):
        for level, key in enumerate(context_keys(context, self.legacy, self.v3)):
            label = count_label(context, level, rank, self.legacy)
            self._add(self.counts, level, key, label, action, weight)
            if action in ("bet", "raise") and size:
                self._add(self.counts, level, key, label, action + "|" + size, weight)

    def _add(self, counts, level, key, rank, outcome, weight):
        level_counts = counts.setdefault(str(level), {})
        key_counts = level_counts.setdefault(repr(key), {})
        rank_counts = key_counts.setdefault(rank, {})
        rank_counts[outcome] = rank_counts.get(outcome, 0.0) + weight

    def rank_counts(self, level, key, rank):
        return self.counts.get(level, {}).get(key, {}).get(rank, {})

    def _prior(self, outcomes):
        return {outcome: 1 / len(outcomes) for outcome in outcomes}

    def _distribution(self, context, rank, outcomes, legal=None, aggressive=None):
        keys = context_keys(context, self.legacy, self.v3)
        probabilities = self._prior(outcomes)
        trace = []
        for level in reversed(range(len(keys))):
            prefix = aggressive + "|" if aggressive else ""
            label = count_label(context, level, rank, self.legacy)
            counts = self.rank_counts(str(level), serialized_key(keys[level]), label)
            if not counts:
                continue
            matching = {outcome[len(prefix):]: count for outcome, count in counts.items()
                        if outcome.startswith(prefix) and outcome[len(prefix):] in outcomes}
            # A raise is evidence of continuing when only call or fold is legal.
            if (not self.legacy and context["street"] == "postflop"
                    and "call" in legal and "raise" not in legal and "raise" in matching):
                matching["call"] = matching.get("call", 0) + matching.pop("raise")
            total = sum(matching.values())
            probabilities = {outcome: (matching.get(outcome, 0.0) + spec.RANGE_ALPHA *
                                       probabilities[outcome]) / (total + spec.RANGE_ALPHA)
                             for outcome in outcomes}
            if total:
                trace.append({"level": level, "support": total})
        result = normalize(probabilities, legal)
        # Repeated sparse contexts can otherwise drive unseen replies near zero.
        if not self.legacy and context["street"] == "postflop":
            weight = spec.POSTFLOP_UNIFORM_WEIGHT
            result = {k: (1 - weight) * p + weight / len(result) for k, p in result.items()}
        if not self.legacy:
            adjust_sparse_predictions(result, context, trace, aggressive, rank, self.calibration, self.v3)
        return (result, trace) if legal is not None else result

    def action_distribution(self, rank, context, legal=None, trace=False):
        legal = legal or spec.RANGE_ACTIONS
        result = self._distribution(context, rank, spec.RANGE_ACTIONS, legal)
        return result if trace else result[0]

    def size_distribution(self, rank, context, action, legal=None, trace=False):
        result = self._distribution(context, rank, SIZE_OUTCOMES,
                                    legal or SIZE_OUTCOMES, aggressive=action)
        return result if trace else result[0]

    def action_probability(self, rank, context, action, legal):
        return self.action_distribution(rank, context, legal).get(action, 0.0)

    def size_probability(self, rank, context, action, size):
        sizes = legal_sizes(context) if context.get("min_raise_to") else None
        return self.size_distribution(rank, context, action, sizes).get(size, 0.0)


def event_size(event):
    if event["action"] not in ("bet", "raise"):
        return None
    ratio = ((event["to"] - event.get("current_bet_before", 0))
             / max(1, event["pot_before"]))
    return spec.range_size(ratio, event.get("all_in", False))


class RangeInference:
    def __init__(self, model, observer_card, board=None):
        self.model = model
        self.observer_card = observer_card
        self.board = board
        self.weights = self._blockers(DECK, board)
        self.frozen = False
        self.trace = []
        self.models = {"population": model}
        self.mixture = {"population": 1.0}

    def _blockers(self, cards, board):
        blocked = {self.observer_card}
        if board:
            blocked.add(board)
        return normalize({card: 1.0 for card in cards if card not in blocked})

    def reveal_board(self, board):
        self.board = board
        self.weights = normalize({card: weight for card, weight in self.weights.items()
                                  if card != board})

    def update(self, context, action, legal, size=None, event=None):
        if self.frozen:
            return self.range()
        before = self.range()
        probabilities = {"population": {}}
        support = {"population": {}}
        for rank in "JQK":
            distribution, matched = self.model.action_distribution(rank, context, legal, trace=True)
            support["population"][rank] = matched[0] if matched else {"level": 10, "support": 0}
            probabilities["population"][rank] = {
                "action": distribution.get(action, 0.0),
                "size": self.model.size_probability(rank, context, action, size)
                if size else None,
            }
        for card in list(self.weights):
            self.weights[card] *= probabilities["population"][card[0]]["action"]
        self.weights = normalize(self.weights)
        after_action = self.range()
        if action in ("bet", "raise") and size:
            for card in list(self.weights):
                self.weights[card] *= probabilities["population"][card[0]]["size"]
            self.weights = normalize(self.weights)
        after = self.range()
        self.trace.append({"before": before, "after_action": after_action,
                           "after": after, "action": action, "size": size,
                           "context": dict(context), "event": event,
                           "probabilities": probabilities, "support": support,
                           "expert_ranges": {"population": {"before": before, "after": after}}})
        if action == "fold":
            self.frozen = True
        return after

    def expert_ranges(self):
        return {"population": self.range()}

    def reveal_target(self, card):
        self.weights = normalize({candidate: weight for candidate, weight in self.weights.items()
                                  if candidate == card})

    def range(self):
        ranks = {rank: 0.0 for rank in "JQK"}
        for card, weight in self.weights.items():
            ranks[card[0]] += weight
        return normalize(ranks)

    def likelihood(self):
        return sum(self.weights.values())


def hand_candidate_weights(model, observer_card, rows, board=None, shown_card=None):
    available = [card for card in DECK if card != observer_card and card != board]
    weights = {card[0]: 1 / len(available) for card in available}
    for row in rows:
        size = event_size(row["event"])
        context = row["context"]
        action = row["action"]
        for rank in weights:
            factor = model.action_probability(rank, context, action, row["legal_actions"])
            if size:
                factor *= model.size_probability(rank, context, action, size)
            weights[rank] *= factor
    return {card: weights[card[0]] for card in available
            if not shown_card or card == shown_card}


def public_hand_nll(model, observer_card, rows, board=None, shown_card=None):
    likelihood = sum(hand_candidate_weights(model, observer_card, rows, board, shown_card).values())
    return -math.log(max(likelihood, 1e-300))
