import math

from .. import model_spec as spec
from .contexts import context_keys, count_label, observer_contexts
from .model import CountModel, event_size, hand_candidate_weights, normalize, public_hand_nll


class PersonalModel(CountModel):
    """Only store personal evidence. The archetype stays immutable."""

    def __init__(self, reference, hand_count=0):
        super().__init__(legacy=reference.legacy, v3=reference.v3)
        self.reference = reference
        self.hand_count = hand_count

    def rank_counts(self, level, key, rank):
        base = self.reference.rank_counts(level, key, rank)
        cell = self.counts.get((level, key))
        if not cell:
            return base
        updated, counts = cell
        decay = spec.recency_weight(self.hand_count - updated)
        result = base.copy()
        for outcome, value in counts.get(rank, {}).items():
            result[outcome] = result.get(outcome, 0) + value * decay
        return result

    def learn(self, rows, response, weight):
        self.hand_count += 1
        changed = set()
        for row in rows:
            action = row["action"]
            size = event_size(row["event"])
            outcomes = [action]
            if size:
                outcomes.append(action + "|" + size)
            context = row["context"]
            for level, key in enumerate(context_keys(context, self.legacy, self.v3)):
                labels = {count_label(context, level, rank, self.legacy): probability
                          for rank, probability in response.items()}
                address = str(level), repr(key)
                self._add_evidence(address, outcomes, labels, weight)
                changed.add(address)
        return changed

    def _add_evidence(self, address, outcomes, response, weight):
        updated, old = self.counts.get(address, (self.hand_count, {}))
        decay = spec.recency_weight(self.hand_count - updated)
        counts = {label: {k: v * decay for k, v in values.items()}
                  for label, values in old.items()}
        for rank, probability in response.items():
            values = counts.setdefault(rank, {})
            for outcome in outcomes:
                values[outcome] = values.get(outcome, 0) + probability * weight
        self.counts[address] = self.hand_count, counts


def responsibilities(model, record, rows=None):
    if rows is None:
        rows = observer_contexts(record)
    target = record["target"]
    if target["revealed"]:
        shown = target["private_card"][0]
        return {rank: float(rank == shown) for rank in "JQK"}, rows
    weights = hand_candidate_weights(model, record["observer"]["private_card"],
                                     rows, record.get("board"))
    ranks = {rank: sum(w for card, w in weights.items() if card[0] == rank)
             for rank in "JQK"}
    return normalize(ranks), rows


def expert_scores(data, foundations, record, rows, weight):
    previous = data.get("evidence_weight", 0) * spec.recency_weight(1)
    total = previous + weight
    scores = {}
    for name, expert in foundations.items():
        loss = public_hand_nll(expert, record["observer"]["private_card"],
                               rows, record.get("board"))
        old = data.get("expert_nll", {}).get(name, 0)
        scores[name] = (old * previous + loss * weight) / total if total else 0
    return scores, total


def learn_hand(data, foundations, record):
    rows = observer_contexts(record)
    weight = 1.0 if record["target"]["revealed"] else spec.NON_SHOWDOWN_WEIGHT
    scores, total = expert_scores(data, foundations, record, rows, weight)
    archetype = min(("Dominik", "heuristic"), key=scores.get)
    model = data.get("model")
    if model is None:
        model = PersonalModel(foundations[archetype])
    model.reference = foundations[archetype]
    response, _ = responsibilities(model, record, rows)
    changed = model.learn(rows, response, weight)
    if not record["target"]["revealed"]:
        entropy = -sum(p * math.log(p) for p in response.values() if p)
        n = data.get("unrevealed_hands", 0)
        mean = data.get("mean_unrevealed_entropy", 0)
        data["mean_unrevealed_entropy"] = (mean * n + entropy) / (n + 1)
        data["unrevealed_hands"] = n + 1
    effective = data.get("effective_hands", 0) * spec.recency_weight(1) + 1
    data.update(model=model, archetype=archetype, hand_count=model.hand_count,
                weights=spec.blend_weights(model.hand_count), expert_nll=scores,
                effective_hands=effective, evidence_weight=total)
    return changed


def blended_candidate_weights(target_data, foundations, record):
    rows = observer_contexts(record)
    population = hand_candidate_weights(foundations["population"],
                                        record["observer"]["private_card"], rows,
                                        record.get("board"))
    archetype = hand_candidate_weights(foundations[target_data["archetype"]],
                                       record["observer"]["private_card"], rows,
                                       record.get("board"))
    personal = hand_candidate_weights(target_data["model"],
                                      record["observer"]["private_card"], rows,
                                      record.get("board"))
    weights = target_data["weights"]
    return {card: (weights["population"] * population.get(card, 0.0) +
                   weights["archetype"] * archetype.get(card, 0.0) +
                   weights["personal"] * personal.get(card, 0.0))
            for card in set(population) | set(archetype) | set(personal)}
