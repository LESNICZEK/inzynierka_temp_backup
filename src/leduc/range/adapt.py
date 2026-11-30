import math
from copy import deepcopy

from .. import model_spec as spec
from .contexts import observer_contexts
from .model import CountModel, hand_candidate_weights, normalize, public_hand_nll


def responsibilities(model, record, recency=1.0):
    rows = observer_contexts(record)
    shown = record["target"]["private_card"] if record["target"]["revealed"] else None
    weights = hand_candidate_weights(model, record["observer"]["private_card"], rows,
                                     record.get("board"), shown)
    ranks = {rank: sum(weight for card, weight in weights.items() if card[0] == rank)
             for rank in "JQK"}
    return normalize(ranks), rows


def fit_personal(records, reference, max_iterations=None, tolerance=None):
    records = sorted(records, key=lambda record: (record["finished_at"], record["game_id"]))
    max_iterations = max_iterations or spec.EM_MAX_ITERATIONS
    tolerance = tolerance or spec.EM_TOLERANCE
    model = CountModel(deepcopy(reference.counts))
    history = []
    diagnostics = []
    for iteration in range(max_iterations):
        updated = CountModel(deepcopy(reference.counts))
        weighted_likelihood = 0.0
        diagnostics = []
        for index, record in enumerate(records):
            weight = spec.recency_weight(len(records) - 1 - index)
            response, rows = responsibilities(model, record)
            weighted_likelihood -= weight * public_hand_nll(
                model, record["observer"]["private_card"], rows, record.get("board"),
                record["target"]["private_card"] if record["target"]["revealed"] else None)
            diagnostics.append({"game_id": record["game_id"], "responsibilities": response,
                                "recency_weight": weight, "shown": record["target"]["revealed"]})
            for row in rows:
                size = None
                event = row["event"]
                if event["action"] in ("bet", "raise"):
                    from .model import event_size
                    size = event_size(event)
                for rank, responsibility in response.items():
                    updated.add(row["context"], rank, row["action"], size,
                                weight * responsibility)
        if len(history) > 1 and weighted_likelihood < history[-1] - tolerance:
            break
        history.append(weighted_likelihood)
        model = updated
        if len(history) > 1 and abs(history[-1] - history[-2]) < tolerance:
            break
    return model, {"iterations": len(history), "weighted_log_likelihood": history[-1],
                   "likelihood_trace": history,
                   "improvement": history[-1] - history[0] if len(history) > 1 else 0.0,
                   "tolerance": tolerance, "hands": diagnostics}


def expert_nll(models, records):
    output = {}
    ordered = sorted(records, key=lambda record: (record["finished_at"], record["game_id"]))
    for name, model in models.items():
        total = 0.0
        weight_sum = 0.0
        for index, record in enumerate(ordered):
            weight = spec.recency_weight(len(ordered) - 1 - index)
            rows = observer_contexts(record)
            total += weight * public_hand_nll(model, record["observer"]["private_card"],
                                              rows, record.get("board"))
            weight_sum += weight
        output[name] = total / max(weight_sum, 1e-300)
    return output


def fit_targets(records, foundations):
    targets = {}
    grouped = {}
    for record in records:
        grouped.setdefault(record["target"]["name"], []).append(record)
    for target, hands in sorted(grouped.items()):
        hands = sorted(hands, key=lambda record: (record["finished_at"], record["game_id"]))
        nll = expert_nll(foundations, hands)
        archetype = min(["Dominik", "heuristic"], key=lambda name: nll[name])
        personal, em = fit_personal(hands, foundations[archetype])
        recency = [spec.recency_weight(len(hands) - 1 - index) for index in range(len(hands))]
        entropy = []
        for diagnostic in em["hands"]:
            if not diagnostic["shown"]:
                probabilities = diagnostic["responsibilities"].values()
                entropy.append(-sum(value * math.log(max(value, 1e-300))
                                    for value in probabilities))
        targets[target] = {"model": personal, "archetype": archetype,
                           "hand_count": len(hands), "effective_hands": sum(recency),
                           "weights": spec.blend_weights(len(hands)),
                           "expert_nll": nll, "em": em,
                           "mean_unrevealed_entropy": sum(entropy) / max(1, len(entropy))}
    return targets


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


def serialized_targets(targets):
    output = {}
    for name, data in targets.items():
        output[name] = {key: value for key, value in data.items() if key != "model"}
        output[name]["model_counts"] = data["model"].counts
    return output


def restore_targets(payload, foundations):
    targets = {}
    for name, data in payload.items():
        target = {key: value for key, value in data.items() if key != "model_counts"}
        target["model"] = CountModel(data["model_counts"])
        targets[name] = target
    return targets
