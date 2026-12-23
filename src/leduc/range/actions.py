from copy import deepcopy

from .. import model_spec as spec
from ..observations import decision_view
from .contexts import build_context, legal_range_actions, public_game, replay_action
from .model import normalize


def legal_sizes(context):
    current = context["current_bet"]
    maximum = context["max_raise_to"]
    pot = context["pot"]
    minimum = context["min_raise_to"]
    # Only the endpoints and integer steps across bucket edges can add outcomes.
    targets = {minimum, maximum}
    for edge in spec.SIZE_EDGES:
        boundary = current + int(edge * pot)
        targets.update([boundary, boundary + 1])
    return {spec.size_outcome((target - current) / pot, target == maximum)
            for target in targets if minimum <= target <= maximum}


def expert_actions(model, rank, context, legal, sizes):
    probabilities = model.action_distribution(rank, context, legal)
    if sizes:
        action = "raise" if context["current_bet"] else "bet"
        aggressive = probabilities.pop(action)
        distribution = model.size_distribution(rank, context, action, sizes)
        for size, chance in distribution.items():
            bucket = size.split("|")[0]
            probabilities[bucket] = probabilities.get(bucket, 0) + aggressive * chance
    return probabilities


def forecasts(inference, context, legal):
    sizes = legal_sizes(context) if context["can_raise"] else None
    # Keep the same expert and card throughout the observed action sequence.
    raw = getattr(inference, "raw", {"population": inference.weights})
    results = {}
    total = {}
    for rank in "JQK":
        joint = {}
        for name, model in inference.models.items():
            mass = sum(p for card, p in raw[name].items() if card[0] == rank)
            weight = inference.mixture[name] * mass
            if not weight:
                continue
            actions = expert_actions(model, rank, context, legal, sizes)
            for action, probability in actions.items():
                joint[action] = joint.get(action, 0) + weight * probability
        if joint:
            results[rank] = normalize(joint)
            for action, value in joint.items():
                total[action] = total.get(action, 0) + value
    results["Range"] = normalize(total)
    return results


def preview_actions(view, selected=None):
    if not view["to_call"] and view["seat"] == view["order"][0]:
        yield {"action": "check_call"}
    if "raise" not in view["legal_actions"]:
        return
    limit = view["current_bet"] + int(view["pot"] * spec.PREVIEW_RATIOS[-1])
    maximum = min(view["max_raise_to"], limit)
    minimum = view["min_raise_to"]
    targets = {minimum, maximum}
    if selected is not None and minimum <= selected <= maximum:
        targets.add(selected)
    for ratio in spec.PREVIEW_RATIOS:
        target = view["current_bet"] + round(view["pot"] * ratio)
        if minimum <= target <= maximum:
            targets.add(target)
    for target in sorted(targets):
        yield {"action": "raise", "target": target}


def preview_rows(view, inference, selected=None):
    stacks = [a + b for a, b in zip(view["stacks"], view["contributions"])]
    game = public_game(stacks, view["dealer"], view["board"])
    for event in view["events"]:
        if event["type"] == "action":
            replay_action(game, event)
    rows = []
    for action in preview_actions(view, selected):
        branch = deepcopy(game)
        branch.apply(action)
        if branch.complete or branch.street != view["street"]:
            continue
        reply = decision_view(branch)
        context = build_context(reply, branch.actor, view["seat"])
        predictions = forecasts(inference, context, legal_range_actions(reply))
        rows.append((branch.events[-1], predictions))
    return rows
