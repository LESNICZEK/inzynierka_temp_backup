import math

from ..model_spec import range_impact


def range_concentration(ranges):
    entropy = -sum(value * math.log(max(value, 1e-300))
                   for value in ranges.values())
    return max(0.0, 1 - entropy / math.log(3))


def impact(before, after):
    return range_impact(before, after)


def scenario(context):
    parts = [context["street"].upper(),
             "IN POSITION" if context["position"] == "last" else "OUT OF POSITION"]
    if context.get("board_rank", "none") != "none":
        parts.append(context["board_rank"] + " BOARD")
    previous = context.get("history_last_1", "none")
    if previous != "none":
        token = previous.split("|")[-1].split(":")
        if len(token) >= 3:
            actor = "YOUR" if token[1] == "observer" else "THEIR"
            parts.append(f"AFTER {actor} {token[0].upper()} {token[2].upper()}")
    if context["street"] == "postflop" and context.get("preflop_aggressor") != "none":
        actor = "YOUR" if context["preflop_aggressor"] == "observer" else "THEIR"
        parts.append(actor + " PREFLOP AGGRESSION")
    return " · ".join(parts)


def call_size(context):
    bucket = context.get("call_to_pot_bucket")
    return {"(0,.25]": "small", "(.25,.5]": "medium",
            "(.5,1]": "big", ">1": "very big"}.get(bucket, "")


def aggressive_ratio(entry):
    event = entry.get("event")
    if not event or event["action"] not in ("bet", "raise"):
        return None
    return ((event["to"] - event.get("current_bet_before", 0))
            / max(1, event["pot_before"]))


def action_description(entry):
    action = entry["action"]
    context = entry.get("context", {})
    if action in ("check", "fold"):
        return "Their " + action
    if action == "call":
        percent = 100 * context.get("to_call", 0) / max(1, context.get("pot", 1))
        size = call_size(context)
        return f"Their {size + ' ' if size else ''}call ({percent:.0f}% of the pot)"
    bucket, all_in = entry.get("size", "unknown|false").rsplit("|", 1)
    ratio = aggressive_ratio(entry)
    amount = f" ({ratio:.0%} of the pot)" if ratio is not None else ""
    all_in_text = " all-in" if all_in == "true" else ""
    return f"Their {bucket.replace('_', ' ')}{all_in_text} {action}{amount}"


def rank_changes(before, after):
    return "\n".join(f"{rank}: {before[rank]:.1%} → {after[rank]:.1%}"
                     for rank in "JQK")


def movement(before, after):
    increased = max("JQK", key=lambda rank: after[rank] - before[rank])
    decreased = min("JQK", key=lambda rank: after[rank] - before[rank])
    if impact(before, after) < 0.00005:
        return "leaves the range nearly unchanged"
    return f"favors {increased} over {decreased}:\n{rank_changes(before, after)}"


def evidence_items(trace):
    items = []
    for entry in trace:
        before = entry["before"]
        after = entry["after"]
        effect = impact(before, after)
        if effect < 0.00005:
            continue
        situation = (f"{scenario(entry.get('context', {}))} · "
                     f"{action_description(entry).removeprefix('Their ')}")
        sentence = (f"{scenario(entry.get('context', {}))}: "
                    f"{action_description(entry)} {movement(before, after)}.")
        items.append({"sentence": sentence, "impact": effect,
                      "situation": situation.upper(),
                      "what_happened": rank_changes(before, after),
                      "before": before, "after": after,
                      "action": entry["action"], "size": entry.get("size"),
                      "entry": entry})
    return sorted(items, key=lambda item: item["impact"], reverse=True)


def explain_range(inference, technical=None):
    items = evidence_items(inference.trace)
    details = {"trace": inference.trace,
               "expert_weights": getattr(inference, "mixture", {}),
               "expert_ranges": inference.expert_ranges(),
               **(technical or {})}
    return {"range": inference.range(),
            "evidence": items[:3],
            "reasons": [f"{item['sentence']} Range impact: {item['impact']:.1%}."
                        for item in items[:3]],
            "technical": details}
