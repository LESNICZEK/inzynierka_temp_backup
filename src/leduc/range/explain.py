def evidence_items(trace):
    items = []
    for entry in trace:
        before = entry["before"]
        after = entry["after"]
        impacts = {rank: after[rank] - before[rank] for rank in "JQK"}
        impact = sum(abs(value) for value in impacts.values())
        rank = max("JQK", key=lambda value: impacts[value])
        if impact == 0:
            continue
        action = entry["action"]
        size = entry.get("size")
        sentence = f"{rank} looks more likely after the {action}."
        if size:
            bucket, all_in = size.rsplit("|", 1)
            sentence = (f"{rank} looks more likely after the {bucket.replace('_', ' ')} "
                        f"{'all-in ' if all_in == 'true' else ''}{action}.")
        items.append({"sentence": sentence, "impact": impact,
                      "before": before, "after": after,
                      "action": action, "size": size})
    return sorted(items, key=lambda item: item["impact"], reverse=True)


def explain_range(inference, technical=None):
    items = evidence_items(inference.trace)
    return {"range": inference.range(),
            "reasons": [item["sentence"] for item in items[:3]],
            "more_evidence": items[3:8],
            "technical": {"trace": inference.trace, **(technical or {})}}
