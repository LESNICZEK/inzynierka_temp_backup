import random
import statistics
from collections import defaultdict
from datetime import datetime, timezone

from .records import read_jsonl


def parse_time(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def mean_interval(values, seed=44, iterations=5000):
    if len(values) < 2:
        return [None, None]
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(values, k=len(values)))
                   for _ in range(iterations))
    return [means[round(0.025 * (len(means) - 1))],
            means[round(0.975 * (len(means) - 1))]]


def summarize_net(values):
    return {"hands": len(values), "net_chips": sum(values),
            "mean_net_chips": statistics.mean(values) if values else None,
            "median_net_chips": statistics.median(values) if values else None,
            "bootstrap_95_interval": mean_interval(values)}


def human_baseline(log_path, nickname="Dominik", before=None, after=None):
    records, issues = read_jsonl(log_path, expected_players=2)
    before = parse_time(before) if before else None
    after = parse_time(after) if after else None
    overall = []
    opponents = defaultdict(list)
    months = defaultdict(list)
    for record in records:
        finished = parse_time(record["finished_at"])
        if before and finished >= before or after and finished < after:
            continue
        players = [player for player in record["players"] if player.get("participated", True)]
        humans = [player for player in players if player.get("kind") == "human"
                  and player["name"].strip().casefold() == nickname.casefold()]
        bots = [player for player in players if player.get("bot_type") == "heuristic"]
        if len(players) != 2 or len(humans) != 1 or len(bots) != 1:
            continue
        net = humans[0]["net"]
        overall.append(net)
        opponents[bots[0]["name"]].append(net)
        months[record["finished_at"][:7]].append(net)
    return {"nickname": nickname, "before": before.isoformat() if before else None,
            "after": after.isoformat() if after else None,
            "overall": summarize_net(overall),
            "opponents": {name: summarize_net(values) for name, values in sorted(opponents.items())},
            "months": {month: summarize_net(values) for month, values in sorted(months.items())},
            "excluded_records": len(issues),
            "note": "Observed dataset results are not proof of a reliable edge."}
