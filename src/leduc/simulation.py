import hashlib
import json
import math
import random
import statistics
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from .game import DECK, Game
from .paths import simulation_runs
from .players import HeuristicPlayer
from .progress import log_progress
from .records import append_jsonl
from .session import play_hand


def stable_seed(*parts):
    text = ":".join(str(part) for part in parts).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "big")


def make_spot(seed, spot_index, player_count):
    rng = random.Random(stable_seed(seed, "spot", spot_index))
    stacks = rng.sample(range(20, 101), player_count)
    deck = list(DECK)
    rng.shuffle(deck)
    return {"stacks": stacks, "dealer": rng.randrange(player_count),
            "hole_cards": deck[:player_count], "board": deck[player_count]}


def make_players(seed, spot_index, rotation, policies, names, spot, artifacts=None):
    players = []
    count = len(policies)
    for policy_index, policy in enumerate(policies):
        seat = (policy_index + rotation) % count
        while len(players) <= seat:
            players.append(None)
        player_seed = stable_seed(seed, spot_index, rotation, policy_index)
        if policy == "heuristic":
            players[seat] = HeuristicPlayer(names[policy_index], seed=player_seed)
        elif policy.startswith("tree:"):
            from .tree_player import TreePlayer
            players[seat] = TreePlayer(names[policy_index],
                                       payload=artifacts[policy])
        else:
            raise ValueError(f"Unknown policy: {policy}")
    return players


def play_rotation(seed, spot_index, rotation, spot, policies, names, artifacts=None):
    players = make_players(seed, spot_index, rotation, policies, names, spot, artifacts)
    seat_policies = [None] * len(players)
    for policy_index, policy in enumerate(policies):
        seat_policies[(policy_index + rotation) % len(players)] = policy
    game = Game(spot["stacks"], dealer=spot["dealer"],
                hole_cards=spot["hole_cards"], board=spot["board"],
                names=[player.nickname for player in players],
                player_kinds=["bot"] * len(players),
                bot_types=["heuristic" if policy == "heuristic" else "tree"
                           for policy in seat_policies])
    game.game_id = f"sim-{seed}-{spot_index}-{rotation}"
    game.started_at = "1970-01-01T00:00:00+00:00"
    record = play_hand(game, players)
    record["finished_at"] = game.started_at
    return record


def percentile_interval(values, seed, iterations=1000):
    if not values:
        return [None, None]
    rng = random.Random(seed)
    means = []
    for _ in range(iterations):
        sample = [rng.choice(values) for _ in values]
        means.append(statistics.mean(sample))
    means.sort()
    return [means[round(0.025 * (len(means) - 1))],
            means[round(0.975 * (len(means) - 1))]]


def summarize(records, tasks, policies, seed):
    per_policy = {name: {"hands": 0, "net_chips": 0, "fold_wins": 0,
                         "showdowns": 0, "split_pots": 0, "all_ins": 0,
                         "actions": {"preflop": {}, "postflop": {}}}
                  for name in policies}
    spot_nets = {name: {} for name in policies}
    for record, task in zip(records, tasks):
        spot_index = task[0]
        for player in record["players"]:
            name = player["name"]
            stats = per_policy[name]
            stats["hands"] += 1
            stats["net_chips"] += player["net"]
            spot_nets[name].setdefault(spot_index, []).append(player["net"])
        for winner in record["result"]["winner_seats"]:
            if record["result"]["reason"] == "fold":
                per_policy[record["players"][winner]["name"]]["fold_wins"] += 1
        shown_down = record["result"]["reason"] == "showdown"
        for player in record["players"]:
            if shown_down:
                per_policy[player["name"]]["showdowns"] += 1
            if len(record["result"]["winner_seats"]) > 1:
                per_policy[player["name"]]["split_pots"] += 1
        for event in record["events"]:
            if event.get("type") != "action":
                continue
            name = event["player_name"]
            street = "preflop" if event["round"] == "Preflop" else "postflop"
            actions = per_policy[name]["actions"][street]
            actions[event["action"]] = actions.get(event["action"], 0) + 1
            if event.get("all_in"):
                per_policy[name]["all_ins"] += 1
    for name in policies:
        stats = per_policy[name]
        stats["mean_net_chips"] = stats["net_chips"] / max(1, stats["hands"])
        clustered = [sum(values) / len(values) for values in spot_nets[name].values()]
        stats["net_chips_95_ci_by_spot"] = percentile_interval(
            clustered, stable_seed(seed, "interval", name))
    paired = None
    if len(policies) == 2:
        first, second = policies
        common = sorted(set(spot_nets[first]) & set(spot_nets[second]))
        differences = [statistics.mean(spot_nets[first][spot]) -
                       statistics.mean(spot_nets[second][spot]) for spot in common]
        paired = {"policy": first, "opponent": second,
                  "mean_net_difference": statistics.mean(differences) if differences else 0,
                  "difference_95_ci_by_spot": percentile_interval(
                      differences, stable_seed(seed, "paired"))}
    return {"status": "completed", "base_spots": len(set(task[0] for task in tasks)),
            "rotations": len(policies), "completed_hands": len(records),
            "failed_hands": 0, "policies": per_policy, "paired_comparison": paired}


def run_simulation(spots, policies, names=None, seed=None, workers=10, root=None,
                   run_id=None, output_dir=None):
    if spots < 1 or len(policies) not in (2, 3) or workers < 1:
        raise ValueError("Invalid simulation configuration")
    if any(policy in ("human", "tree") for policy in policies):
        raise ValueError("Humans are not valid simulation policies")
    names = names or policies
    if len(names) != len(policies) or len(set(name.casefold() for name in names)) != len(names):
        raise ValueError("Each policy needs a unique nickname")
    if any(policy.startswith("tree:") for policy in policies) and len(policies) != 2:
        raise ValueError("Tree simulation is heads-up only")
    artifacts = {}
    model_hashes = {}
    from .paths import tree_artifact
    from .tree.artifacts import load_artifact
    for policy in set(policies):
        if policy.startswith("tree:"):
            strategy = policy.split(":", 1)[1]
            model_path = tree_artifact(strategy, root) / "model.joblib"
            artifacts[policy] = load_artifact(model_path)
            model_hashes[policy] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    seed = stable_seed(datetime.now().timestamp()) if seed is None else seed
    run_id = run_id or f"run-{seed}"
    output = Path(output_dir) if output_dir else simulation_runs(root) / run_id
    output.mkdir(parents=True, exist_ok=False)
    spot_specs = [make_spot(seed, index, len(policies)) for index in range(spots)]
    tasks = [(spot, rotation) for spot in range(spots) for rotation in range(len(policies))]
    config = {"seed": seed, "spots": spots, "rotations": len(policies),
              "policies": policies, "names": names, "workers": workers,
              "model_hashes": model_hashes, "feature_version": "tree-features/1",
              "spot_specifications": spot_specs}
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    failures = []
    records = []
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(play_rotation, seed, spot, rotation,
                                       spot_specs[spot], policies, names, artifacts)
                       for spot, rotation in tasks]
            for task, future in zip(tasks, futures):
                try:
                    records.append(future.result())
                    if len(records) % (100 * len(policies)) == 0:
                        log_progress(f"Progress: {len(records)}/{len(tasks)} hands "
                                     f"({len(records) // len(policies)}/{spots} spots)")
                except Exception as error:
                    failures.append({"spot": task[0], "rotation": task[1],
                                     "error": str(error)})
        if failures:
            raise RuntimeError(f"Simulation failed: {failures}")
        for record in records:
            append_jsonl(output / "games.jsonl", record)
        results = summarize(records, tasks, names, seed)
    except Exception as error:
        results = {"status": "failed", "completed_hands": len(records),
                   "failed_hands": len(tasks) - len(records), "failures": failures,
                   "error": str(error)}
        (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        (output / "summary.txt").write_text("FAILED\n" + str(error) + "\n", encoding="utf-8")
        raise
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lines = [f"Seed: {seed}", f"Hands: {len(records)}"]
    for name in names:
        stats = results["policies"][name]
        lines.append(f"{name}: {stats['net_chips']} chips, "
                     f"{stats['mean_net_chips']:.3f}/hand")
    (output / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"records": records, "results": results, "spots": spot_specs,
            "output_dir": output}
