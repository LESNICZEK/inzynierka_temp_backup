import math
from collections import defaultdict

from ..model_spec import hand_strength
from ..observations import observer_record
from ..paths import tree_artifact
from ..simulation import make_spot, play_rotation
from ..tree.artifacts import load_artifact
from .actions import forecasts
from .adapt import learn_hand
from .contexts import observer_contexts
from .live import start_inference
from .foundation import load_foundation
from .model import event_size


def score_hand(observed, actual_rank, foundations, target_data, groups=None):
    card = observed["observer"]["private_card"]
    inference = start_inference(foundations, target_data, card)
    for row in observer_contexts(observed):
        context = row["context"]
        if context["street"] == "postflop" and not inference.board:
            inference.reveal_board(observed["board"])
        legal = row["legal_actions"]
        predictions = forecasts(inference, context, legal)
        size = event_size(row["event"])
        outcome = size.split("|")[0] if size else row["action"]
        exact = predictions[actual_rank]
        if groups is not None:
            strength = hand_strength(actual_rank, context["board_rank"])
            groups[strength].append((outcome, exact))
            if "fold" in legal and not context["observer_stack"]:
                groups["facing_all_in"].append((outcome, exact))
        yield outcome, exact, predictions["Range"]
        inference.update(context, row["action"], legal, size)
    if groups is not None:
        if observed["board"] and not inference.board:
            inference.reveal_board(observed["board"])
        groups["final_rank"].append((actual_rank, inference.range()))


def metrics(samples):
    count = len(samples)
    if not count:
        raise ValueError("No target decisions to score")
    hits = 0
    probabilities = []
    for outcome, prediction in samples:
        hits += max(prediction, key=prediction.get) == outcome
        probabilities.append(prediction[outcome])
    return {"accuracy": hits / count,
            "log_loss": -sum(math.log(p) for p in probabilities) / count,
            "mean_true_probability": sum(probabilities) / count}


def group_metrics(groups):
    results = {}
    for name, samples in groups.items():
        result = metrics(samples)
        result["count"] = len(samples)
        facing = [(action, p["fold"]) for action, p in samples if "fold" in p]
        if facing:
            result["facing"] = len(facing)
            result["fold_probability"] = sum(p for _, p in facing) / len(facing)
            result["folds"] = sum(action == "fold" for action, _ in facing)
        results[name] = result
    return results


def blind_metrics(samples):
    # Expected accuracy of uniform guessing, without extra sampling noise.
    counts = [len(prediction) for _, prediction in samples]
    chance = sum(1 / n for n in counts) / len(counts)
    return {"accuracy": chance,
            "log_loss": sum(math.log(n) for n in counts) / len(counts),
            "mean_true_probability": chance}


def matches(seed, count, policies, names, artifacts, seat_index):
    for index in range(count):
        spot_index, rotation = divmod(index, 2)
        spot = make_spot(seed, spot_index, 2)
        record = play_rotation(seed, spot_index, rotation, spot, policies, names, artifacts)
        seat = (seat_index + rotation) % 2
        yield record, seat


def training_data(foundations, matchup, train_hands, seed):
    data = {}
    for record, seat in matches(seed + 1, train_hands, *matchup):
        learn_hand(data, foundations, observer_record(record, 1 - seat))

    return data


def evaluate_actions(foundation, target, train_hands, hands=500, seed=42,
                     tree="DominikOctober", root=None):
    if hands < 1 or train_hands < 0:
        raise ValueError("Use positive test hands and nonnegative training hands")
    foundations = load_foundation(foundation)
    tree_bot = "tree:" + tree
    artifacts = {tree_bot: load_artifact(tree_artifact(tree, root) / "model.joblib")}
    policies = [tree_bot, "heuristic"]
    names = ["DominikTree", "HeuristicBot"]
    matchup = policies, names, artifacts, names.index(target)
    data = training_data(foundations, matchup, train_hands, seed)
    groups = defaultdict(list)
    known = []
    estimated = []
    for record, seat in matches(seed, hands, *matchup):
        observed = observer_record(record, 1 - seat)
        rank = record["players"][seat]["hole_cards"][0]
        for outcome, exact, blended in score_hand(observed, rank, foundations, data, groups):
            known.append((outcome, exact))
            estimated.append((outcome, blended))
    passive_hits = sum(action in ("check", "call") for action, _ in estimated)
    return {"target": target, "tree": tree, "seed": seed,
            "training_hands": data.get("hand_count", 0), "test_hands": hands,
            "decisions": len(known), "known_rank": metrics(known),
            "estimated_range": metrics(estimated), "groups": group_metrics(groups),
            "uniform_legal": blind_metrics(estimated),
            "check_call_accuracy": passive_hits / len(estimated)}


def print_summary(result):
    print(f'Target: {result["target"]} | Tree: {result["tree"]} | Seed: {result["seed"]}')
    print(f'Training: {result["training_hands"]} hands | Frozen test: '
          f'{result["test_hands"]} hands, {result["decisions"]} decisions')
    print("Action including size     Accuracy   Log loss   Mean true probability")
    for key, label in [("known_rank", "Actual rank (offline)"),
                       ("estimated_range", "Estimated range"),
                       ("uniform_legal", "Uniform legal guess")]:
        values = result[key]
        print(f'{label:24} {values["accuracy"]:9.2%} {values["log_loss"]:10.4f}'
              f' {values["mean_true_probability"]:23.2%}')
    print(f'Always check/call        {result["check_call_accuracy"]:9.2%}')
    print("Lower log loss is better. Higher percentages are better.")

    rank = result["groups"]["final_rank"]
    print(f'Final range | top rank {rank["accuracy"]:.2%} | loss {rank["log_loss"]:.4f}'
          f' | mean error {1 - rank["mean_true_probability"]:.4f}')
    print("Actual rank breakdown (all-in overlaps other groups)")
    for name in ["preflop", "nuts", "strong", "weak", "facing_all_in"]:
        group = result["groups"].get(name)
        if not group:
            continue
        line = (f'{name:14} n={group["count"]:4} | accuracy {group["accuracy"]:7.2%}'
                f' | loss {group["log_loss"]:.4f}')
        if "facing" in group:
            line += (f' | predicted fold {group["fold_probability"]:.2%}'
                     f' | actual folds {group["folds"]}/{group["facing"]}')
        print(line)
