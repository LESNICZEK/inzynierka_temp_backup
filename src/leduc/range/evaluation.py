import csv
import json
from collections import Counter
from pathlib import Path

from ..model_spec import range_impact
from ..observations import observer_record
from ..paths import simulation_runs, tree_artifact
from ..progress import log_progress
from ..records import append_jsonl
from ..simulation import make_spot, play_rotation
from ..tree.artifacts import load_artifact
from .contexts import observer_contexts
from .live import LiveBlendedInference
from .memory import PredictorMemory
from .model import RangeInference, event_size


def prediction_error(prediction, actual_rank):
    truth = {rank: float(rank == actual_rank) for rank in "JQK"}
    return range_impact(prediction, truth)


def start_inference(foundations, target_data, card):
    if target_data:
        return LiveBlendedInference(foundations, target_data, card)
    return RangeInference(foundations["population"], card)


def final_prediction(observed, foundations, target_data):
    card = observed["observer"]["private_card"]
    inference = start_inference(foundations, target_data, card)
    baseline_inference = RangeInference(foundations["population"], card)
    rows = {row["event"]["seq"]: row for row in observer_contexts(observed)}
    target = observed["target"]["seat"]
    for event in observed["events"]:
        if event.get("type") == "board_revealed":
            inference.reveal_board(event["cards"][0])
            baseline_inference.reveal_board(event["cards"][0])
        elif event.get("type") == "action" and event["player"] == target:
            row = rows[event["seq"]]
            inference.update(row["context"], row["action"], row["legal_actions"],
                             event_size(row["event"]), event=row["event"])
    return inference.range(), baseline_inference.range()


def cumulative(values):
    total = 0.0
    output = []
    for index, value in enumerate(values, 1):
        total += value
        output.append(total / index)
    return output


def rolling(values, width=20):
    return [sum(values[max(0, index - width + 1):index + 1]) /
            len(values[max(0, index - width + 1):index + 1])
            for index in range(len(values))]


def write_graph(path, rows):
    width, height = 900, 480
    left, right, top, bottom = 70, 30, 45, 65
    plot_width = width - left - right
    plot_height = height - top - bottom

    def points(key):
        output = []
        for index, row in enumerate(rows):
            x = left + plot_width * index / max(1, len(rows) - 1)
            y = top + plot_height * (1 - row[key])
            output.append(f"{x:.1f},{y:.1f}")
        return " ".join(output)

    lines = ["<svg xmlns='http://www.w3.org/2000/svg' width='900' height='480'>",
             "<rect width='100%' height='100%' fill='white'/>",
             "<text x='450' y='25' text-anchor='middle' font-family='sans-serif' "
             "font-size='18'>Final-range prediction error</text>"]
    for tick in [0, 0.25, 0.5, 0.75, 1]:
        y = top + plot_height * (1 - tick)
        lines.append(f"<line x1='{left}' y1='{y}' x2='{width - right}' y2='{y}' "
                     "stroke='#dddddd'/>")
        lines.append(f"<text x='{left - 10}' y='{y + 4}' text-anchor='end' "
                     f"font-family='sans-serif' font-size='12'>{tick:.2f}</text>")
    lines.append(f"<line x1='{left}' y1='{top}' x2='{left}' y2='{height - bottom}' "
                 "stroke='black'/>")
    lines.append(f"<line x1='{left}' y1='{height - bottom}' x2='{width - right}' "
                 f"y2='{height - bottom}' stroke='black'/>")
    lines.append(f"<text x='{left}' y='{height - 35}' font-family='sans-serif' "
                 "font-size='12'>Hand 1</text>")
    lines.append(f"<text x='{width - right}' y='{height - 35}' text-anchor='end' "
                 f"font-family='sans-serif' font-size='12'>Hand {len(rows)}</text>")
    for key, color, dash in [("baseline_mean", "#777777", " stroke-dasharray='6,4'"),
                             ("cumulative_error", "#1769aa", ""),
                             ("rolling_error", "#d2691e", "")]:
        lines.append(f"<polyline points='{points(key)}' fill='none' stroke='{color}' "
                     f"stroke-width='2'{dash}/>")
    labels = [("Cumulative mean", "#1769aa"), ("20-hand rolling mean", "#d2691e"),
              ("No-learning baseline", "#777777")]
    for index, (label, color) in enumerate(labels):
        y = 55 + index * 20
        lines.append(f"<line x1='610' y1='{y}' x2='640' y2='{y}' stroke='{color}' "
                     "stroke-width='2'/>")
        lines.append(f"<text x='648' y='{y + 4}' font-family='sans-serif' "
                     f"font-size='12'>{label}</text>")
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_predictions(path, rows):
    fields = ["hand", "game_id", "street", "showdown", "actual_rank",
              "predicted_J", "predicted_Q", "predicted_K", "error",
              "cumulative_error", "rolling_error", "baseline_error", "baseline_mean",
              "archetype", "population_weight", "archetype_weight", "personal_weight"]
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_predictions(hands, foundation_path, target_bot, observer_bot,
                         target_name, observer_name, seed=42, log_every=10,
                         output_dir=None, root=None, predictor=None, no_learn=False):
    if hands < 1 or log_every < 1:
        raise ValueError("Hands and log interval must be positive")
    output = Path(output_dir) if output_dir else simulation_runs(root) / f"range-eval-{seed}"
    if target_name.casefold() == observer_name.casefold():
        raise ValueError("Target and observer names must differ")
    output.mkdir(parents=True, exist_ok=False)
    artifacts = {}
    for policy in {target_bot, observer_bot}:
        if policy.startswith("tree:"):
            strategy = policy.split(":", 1)[1]
            model_path = tree_artifact(strategy, root) / "model.joblib"
            artifacts[policy] = load_artifact(model_path)
        elif policy != "heuristic":
            raise ValueError(f"Unknown policy: {policy}")
    memory_root = root if predictor else output
    memory = PredictorMemory(predictor or "evaluation", foundation_path,
                             root=memory_root, read_only=no_learn)
    planned_ids = {f"range-eval-{seed}-{index:08d}" for index in range(hands)}
    existing_records = memory.records()
    existing_ids = {record["game_id"] for record in existing_records}
    duplicates = planned_ids & existing_ids
    if duplicates:
        raise ValueError("This seed would replay hands already in predictor memory; "
                         "choose a new seed or fresh predictor")
    starting_hands = sum(record["target"]["name"] == target_name
                         for record in existing_records)
    config = {"hands": hands, "seed": seed, "target": target_name,
              "target_bot": target_bot, "observer": observer_name,
              "observer_bot": observer_bot, "predictor": predictor or "fresh evaluation",
              "starting_target_hands": starting_hands, "learning": not no_learn,
              "foundation_path": str(Path(foundation_path).resolve()),
              "error": "0.5 * sum(abs(prediction - one_hot_actual_rank))",
              "protocol": "read-only paused evaluation" if no_learn else
                          "prequential; server rank used only for offline scoring"}
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    log_progress(f"Matchup: observer={observer_name} [{observer_bot}] vs "
                 f"target={target_name} [{target_bot}]; predicting target")
    rows = []
    errors = []
    baseline_errors = []
    spot = None
    for index in range(hands):
        rotation = index % 2
        if rotation == 0:
            spot = make_spot(seed, index // 2, 2)
        target_seat = rotation
        observer_seat = 1 - rotation
        target_data = memory.targets().get(target_name)
        weights = target_data["weights"] if target_data else {
            "population": 1.0, "archetype": 0.0, "personal": 0.0}
        archetype = target_data["archetype"] if target_data else "none"
        record = play_rotation(seed, index // 2, rotation, spot,
                               [target_bot, observer_bot],
                               [target_name, observer_name], artifacts)
        record["game_id"] = f"range-eval-{seed}-{index:08d}"
        actual = record["players"][target_seat]["hole_cards"][0]
        observed = observer_record(record, observer_seat)
        prediction, baseline = final_prediction(observed, memory.foundations, target_data)
        error = prediction_error(prediction, actual)
        baseline_error = prediction_error(baseline, actual)
        errors.append(error)
        baseline_errors.append(baseline_error)
        row = {"hand": index + 1, "game_id": record["game_id"],
               "street": "postflop" if record["board"] else "preflop",
               "showdown": record["result"]["reason"] == "showdown",
               "actual_rank": actual, "error": error, "baseline_error": baseline_error,
               "archetype": archetype}
        row.update({"predicted_" + rank: prediction[rank] for rank in "JQK"})
        row = {**row, "population_weight": weights["population"],
               "archetype_weight": weights["archetype"],
               "personal_weight": weights["personal"]}
        rows.append(row)
        append_jsonl(output / "games.jsonl", record, unique=False)
        if not no_learn:
            memory.import_hand(record, observer_seat)
        if (index + 1) % log_every == 0 or index + 1 == hands:
            log_progress(f"Hand {index + 1}/{hands} | selected={archetype} | "
                         f"population={weights['population']:.1%} "
                         f"archetype_weight={weights['archetype']:.1%} "
                         f"personal={weights['personal']:.1%} | error={error:.3f} "
                         f"mean={sum(errors) / len(errors):.3f}")
    cumulative_errors = cumulative(errors)
    cumulative_baseline = cumulative(baseline_errors)
    rolling_errors = rolling(errors)
    for index, row in enumerate(rows):
        row["cumulative_error"] = cumulative_errors[index]
        row["rolling_error"] = rolling_errors[index]
        row["baseline_mean"] = cumulative_baseline[index]
    write_predictions(output / "predictions.csv", rows)
    write_graph(output / "prediction_error.svg", rows)
    final_targets = memory.targets().get(target_name, {})
    summary = {"hands": hands, "starting_target_hands": starting_hands,
               "predictor": predictor or "fresh evaluation",
               "mean_error": sum(errors) / hands,
               "baseline_mean_error": sum(baseline_errors) / hands,
               "first_20_mean_error": sum(errors[:20]) / min(20, hands),
               "last_20_mean_error": sum(errors[-20:]) / min(20, hands),
               "first_20_baseline_mean_error":
                   sum(baseline_errors[:20]) / min(20, hands),
               "last_20_baseline_mean_error":
                   sum(baseline_errors[-20:]) / min(20, hands),
               "first_20_mean_gain":
                   sum(baseline - error for baseline, error in
                       zip(baseline_errors[:20], errors[:20])) / min(20, hands),
               "last_20_mean_gain":
                   sum(baseline - error for baseline, error in
                       zip(baseline_errors[-20:], errors[-20:])) / min(20, hands),
               "showdown_hands": sum(row["showdown"] for row in rows),
               "postflop_hands": sum(row["street"] == "postflop" for row in rows),
               "archetype_counts": dict(Counter(row["archetype"] for row in rows)),
               "next_target_hands": starting_hands + (0 if no_learn else hands),
               "next_hand_archetype": final_targets.get("archetype"),
               "next_hand_weights": final_targets.get("weights"),
               "metric": "0 = exact rank; 1 = no probability assigned to actual rank"}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"output_dir": output, "rows": rows, "summary": summary}
