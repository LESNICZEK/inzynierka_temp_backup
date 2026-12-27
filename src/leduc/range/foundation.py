import gzip
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .. import model_spec as spec
from ..paths import foundations
from ..records import read_jsonl
from .contexts import extract_server_contexts, observer_contexts
from .model import CountModel, event_size, public_hand_nll


def atomic_gzip_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as output:
        json.dump(payload, output, separators=(",", ":"))
    os.replace(temporary, path)


def load_gzip_json(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        return json.load(source)


def train_foundation(log_path, root=None, output=None, version=None, month=None,
                     calibration_logs=None):
    records, issues = read_jsonl(log_path, require_cards=True, expected_players=2)
    models = {name: CountModel() for name in ["population", "Dominik", "heuristic"]}
    calibration = None
    if calibration_logs:
        from .calibration import build_calibration
        calibration = build_calibration(calibration_logs)
        models["population"].calibration = calibration["counts"]
    counts = Counter()
    eligible_games = set()
    public_rows = {name: [] for name in models}
    if month:
        month = datetime.strptime(month, "%Y-%m").strftime("%Y-%m")
    for record in records:
        if month:
            finished = datetime.fromisoformat(record["finished_at"])
            if not finished.tzinfo:
                finished = finished.replace(tzinfo=timezone.utc)
            if finished.astimezone(timezone.utc).strftime("%Y-%m") != month:
                counts["outside_month"] += 1
                continue
        participants = [player for player in record["players"] if player.get("participated", True)]
        for target in participants:
            if target.get("bot_type") in ("tree", "almm"):
                counts[f"excluded_{target['bot_type']}_decisions"] += 1
                continue
            observer = next(player for player in participants if player["seat"] != target["seat"])
            try:
                rows = extract_server_contexts(record, target["seat"], observer["seat"])
            except (ValueError, KeyError, IndexError):
                counts["invalid_replay"] += 1
                continue
            eligible_games.add(record["game_id"])
            selected = ["population"]
            if target.get("kind") == "human" and target["name"].strip().casefold() == "dominik":
                selected.append("Dominik")
            if target.get("bot_type") == "heuristic":
                selected.append("heuristic")
            for name in selected:
                counts[name + "_decisions"] += len(rows)
                public_rows[name].append((record, target, rows))
                for row in rows:
                    models[name].add(row["context"], row["rank"], row["action"],
                                     event_size(row["event"]))
    if not eligible_games:
        raise ValueError("No eligible heads-up foundation hands")
    source_hash = hashlib.sha256(Path(log_path).read_bytes()).hexdigest()
    prefix = f"foundation-v4-{month}-" if month else "foundation-v4-"
    if calibration:
        digest = hashlib.sha256(json.dumps(calibration, sort_keys=True).encode()).hexdigest()
        prefix += digest[:12] + "-"
    version = version or prefix + source_hash[:12]
    destination = Path(output) if output else foundations(root) / version
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "model.json.gz").exists():
        raise FileExistsError("Foundation versions are immutable")
    payload = {"format": spec.RANGE_MODEL_VERSION, "version": version,
               "models": {name: model.counts for name, model in models.items()}}
    if calibration:
        (destination / "calibration.json").write_text(json.dumps(calibration, indent=2))
    atomic_gzip_json(destination / "model.json.gz", payload)
    metrics = {"decisions": dict(counts), "eligible_hands": len(eligible_games),
               "excluded_records": len(issues), "issues": issues,
               "normalization_checked": True, "public_evaluation": {}}
    for name, model in models.items():
        values = []
        for record, target, rows in public_rows[name]:
            observer = next(player for player in record["players"]
                            if player.get("participated", True) and player["seat"] != target["seat"])
            values.append(public_hand_nll(model, observer["hole_cards"], rows,
                                          record.get("board")))
        metrics["public_evaluation"][name] = {
            "full_hand_nll": sum(values),
            "nll_per_hand": sum(values) / max(1, len(values)),
            "evaluation_label": "in-sample diagnostic",
        }
    provenance = {"month_utc": month, "source_path": str(Path(log_path).resolve()), "source_sha256": source_hash,
                  "game_manifest_hash": hashlib.sha256("\n".join(sorted(
                      eligible_games)).encode()).hexdigest(),
                  "schema_version": spec.RANGE_MODEL_VERSION,
                  "created_at": datetime.now(timezone.utc).isoformat(),
                  "foundation_version": version,
                  "permissions": "server-complete foundation labels only"}
    (destination / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (destination / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return models, metrics, destination


def load_foundation(path):
    path = Path(path)
    payload = load_gzip_json(path / "model.json.gz")
    if payload.get("format") == "leduc-range/2":
        raise ValueError("Rebuild the five-bucket foundation and replay into a new predictor")
    if payload.get("format") not in ("leduc-range/1", "leduc-range/3", spec.RANGE_MODEL_VERSION):
        raise ValueError("Incompatible range foundation")
    if set(payload.get("models", {})) != {"population", "Dominik", "heuristic"}:
        raise ValueError("Foundation needs all three experts")
    legacy = payload["format"] == "leduc-range/1"
    v3 = payload["format"] == "leduc-range/3"
    models = {name: CountModel(data, legacy, v3=v3) for name, data in payload["models"].items()}
    sidecar = path / "calibration.json"
    if sidecar.exists() and not legacy:
        models["population"].calibration = json.loads(sidecar.read_text())["counts"]
    return models
