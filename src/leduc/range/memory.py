import fcntl
import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from ..observations import observer_record, spectator_record
from ..paths import predictor_path
from ..progress import log_progress
from ..records import compact_json, validate_record
from .adapt import fit_targets, restore_targets, serialized_targets
from .foundation import atomic_gzip_json, load_foundation, load_gzip_json


def atomic_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


class PredictorMemory:
    def __init__(self, predictor_id, foundation_path, root=None):
        self.path = predictor_path(predictor_id, root)
        self.foundation_path = Path(foundation_path)
        self.foundations = load_foundation(self.foundation_path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.games_path = self.path / "observer_games.jsonl"
        self.models_path = self.path / "personal_models.json.gz"
        self.stats_path = self.path / "stats.json"
        self.lock_path = self.path / ".write.lock"
        self.thread_lock = threading.RLock()
        if not (self.path / "config.json").exists():
            atomic_json(self.path / "config.json", {
                "predictor_id": predictor_id,
                "foundation_path": str(self.foundation_path.resolve()),
                "information_view": "leduc-observer/1",
            })

    @contextmanager
    def write_lock(self):
        with self.thread_lock:
            with self.lock_path.open("a") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                yield
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def records(self):
        if not self.games_path.exists():
            return []
        with self.games_path.open(encoding="utf-8") as source:
            return [json.loads(line) for line in source if line.strip()]

    def contains(self, game_id):
        return any(record["game_id"] == game_id for record in self.records())

    def import_hand(self, server_record, observer_seat):
        validate_record(server_record)
        if server_record.get("player_count") != 2:
            raise ValueError("Personal predictor imports are heads-up only")
        observed = observer_record(server_record, observer_seat)
        with self.write_lock():
            records = self.records()
            if any(record["game_id"] == server_record["game_id"]
                   and record["target"]["seat"] == observed["target"]["seat"]
                   for record in records):
                return {"status": "already_in_predictor", "changed": False}
            started = time.monotonic()
            log_progress(f"Predictor import {server_record['game_id']}: "
                         f"fitting {len(records) + 1} approved hands")
            targets = fit_targets(records + [observed], self.foundations)
            with self.games_path.open("a", encoding="utf-8") as output:
                output.write(compact_json(observed) + "\n")
                output.flush()
            self._write_cache(records + [observed], targets)
            log_progress(f"Predictor import {server_record['game_id']}: "
                         f"finished in {time.monotonic() - started:.3f}s")
            return {"status": "added", "changed": True, "record": observed}

    def import_spectator_hand(self, server_record):
        validate_record(server_record)
        if server_record.get("player_count") != 2:
            raise ValueError("Spectator predictor imports are heads-up only")
        players = [player for player in server_record["players"]
                   if player.get("participated", True)]
        with self.write_lock():
            records = self.records()
            existing = {(record["game_id"], record["target"]["seat"])
                        for record in records}
            observed = [spectator_record(server_record, player["seat"])
                        for player in players]
            added = [record for record in observed
                     if (record["game_id"], record["target"]["seat"]) not in existing]
            if not added:
                return {"status": "already_in_predictor", "changed": False,
                        "game_id": server_record["game_id"]}
            started = time.monotonic()
            log_progress(f"Spectator import {server_record['game_id']}: fitting "
                         f"{len(records) + len(added)} target-hand records")
            targets = fit_targets(records + added, self.foundations)
            with self.games_path.open("a", encoding="utf-8") as output:
                for record in added:
                    output.write(compact_json(record) + "\n")
                output.flush()
            self._write_cache(records + added, targets)
            log_progress(f"Spectator import {server_record['game_id']}: "
                         f"finished in {time.monotonic() - started:.3f}s")
            return {"status": "added", "changed": True, "records": added,
                    "game_id": server_record["game_id"]}

    def rebuild(self):
        with self.write_lock():
            records = self.records()
            targets = fit_targets(records, self.foundations)
            self._write_cache(records, targets)
            return targets

    def _write_cache(self, records, targets):
        atomic_gzip_json(self.models_path, {"format": "leduc-personal/1",
                                            "targets": serialized_targets(targets)})
        stats = {"approved_hands": len(records),
                 "unique_game_ids": len(set(record["game_id"] for record in records)),
                 "targets": {name: {key: value for key, value in data.items()
                                    if key not in ("model", "em")}
                             for name, data in targets.items()},
                 "em": {name: {key: value for key, value in data["em"].items()
                               if key != "hands"} for name, data in targets.items()},
                 "foundation_path": str(self.foundation_path)}
        atomic_json(self.stats_path, stats)
        return targets

    def targets(self):
        if not self.models_path.exists():
            return {}
        payload = load_gzip_json(self.models_path)
        if payload.get("format") != "leduc-personal/1":
            raise ValueError("Incompatible personal model cache")
        return restore_targets(payload["targets"], self.foundations)
