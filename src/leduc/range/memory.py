import fcntl
import json
import os
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from copy import copy
from pathlib import Path

from ..observations import observer_record, spectator_record
from ..paths import predictor_path
from ..progress import log_progress
from ..records import compact_json, validate_record
from .adapt import PersonalModel, learn_hand
from .foundation import load_foundation


def atomic_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


class PredictorMemory:
    def __init__(self, predictor_id, foundation_path, root=None, read_only=False):
        self.read_only = read_only
        self.path = predictor_path(predictor_id, root)
        self.foundation_path = Path(foundation_path)
        self.foundations = load_foundation(self.foundation_path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.games_path = self.path / "observer_games.jsonl"
        self.models_path = self.path / "online.sqlite3"
        self.stats_path = self.path / "stats.json"
        self.lock_path = self.path / ".write.lock"
        self.thread_lock = threading.RLock()
        self.offset = -1
        self.data = {}
        self.seen = set()
        self.ids = set()
        config = self.path / "config.json"
        if config.exists():
            saved = json.loads(config.read_text(encoding="utf-8"))
            if Path(saved["foundation_path"]).resolve() != self.foundation_path.resolve():
                raise ValueError("Predictor belongs to another foundation")
        else:
            atomic_json(config, {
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

    def _size(self):
        return self.games_path.stat().st_size if self.games_path.exists() else 0

    def _load(self, db):
        db.execute("CREATE TABLE IF NOT EXISTS state (id PRIMARY KEY, stats)")
        db.execute("CREATE TABLE IF NOT EXISTS seen (game, seat, PRIMARY KEY(game, seat))")
        db.execute("""CREATE TABLE IF NOT EXISTS cells (
            name, level, context, updated, counts, PRIMARY KEY(name, level, context))""")
        row = db.execute("SELECT stats FROM state WHERE id=1").fetchone()
        self.data = {}
        self.seen = set()
        self.ids = set()
        self.offset = 0
        if not row:
            return
        stats = json.loads(row[0])
        self.data = stats["targets"]
        for data in self.data.values():
            reference = self.foundations[data["archetype"]]
            data["model"] = PersonalModel(reference, data["hand_count"])
        for name, level, key, updated, counts in db.execute("SELECT * FROM cells"):
            self.data[name]["model"].counts[level, key] = updated, json.loads(counts)
        self.seen = set(db.execute("SELECT game, seat FROM seen"))
        self.ids = {game for game, seat in self.seen}
        self.offset = stats["log_bytes"]

    def _learn(self, db, record):
        if record.get("schema") != "leduc-observer/1":
            raise ValueError("Expected observer records")
        target = record["target"]
        shown = record["result"]["reason"] == "showdown"
        if shown != target["revealed"] or shown != bool(target["private_card"]):
            raise ValueError("Inconsistent target reveal")
        key = record["game_id"], target["seat"]
        if key in self.seen:
            return False
        name = target["name"]
        data = self.data.setdefault(name, {})
        changed = learn_hand(data, self.foundations, record)
        if not self.read_only:
            cells = []
            for level, context in changed:
                updated, counts = data["model"].counts[level, context]
                cells.append((name, level, context, updated, compact_json(counts)))
            db.executemany("INSERT OR REPLACE INTO cells VALUES (?,?,?,?,?)", cells)
            db.execute("INSERT INTO seen VALUES (?,?)", key)
        self.seen.add(key)
        self.ids.add(key[0])
        return True

    def _save(self, db):
        stats = {
            "approved_hands": len(self.seen), "unique_game_ids": len(self.ids),
            "foundation_path": str(self.foundation_path.resolve()),
            "log_bytes": self.offset,
            "targets": {name: {k: v for k, v in data.items() if k != "model"}
                        for name, data in self.data.items()},
        }
        db.execute("INSERT OR REPLACE INTO state VALUES (1,?)", (compact_json(stats),))
        atomic_json(self.stats_path, stats)

    def _sync(self, db, size):
        if self.offset == size:
            return
        self._load(db)
        if self.offset > size:
            raise ValueError("Predictor observation log was truncated")
        if self.offset == size:
            return
        # Only legacy logs or an interrupted write have an uncached tail.
        with self.games_path.open("rb") as source:
            source.seek(self.offset)
            for line in source:
                if line.strip():
                    self._learn(db, json.loads(line))
        self.offset = size
        if not self.read_only:
            self._save(db)

    def _update(self, records=()):
        if records and self.read_only:
            raise ValueError("Predictor is read-only")
        with self.write_lock():
            size = self._size()
            if not records and (self.offset == size or (not size and not self.data)):
                return []
            path = self.models_path
            if self.read_only and not path.exists():
                path = ":memory:"
            try:
                with closing(sqlite3.connect(path)) as db, db:
                    self._sync(db, size)
                    added = [r for r in records if self._learn(db, r)]
                    if added:
                        with self.games_path.open("ab") as output:
                            for record in added:
                                output.write((compact_json(record) + "\n").encode())
                            self.offset = output.tell()
                        self._save(db)
                    return added
            except Exception:
                self.offset = -1
                self.data = {}
                self.seen.clear()
                self.ids.clear()
                if self._size() > size:
                    with self.games_path.open("rb+") as output:
                        output.truncate(size)
                raise

    def contains(self, game_id):
        self._update()
        return game_id in self.ids

    def targets(self):
        self._update()
        return self.data

    def snapshot(self, name):
        # A history import must not change the hand currently on screen.
        with self.thread_lock:
            data = self.targets().get(name)
            if not data:
                return None
            model = copy(data["model"])
            model.counts = model.counts.copy()
            return dict(data, model=model)

    def import_hand(self, server_record, observer_seat):
        validate_record(server_record)
        if server_record.get("player_count") != 2:
            raise ValueError("Personal predictor imports are heads-up only")
        observed = observer_record(server_record, observer_seat)
        added = self._import([observed])
        if not added:
            return {"status": "already_in_predictor", "changed": False}
        return {"status": "added", "changed": True, "record": observed}

    def import_spectator_hand(self, server_record):
        validate_record(server_record)
        if server_record.get("player_count") != 2:
            raise ValueError("Spectator predictor imports are heads-up only")
        observed = [spectator_record(server_record, player["seat"])
                    for player in server_record["players"] if player.get("participated", True)]
        added = self._import(observed)
        return {"status": "added" if added else "already_in_predictor",
                "changed": bool(added), "records": added, "game_id": server_record["game_id"]}

    def _import(self, records):
        started = time.monotonic()
        added = self._update(records)
        if added:
            log_progress(f"Predictor import {records[0]['game_id']}: "
                         f"{len(self.seen)} approved hands in {time.monotonic() - started:.3f}s")
        return added


def replay_range(source, predictor, foundation, root=None):
    path = predictor_path(source, root) / "observer_games.jsonl"
    with path.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    predictor_path(predictor, root).mkdir(parents=True, exist_ok=False)
    memory = PredictorMemory(predictor, foundation, root)
    memory._import(records)
    return memory
