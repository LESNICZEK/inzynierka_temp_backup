"""Optional synthetic evidence for sparse population forecasts only."""

import hashlib
from pathlib import Path

from ..records import read_jsonl
from .contexts import calibration_key, extract_server_contexts, legal_sizes
from .model import event_size


def build_calibration(paths):
    counts = {}
    sources = {}
    seen = set()
    for path in paths:
        path = Path(path)
        records, issues = read_jsonl(path, require_cards=True, expected_players=2)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if issues or not records or digest in sources:
            raise ValueError("Invalid or repeated calibration log")
        sources[digest] = {"path": str(path), "hands": len(records)}
        for record in records:
            players = record["players"]
            kinds = [p.get("bot_type") for p in players]
            if (not set(kinds) & {"almm", "probe"} or not set(kinds) & {"heuristic", "tree"}
                    or any(p["kind"] != "bot" for p in players)):
                raise ValueError("Expected ALMM or probe vs tree or heuristic simulation")
            observer = kinds.index("almm") if "almm" in kinds else kinds.index("probe")
            key = kinds[1 - observer], record["game_id"]
            if key in seen:
                raise ValueError("Repeated calibration hand")
            seen.add(key)
            for row in extract_server_contexts(record, 1 - observer, observer):
                ctx = row["context"]
                if ctx["to_call"] and (ctx["can_raise"] or ctx["price_factor"] < 1):
                    cell = counts.setdefault(calibration_key(ctx, row["rank"], False), [0, 0])
                    cell[0] += int(row["action"] == "fold")
                    cell[1] += 1
                if ctx["shove_factor"] and row["action"] in ("bet", "raise"):
                    # Include only sizes where both labels were attainable.
                    sizes = legal_sizes(ctx)
                    bucket = event_size(row["event"]).split("|")[0]
                    if not {bucket + "|true", bucket + "|false"} <= sizes:
                        continue
                    cell = counts.setdefault(calibration_key(ctx, row["rank"], True), [0, 0])
                    cell[0] += int(row["event"]["all_in"])
                    cell[1] += 1
    return {"sources": sources, "counts": counts}
