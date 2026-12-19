from ..progress import log_progress
from ..records import read_jsonl
from .memory import PredictorMemory


def observe_hands(log_path, predictor_id, foundation_path, hands, root=None):
    if hands < 1:
        raise ValueError("Hands must be positive")
    memory = PredictorMemory(predictor_id, foundation_path, root=root)
    records, issues = read_jsonl(log_path, require_cards=True, expected_players=2)
    if hands > len(records):
        raise ValueError(f"Requested {hands} hands but only {len(records)} are eligible")
    added = 0
    for record in records[:hands]:
        result = memory.import_spectator_hand(record)
        added += bool(result["changed"])
    targets = memory.targets()
    summary = {"requested_hands": hands, "new_watched_hands": added,
               "excluded_records": len(issues),
               "targets": {name: data["hand_count"] for name, data in targets.items()},
               "predictor_path": str(memory.path)}
    log_progress(f"Spectator training: watched {added} new hands from {log_path}")
    return {"memory": memory, "summary": summary}
