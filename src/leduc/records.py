import fcntl
import json
from pathlib import Path

from .game import DECK, RULES


def validate_record(record, require_cards=False, expected_players=None):
    if not isinstance(record, dict):
        raise ValueError("Record must be a JSON object")
    if record.get("schema") != "leduc-gui/2":
        raise ValueError("Unsupported record schema")
    if record.get("variant") != "leduc_holdem":
        raise ValueError("Wrong game variant")
    if record.get("rules") != RULES:
        raise ValueError("Nonstandard game rules")
    count = record.get("player_count")
    if count not in (2, 3):
        raise ValueError("Unsupported player count")
    if expected_players is not None and count != expected_players:
        raise ValueError("Wrong initial player count")
    players = record.get("players")
    if not isinstance(players, list) or len(players) < count:
        raise ValueError("Invalid players array")
    participants = [player for player in players if player.get("participated", True)]
    if len(participants) != count:
        raise ValueError("Invalid initial participant count")
    seats = [player.get("seat") for player in players]
    names = [str(player.get("name", "")).strip().casefold() for player in players]
    if len(set(seats)) != len(players) or len(set(names)) != len(players) or "" in names:
        raise ValueError("Seats and nicknames must be unique")
    if not record.get("game_id") or not record.get("finished_at"):
        raise ValueError("Hand is unfinished")
    if not isinstance(record.get("events"), list) or not record["events"]:
        raise ValueError("Completed hand needs events")
    result = record.get("result")
    if not isinstance(result, dict) or result.get("reason") not in ("fold", "showdown"):
        raise ValueError("Completed result is missing")
    if require_cards:
        cards = [player.get("hole_cards") for player in participants]
        if record.get("board"):
            cards.append(record["board"])
        if any(card not in DECK for card in cards) or len(cards) != len(set(cards)):
            raise ValueError("Invalid or duplicate physical cards")
    return record


def read_jsonl(path, require_cards=False, expected_players=None):
    records = []
    issues = []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                record = json.loads(line)
                validate_record(record, require_cards, expected_players)
                records.append(record)
            except (json.JSONDecodeError, ValueError, TypeError, KeyError) as error:
                issues.append({"line": line_number, "reason": str(error)})
    return records, issues


def compact_json(record):
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"))


def append_jsonl(path, record, unique=True):
    validate_record(record)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as output:
        fcntl.flock(output.fileno(), fcntl.LOCK_EX)
        if unique:
            output.seek(0)
            for line in output:
                try:
                    if json.loads(line).get("game_id") == record["game_id"]:
                        raise ValueError("Duplicate game_id")
                except json.JSONDecodeError:
                    continue
        output.seek(0, 2)
        output.write(compact_json(record) + "\n")
        output.flush()
        fcntl.flock(output.fileno(), fcntl.LOCK_UN)
