import copy
import json
from pathlib import Path

import pytest

from leduc.game import RULES
from leduc.records import append_jsonl, compact_json, read_jsonl, validate_record


def valid_record():
    return {
        "schema": "leduc-gui/2",
        "game_id": "old-valid-game",
        "started_at": "2025-01-01T00:00:00+00:00",
        "finished_at": "2025-01-01T00:01:00+00:00",
        "variant": "leduc_holdem",
        "engine": {"name": "LeducHand", "version": "2.0"},
        "rules": copy.deepcopy(RULES),
        "dealer_button": 0,
        "player_count": 2,
        "players": [
            {
                "seat": 0,
                "name": "Old Human",
                "kind": "human",
                "bot_type": None,
                "participated": True,
                "starting_stack": 20,
                "final_stack": 21,
                "net": 1,
                "hole_cards": "Ks",
                "folded": False,
                "contributed": 1,
                "paid_out": 2,
            },
            {
                "seat": 1,
                "name": "Old Bot",
                "kind": "bot",
                "bot_type": "heuristic",
                "participated": True,
                "starting_stack": 20,
                "final_stack": 19,
                "net": -1,
                "hole_cards": "Qh",
                "folded": True,
                "contributed": 1,
                "paid_out": 0,
            },
        ],
        "board": None,
        "events": [{"seq": 0, "type": "action", "action": "fold"}],
        "result": {
            "pot": 2,
            "reason": "fold",
            "winner_seats": [0],
            "winner_names": ["Old Human"],
            "final_stacks": [21, 19],
            "payoffs": [1, -1],
        },
    }


def test_old_valid_root_records_load_and_malformed_lines_are_diagnosed():
    path = Path(__file__).parents[1] / "games.jsonl"
    before = path.read_bytes()
    records, issues = read_jsonl(path)
    assert len(records) == 757
    assert records[0]["game_id"] == "494e2e74-76c9-44f6-9203-0469b8db9d42"
    assert validate_record(records[0]) is records[0]
    malformed = {issue["line"]: issue for issue in issues if issue["line"] in (100, 512)}
    assert set(malformed) == {100, 512}
    assert all("line 1 column" in issue["reason"] for issue in malformed.values())
    assert all(issue["reason"] for issue in issues)
    assert path.read_bytes() == before


def test_jsonl_skips_malformed_and_invalid_records_with_line_numbers(tmp_path):
    path = tmp_path / "games.jsonl"
    good = valid_record()
    wrong_schema = valid_record()
    wrong_schema["game_id"] = "wrong-schema"
    wrong_schema["schema"] = "old/1"
    path.write_text(
        compact_json(good) + "\n{not json\n" + compact_json(wrong_schema) + "\n",
        encoding="utf-8",
    )
    before = path.read_bytes()
    records, issues = read_jsonl(path, require_cards=True, expected_players=2)
    assert [record["game_id"] for record in records] == ["old-valid-game"]
    assert [issue["line"] for issue in issues] == [2, 3]
    assert "schema" in issues[1]["reason"]
    assert path.read_bytes() == before


def test_append_is_compact_and_rejects_duplicate_game_id(tmp_path):
    path = tmp_path / "nested" / "games.jsonl"
    record = valid_record()
    append_jsonl(path, record)
    assert path.read_text(encoding="utf-8") == compact_json(record) + "\n"
    duplicate = copy.deepcopy(record)
    duplicate["players"][0]["name"] = "Changed Name"
    with pytest.raises(ValueError, match="Duplicate game_id"):
        append_jsonl(path, duplicate)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["players"][0]["name"] == "Old Human"


def test_card_validation_rejects_unknown_and_duplicate_cards():
    unknown = valid_record()
    unknown["players"][0]["hole_cards"] = "As"
    with pytest.raises(ValueError, match="cards"):
        validate_record(unknown, require_cards=True)
    duplicate = valid_record()
    duplicate["players"][1]["hole_cards"] = "Ks"
    with pytest.raises(ValueError, match="cards"):
        validate_record(duplicate, require_cards=True)


def test_incomplete_and_wrong_player_count_records_are_rejected(tmp_path):
    unfinished = valid_record()
    unfinished["finished_at"] = None
    with pytest.raises(ValueError, match="unfinished"):
        validate_record(unfinished)
    with pytest.raises(ValueError, match="initial player count"):
        validate_record(valid_record(), expected_players=3)
    path = tmp_path / "games.jsonl"
    path.write_text(compact_json(unfinished) + "\n", encoding="utf-8")
    records, issues = read_jsonl(path)
    assert records == []
    assert issues[0]["line"] == 1
    assert "unfinished" in issues[0]["reason"]
