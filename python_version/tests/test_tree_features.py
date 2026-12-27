import random

import pytest

from leduc import model_spec as spec
from leduc.game import Game
from leduc.observations import decision_view
from leduc.tree.features import build_features, extract_record_rows


def played_record(mode="continue", board="Jh"):
    game = Game([30, 30], dealer=0, rng=random.Random(2),
                hole_cards=["Ks", "Qh"], board=board,
                names=["Dominik", "Bot"], player_kinds=["human", "bot"],
                bot_types=[None, "heuristic"])
    if mode == "fold":
        game.apply({"action": "raise", "target": 2})
        game.apply({"action": "fold"})
    elif mode == "raise":
        game.apply({"action": "check_call"})
        game.apply({"action": "raise", "target": 2})
        game.apply({"action": "check_call"})
        while not game.complete:
            game.apply({"action": "check_call"})
    else:
        while not game.complete:
            game.apply({"action": "check_call"})
    return game.server_record()


def test_feature_set_sizes_and_finite_values():
    assert len(spec.ORIGINAL_CATEGORICAL) == 31
    assert len(spec.ORIGINAL_NUMERIC) == 28
    assert len(spec.ORIGINAL_FEATURES) == 59
    assert len(spec.COMPACT_FEATURES) == 59
    record = played_record()
    row = extract_record_rows(record, 0)[0]
    assert all(name in row for name in spec.ORIGINAL_FEATURES)


def test_training_and_runtime_rows_match_pre_action_state():
    record = played_record("raise")
    rows = extract_record_rows(record, 0)
    game = Game([30, 30], dealer=0, hole_cards=["Ks", "Qh"], board="Jh")
    game.apply({"action": "check_call"})
    runtime = build_features(decision_view(game))
    assert {name: rows[0][name] for name in spec.ORIGINAL_FEATURES} == {
        name: runtime[name] for name in spec.ORIGINAL_FEATURES}
    assert "preflop:hero:raise" not in rows[0]["history_full"]
    assert rows[0]["board_rank"] == "none"


def test_future_board_does_not_change_preflop_features():
    one = played_record("continue", "Jh")
    two = played_record("continue", "Qs")
    first = extract_record_rows(one, 0)[0]
    second = extract_record_rows(two, 0)[0]
    assert {name: first[name] for name in spec.ORIGINAL_FEATURES} == {
        name: second[name] for name in spec.ORIGINAL_FEATURES}


def test_initial_three_player_records_are_rejected_even_after_fold():
    game = Game([20, 20, 20], hole_cards=["Js", "Qh", "Ks"], board="Jh")
    game.apply({"action": "raise", "target": 2})
    game.apply({"action": "fold"})
    game.apply({"action": "fold"})
    with pytest.raises(ValueError, match="initially heads-up"):
        extract_record_rows(game.server_record(), 0)


@pytest.mark.parametrize("ratio,expected", [
    (0.19, "very_small"), (0.2, "small"), (0.39, "small"),
    (0.4, "medium"), (0.7, "big"), (1.1, "very_big"),
])
def test_size_boundaries_and_all_in_are_independent(ratio, expected):
    assert spec.size_bucket(ratio) == expected
    assert spec.size_outcome(ratio, True) == f"{expected}|true"
    assert spec.size_outcome(ratio, False) == f"{expected}|false"


def test_history_preserves_aggressive_attributes():
    record = played_record("raise")
    rows = extract_record_rows(record, 1)
    assert rows[0]["history_full"] == "none"
    all_rows = extract_record_rows(record, 0)
    assert any("hero:bet" in row["history_full"] for row in all_rows[1:])


@pytest.mark.parametrize("board,expected", [
    ("J", ["nuts", "weak", "strong"]),
    ("Q", ["weak", "nuts", "strong"]),
    ("K", ["weak", "strong", "nuts"]),
])
def test_strength_uses_only_visible_board(board, expected):
    for rank, strength in zip("JQK", expected):
        other = next(r for r in "JQK" if r != rank)
        game = Game([30, 30], dealer=1, hole_cards=[rank + "s", other + "s"],
                    board=board + "h")
        before = build_features(decision_view(game))
        assert before["hand_strength"] == "preflop"
        assert before["made_pair"] == "False"
        game.apply({"action": "check_call"})
        game.apply({"action": "check_call"})
        row = build_features(decision_view(game))
        assert row["hand_strength"] == strength
        assert row["made_pair"] == str(strength == "nuts")
