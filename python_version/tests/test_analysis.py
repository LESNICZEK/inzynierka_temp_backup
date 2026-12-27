from leduc.analysis import human_baseline, mean_interval
from leduc.game import Game
from leduc.records import append_jsonl


def test_human_baseline_groups_and_date_filters(tmp_path):
    path = tmp_path / "games.jsonl"
    for month in [10, 11]:
        game = Game([20, 20], hole_cards=["Ks", "Qh"], board="Jh",
                    names=["Dominik", "Bot 2 (Heuristic)"],
                    player_kinds=["human", "bot"], bot_types=[None, "heuristic"])
        while not game.complete:
            game.apply({"action": "check_call"})
        record = game.server_record()
        record["finished_at"] = f"2026-{month}-15T00:00:00+00:00"
        append_jsonl(path, record)
    report = human_baseline(path)
    assert report["overall"]["hands"] == 2
    assert report["overall"]["net_chips"] == 2
    assert report["opponents"]["Bot 2 (Heuristic)"]["hands"] == 2
    assert report["months"]["2026-10"]["mean_net_chips"] == 1
    october = human_baseline(path, before="2026-11-01")
    assert october["overall"]["hands"] == 1
    assert "not proof" in report["note"]


def test_interval_handles_small_samples():
    assert mean_interval([1]) == [None, None]
    low, high = mean_interval([1, -1, 1, -1], iterations=100)
    assert low <= 0 <= high
