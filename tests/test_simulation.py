import hashlib
import json

import pytest

from leduc.simulation import make_spot, play_rotation, run_simulation


def test_spots_are_distinct_fixed_and_seed_dependent():
    spot = make_spot(42, 0, 3)
    assert spot == make_spot(42, 0, 3)
    assert spot != make_spot(43, 0, 3)
    assert len(set(spot["stacks"])) == 3
    assert all(20 <= stack <= 100 for stack in spot["stacks"])
    assert len(set(spot["hole_cards"] + [spot["board"]])) == 4


def test_every_policy_receives_each_base_seat_once():
    spot = make_spot(42, 0, 2)
    seen = {name: [] for name in ["A", "B"]}
    for rotation in range(2):
        record = play_rotation(42, 0, rotation, spot,
                               ["heuristic", "heuristic"], ["A", "B"])
        for player in record["players"]:
            seat = player["seat"]
            seen[player["name"]].append((seat, player["starting_stack"],
                                         player["hole_cards"]))
    for values in seen.values():
        assert sorted(values) == sorted([
            (seat, spot["stacks"][seat], spot["hole_cards"][seat])
            for seat in range(2)
        ])


@pytest.mark.parametrize("players", [2, 3])
def test_requested_hand_counts_and_worker_reproducibility(tmp_path, players):
    policies = ["heuristic"] * players
    names = [chr(65 + index) for index in range(players)]
    runs = []
    for workers in [1, 2, 10]:
        run = run_simulation(2, policies, names, seed=42, workers=workers,
                             output_dir=tmp_path / f"run-{workers}")
        runs.append(run)
        assert len(run["records"]) == 2 * players
        assert run["results"]["completed_hands"] == 2 * players
    for run in runs[1:]:
        assert run["spots"] == runs[0]["spots"]
        assert run["results"] == runs[0]["results"]
        assert run["records"] == runs[0]["records"]
        assert (run["output_dir"] / "games.jsonl").read_bytes() == (
            runs[0]["output_dir"] / "games.jsonl").read_bytes()


def test_simulation_never_changes_root_dataset(tmp_path):
    source = tmp_path / "games.jsonl"
    source.write_bytes(b"original\n")
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    run = run_simulation(1, ["heuristic"] * 2, ["A", "B"], seed=2,
                         root=tmp_path, run_id="safe")
    assert run["output_dir"] != tmp_path
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before
    assert (tmp_path / "SIMULATIONS" / "safe" / "config.json").is_file()
    assert (tmp_path / "SIMULATIONS" / "safe" / "results.json").is_file()
    assert (tmp_path / "SIMULATIONS" / "safe" / "summary.txt").is_file()


def test_invalid_configuration_and_failures_are_loud(tmp_path):
    with pytest.raises(ValueError):
        run_simulation(1, ["human", "heuristic"], ["A", "B"],
                       output_dir=tmp_path / "human")
    with pytest.raises(RuntimeError, match="Simulation failed"):
        run_simulation(1, ["bad", "heuristic"], ["A", "B"],
                       output_dir=tmp_path / "failed")
    results = json.loads((tmp_path / "failed" / "results.json").read_text())
    assert results["status"] == "failed"
    assert results["failed_hands"] > 0


def test_three_player_tree_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="heads-up"):
        run_simulation(1, ["tree:A"] * 3, ["A", "B", "C"],
                       output_dir=tmp_path / "tree")
