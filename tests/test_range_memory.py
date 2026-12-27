import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from leduc.game import Game
from leduc.observations import observer_record
from leduc.range.foundation import atomic_gzip_json
from leduc.range.memory import PredictorMemory
from leduc.range.model import CountModel


def foundation(tmp_path):
    path = tmp_path / "foundation"
    path.mkdir(exist_ok=True)
    atomic_gzip_json(path / "model.json.gz", {
        "format": "leduc-range/1", "version": "test",
        "models": {name: CountModel().counts for name in ["population", "Dominik", "heuristic"]}})
    return path


def server_record(target_card="Js", showdown=False):
    game = Game([20, 20], dealer=0, hole_cards=["Qh", target_card], board="Kh",
                names=["Observer", "Target"], player_kinds=["human", "bot"],
                bot_types=[None, "heuristic"])
    if showdown:
        while not game.complete:
            game.apply({"action": "check_call"})
    else:
        game.apply({"action": "raise", "target": 2})
        game.apply({"action": "fold"})
    return game.server_record()


def test_explicit_import_is_redacted_idempotent_and_isolated(tmp_path):
    first = PredictorMemory("one", foundation(tmp_path), root=tmp_path)
    second = PredictorMemory("two", foundation(tmp_path), root=tmp_path)
    record = server_record()
    assert not first.contains(record["game_id"])
    added = first.import_hand(record, 0)
    assert added["changed"]
    assert added["record"]["observer"]["private_card"] == "Qh"
    assert added["record"]["target"]["private_card"] is None
    assert "Js" not in json.dumps(added["record"])
    assert first.import_hand(record, 0)["status"] == "already_in_predictor"
    assert len(first.records()) == 1
    assert second.records() == []
    assert first.stats_path.is_file()
    assert first.models_path.is_file()


def test_showdown_reveal_and_three_player_rejection(tmp_path):
    memory = PredictorMemory("one", foundation(tmp_path), root=tmp_path)
    shown = memory.import_hand(server_record("Js", True), 0)["record"]
    assert shown["target"]["private_card"] == "Js"
    game = Game([20, 20, 20], hole_cards=["Qh", "Js", "Kh"], board="Qs")
    game.apply({"action": "raise", "target": 2})
    game.apply({"action": "fold"})
    game.apply({"action": "fold"})
    with pytest.raises(ValueError, match="heads-up"):
        memory.import_hand(game.server_record(), 0)


def test_no_memory_is_created_without_explicit_import(tmp_path):
    memory = PredictorMemory("one", foundation(tmp_path), root=tmp_path)
    assert memory.records() == []
    assert not memory.games_path.exists()
    assert memory.targets() == {}


def test_concurrent_imports_are_serialized_across_instances(tmp_path):
    shared_foundation = foundation(tmp_path)
    first = PredictorMemory("one", shared_foundation, root=tmp_path)
    second = PredictorMemory("one", shared_foundation, root=tmp_path)
    record = server_record()
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(
            lambda memory: memory.import_hand(record, 0), [first, second]))
    assert sum(result["changed"] for result in results) == 1
    assert len(first.records()) == 1
    assert first.stats_path.is_file()
    assert first.models_path.is_file()


def test_replay_preserves_both_views_and_restart_is_incremental(tmp_path, monkeypatch):
    from leduc.range import memory
    path = foundation(tmp_path)
    source = PredictorMemory("source", path, tmp_path)
    first = server_record()
    source.import_hand(first, 0)
    source.import_spectator_hand(server_record("Ks", True))
    copy = memory.replay_range("source", "copy", path, tmp_path)
    assert copy.records() == source.records()
    with pytest.raises(FileExistsError):
        memory.replay_range("source", "copy", path, tmp_path)

    calls = []
    original = memory.learn_hand

    def track(data, foundations, record):
        calls.append(record["game_id"])
        return original(data, foundations, record)

    monkeypatch.setattr(memory, "learn_hand", track)
    resumed = PredictorMemory("copy", path, tmp_path)
    for name, data in source.targets().items():
        loaded = resumed.targets()[name]
        assert loaded["model"].counts == data["model"].counts
        assert loaded["expert_nll"] == data["expert_nll"]
    assert not resumed.import_hand(first, 0)["changed"]
    new = server_record()
    resumed.import_hand(new, 0)
    assert copy.targets()["Target"]["hand_count"] == 3
    assert calls == [new["game_id"]]
    assert len(source.records()) == 3


def test_failed_save_can_be_retried_without_double_counting(tmp_path, monkeypatch):
    memory = PredictorMemory("one", foundation(tmp_path), tmp_path)
    memory.import_hand(server_record(), 0)
    record = server_record("Ks", True)

    def fail(db):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(memory, "_save", fail)
        with pytest.raises(OSError):
            memory.import_hand(record, 0)
    assert len(memory.records()) == 1
    assert memory.import_hand(record, 0)["changed"]
    assert memory.targets()["Target"]["hand_count"] == 2


def test_read_only_legacy_log_is_unchanged(tmp_path):
    path = foundation(tmp_path)
    memory = PredictorMemory("legacy", path, tmp_path, read_only=True)
    observed = observer_record(server_record(), 0)
    memory.games_path.write_text(json.dumps(observed) + "\n")
    memory.stats_path.write_text("old statistics")
    assert memory.targets()["Target"]["hand_count"] == 1
    assert memory.stats_path.read_text() == "old statistics"
    assert not memory.models_path.exists()
    with pytest.raises(ValueError, match="read-only"):
        memory.import_hand(server_record(), 0)


def test_restart_only_learns_missing_log_tail(tmp_path, monkeypatch):
    from leduc.range import memory

    path = foundation(tmp_path)
    original = PredictorMemory("one", path, tmp_path)
    original.import_hand(server_record(), 0)
    pending = observer_record(server_record("Ks", True), 0)
    with original.games_path.open("a") as log:
        log.write(json.dumps(pending) + "\n")

    seen = []
    learn = memory.learn_hand

    def track(data, foundations, record):
        seen.append(record["game_id"])
        return learn(data, foundations, record)

    monkeypatch.setattr(memory, "learn_hand", track)
    for _ in range(2):
        resumed = PredictorMemory("one", path, tmp_path)
        assert resumed.targets()["Target"]["hand_count"] == 2
    assert seen == [pending["game_id"]]


def test_replay_into_strength_foundation_preserves_observations(tmp_path):
    from leduc import model_spec as spec
    from leduc.range.memory import replay_range

    original = PredictorMemory("old", foundation(tmp_path), root=tmp_path)
    original.import_hand(server_record("Ks", True), 0)
    before = original.games_path.read_bytes()
    path = tmp_path / "strength"
    path.mkdir()
    atomic_gzip_json(path / "model.json.gz", {
        "format": spec.RANGE_MODEL_VERSION, "version": "strength",
        "models": {name: {} for name in ["population", "Dominik", "heuristic"]}})
    fresh = replay_range("old", "new", path, root=tmp_path)
    assert original.games_path.read_bytes() == fresh.games_path.read_bytes() == before
    assert original.snapshot("Target")["model"].legacy
    restarted = PredictorMemory("new", path, root=tmp_path)
    model = restarted.snapshot("Target")["model"]
    assert not model.legacy
    assert model.rank_counts("10", "()", "nuts")["check"] == 1
    assert model.rank_counts("10", "()", "K")["check"] == 1


def test_october_counts_are_separate_from_simulated_calibration(tmp_path):
    from leduc.range.foundation import train_foundation, load_foundation
    from leduc.range.calibration import build_calibration

    log = tmp_path / "source.jsonl"
    october, november = server_record(), server_record()
    october["finished_at"] = "2026-11-01T00:30:00+01:00"
    november["finished_at"] = "2026-11-01T00:00:00+00:00"
    log.write_text(json.dumps(october) + "\n" + json.dumps(november))
    game = Game([91, 91], dealer=1, hole_cards=["Qh", "Ks"], board="Js",
                bot_types=["probe", "tree"])
    for move in [{"action": "raise", "target": 89}, {"action": "check_call"},
                 {"action": "raise", "target": 1}, {"action": "check_call"}]:
        game.apply(move)
    probe = tmp_path / "probe.jsonl"
    probe.write_text(json.dumps(game.server_record()))
    before, _, _ = train_foundation(log, root=tmp_path, month="2026-10")
    _, metrics, path = train_foundation(log, root=tmp_path, month="2026-10",
                                        calibration_logs=[probe])
    assert metrics["eligible_hands"] == 1
    assert metrics["decisions"]["outside_month"] == 1
    after = load_foundation(path)
    for name in after:
        assert before[name].counts == after[name].counts
    assert after["population"].calibration == {
        "fold:postflop:strong:0-5": [0, 1], "open:preflop:K:50": [0, 1]}
    assert after["Dominik"].calibration is None
    assert after["heuristic"].calibration is None
    with pytest.raises(ValueError, match="repeated"):
        build_calibration([probe, probe])
    with pytest.raises(ValueError, match="simulation"):
        build_calibration([log])
