import os
import subprocess
import sys

from leduc import paths


def test_paths_do_not_depend_on_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert paths.root_log() == paths.PROJECT_ROOT / "games.jsonl"
    assert paths.foundations().parent.name == "PREDICTORS_MEMORY"


def test_unsafe_artifact_ids_are_rejected():
    for value in ["../other", "a/b", "", ".", "..", "white space"]:
        try:
            paths.safe_id(value)
        except ValueError:
            pass
        else:
            raise AssertionError(value)
    assert paths.safe_id("Dominik-1.test") == "Dominik-1.test"


def test_cli_help_lists_commands():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(paths.PROJECT_ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-m", "leduc", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0
    for command in [
        "gui", "simulate", "train-tree", "train-foundation", "analyze-human",
        "evaluate-range", "observe-range",
    ]:
        assert command in result.stdout
