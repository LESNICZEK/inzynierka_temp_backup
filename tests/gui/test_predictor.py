from leduc.gui.predictor import PredictorWindow
from leduc.range.foundation import atomic_gzip_json
from leduc.range.memory import PredictorMemory
from leduc.range.model import CountModel


def test_empty_predictor_browser_has_no_automatic_hands(qtbot, tmp_path):
    foundation = tmp_path / "foundation"
    foundation.mkdir()
    atomic_gzip_json(foundation / "model.json.gz", {
        "format": "leduc-range/1", "models": {
            name: CountModel().counts for name in ["population", "Dominik", "heuristic"]}})
    memory = PredictorMemory("one", foundation, root=tmp_path)
    window = PredictorWindow(memory)
    qtbot.addWidget(window)
    assert window.list.count() == 0
    assert memory.records() == []
