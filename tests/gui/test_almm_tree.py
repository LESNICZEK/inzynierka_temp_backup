from leduc.gui.controller import GameController
from leduc.gui.main_window import MainWindow
from leduc.range.model import CountModel


def test_tree_available_only_after_hand_and_expands_lazily(qtbot, tmp_path):
    models = {"population": CountModel()}
    controller = GameController(["Human", "ALMM"], [12, 12], ["human", "almm"],
                                tmp_path / "hands.jsonl", seed=4,
                                foundations=models, foundation=models["population"])
    window = MainWindow(controller)
    qtbot.addWidget(window)
    window.show()
    controller.start()
    while not controller.record:
        qtbot.waitUntil(lambda: controller.human.awaiting or controller.record is not None)
        if controller.human.awaiting:
            assert not hasattr(window, "analysis")
            controller.submit({"action": "check_call"})
            qtbot.wait(30)
    window.open_history()
    history = window.history_window
    qtbot.addWidget(history)
    assert history.analysis.isEnabled()
    trees = controller.players[1].trees
    history.analysis.click()
    explorer = history.explorer
    assert len(trees) == explorer.picker.count()
    for i, tree in enumerate(trees):
        event = controller.record["events"][tree["seq"]]
        assert event["search_ns"] == tree["search_ns"] > 0
        timing = f'Search {tree["search_ns"] / 1e9:.4f} s'
        assert timing in window.action_feed.toPlainText()
        assert timing in explorer.picker.itemText(i)
        explorer.picker.setCurrentIndex(i)
        assert timing in explorer.summary.text()
    explorer.picker.setCurrentIndex(0)
    assert "ALMM estimate of Human" in explorer.timeline.text()
    def count(node):
        total = sum(1 + count(child) for child in node.get("children", []))
        assert node["descendants"] == total
        return total

    assert count(explorer.root) > 0
    root = explorer.tree.topLevelItem(0)
    assert root.childCount() == len(trees[0]["children"])
    child = root.child(0)
    assert not child.childCount()
    child.setExpanded(True)
    assert child.childCount() > 0
    explorer.tree.setCurrentItem(child)
    assert "Opponent range" in explorer.info.text()
    explorer.up()
    assert explorer.tree.currentItem() == root
    explorer.picker.setCurrentIndex(len(trees) - 1)
    assert explorer.root["seq"] == trees[-1]["seq"]
    assert controller.new_hand(reset=True)
    history.id_filter.setText("missing-record")
    assert history.analysis.isHidden()
    history.id_filter.clear()
    history.analysis.click()
    assert history.explorer.trees == explorer.trees
    assert explorer.root["seq"] == trees[-1]["seq"]
    window.close()


def test_visibility_and_separate_memory(qtbot, tmp_path):
    import pytest
    from leduc.range.memory import PredictorMemory
    from leduc.range.foundation import atomic_gzip_json
    path = tmp_path / "foundation"
    path.mkdir()
    atomic_gzip_json(path / "model.json.gz", {
        "format": "leduc-range/3",
        "models": {name: {} for name in ("population", "Dominik", "heuristic")}})
    human = PredictorMemory("human", path, tmp_path)
    bot = PredictorMemory("bot", path, tmp_path)
    args = (["Dominik", "ALMM"], [12, 12], ["human", "almm"], tmp_path / "hands")
    options = dict(seed=4, predictor=human, foundations=human.foundations,
                   foundation=human.foundations["population"])
    with pytest.raises(ValueError, match="separate"):
        GameController(*args, **options, almm_predictor=human)
    control = GameController(*args, **options, almm_predictor=bot)
    window = MainWindow(control)
    qtbot.addWidget(window)
    window.show()
    control.start()
    qtbot.waitUntil(lambda: control.human.awaiting)
    assert window.predictions.isHidden()
    inference = control.inference
    window.hide_predictions.click()
    qtbot.waitUntil(window.predictions.isVisible)
    position = window.call_button.geometry()
    window.hide_predictions.click()
    qtbot.wait(30)
    assert window.call_button.geometry() == position
    assert window.predictions.isHidden() and control.inference is inference
    while not control.record:
        qtbot.waitUntil(lambda: control.human.awaiting or control.record is not None)
        if control.human.awaiting:
            control.submit({"action": "check_call"})
            qtbot.wait(30)
    assert set(bot.targets()) == {"Dominik"}
    assert human.targets() == {}
    saved = bot.records()[0]["events"]
    assert saved == control.record["events"]
    for event in saved:
        assert ("search_ns" in event) == (event.get("player") == 1)
    assert control.add_to_predictor()
    qtbot.waitUntil(lambda: not control.predictor_import_busy)
    assert set(human.targets()) == {"ALMM"}
    assert bot.snapshot("Dominik")["hand_count"] == 1
    window.close()
