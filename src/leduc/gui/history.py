from pathlib import Path
from ..paths import safe_id
from ..range.foundation import atomic_gzip_json, load_gzip_json
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (QHBoxLayout, QLabel, QLineEdit, QListWidget,
                             QPushButton, QSlider, QSpinBox, QSplitter,
                             QTextEdit, QVBoxLayout, QWidget)
from PyQt6.QtCore import Qt

from ..records import read_jsonl
from .narration import deal_lines, event_line, record_state, result_lines
from .table import TableWidget


def tree_path(log, record):
    log = Path(log)
    return log.parent / (log.name + ".trees") / (safe_id(record["game_id"]) + ".json.gz")


def save_trees(log, record, trees, reconstructed=False):
    path = tree_path(log, record)
    path.parent.mkdir(exist_ok=True)
    atomic_gzip_json(path, {"trees": trees, "reconstructed": reconstructed})


class HistoryWindow(QWidget):
    def __init__(self, log_path, controller):
        super().__init__()
        self.setWindowTitle("Full server history")
        self.resize(1050, 720)
        self.log = log_path
        self.all_records, self.issues = read_jsonl(log_path)
        self.all_records.reverse()
        self.records = list(self.all_records)
        self.controller = controller
        self.predictor = controller.predictor
        self.index = 0
        self.event_index = 0
        self.list = QListWidget()
        for record in self.records:
            names = " vs ".join(player["name"] for player in record["players"]
                                if player.get("participated", True))
            result = ", ".join(record["result"]["winner_names"]) or "No contested winner"
            self.list.addItem(f"{record['finished_at'][:16]}  {names}\n{result}")
        self.details = QTextEdit()
        self.details.setReadOnly(True)
        self.previous = QPushButton("← Action")
        self.next = QPushButton("Action →")
        self.previous_hand = QPushButton("← Hand")
        self.next_hand = QPushButton("Hand →")
        self.play = QPushButton("Autoplay")
        self.add = QPushButton("Add to current predictor")
        self.position = QLabel()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.previous.clicked.connect(lambda: self.step(-1))
        self.next.clicked.connect(lambda: self.step(1))
        self.previous_hand.clicked.connect(lambda: self.select_hand(self.index - 1))
        self.next_hand.clicked.connect(lambda: self.select_hand(self.index + 1))
        self.play.clicked.connect(self.autoplay)
        self.add.clicked.connect(self.add_record)
        controller.predictor_import_succeeded.connect(self.import_finished)
        controller.predictor_import_failed.connect(self.import_failed)
        self.list.currentRowChanged.connect(self.select)
        self.slider.valueChanged.connect(self.seek)
        buttons = QHBoxLayout()
        for button in [self.previous_hand, self.previous, self.next, self.next_hand,
                       self.play, self.add]:
            buttons.addWidget(button)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        self.table = TableWidget(3)
        right_layout.addWidget(self.table, 1)
        right_layout.addWidget(self.details)
        right_layout.addWidget(self.position)
        right_layout.addWidget(self.slider)
        right_layout.addLayout(buttons)
        self.id_filter = QLineEdit()
        self.id_filter.setPlaceholderText("Game ID or nickname")
        self.pot_filter = QSpinBox()
        self.pot_filter.setRange(0, 1000000)
        self.pot_filter.setPrefix("Minimum pot: ")
        self.id_filter.textChanged.connect(self.apply_filters)
        self.pot_filter.valueChanged.connect(self.apply_filters)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(self.id_filter)
        left_layout.addWidget(self.pot_filter)
        left_layout.addWidget(self.list)
        self.analysis = QPushButton("ALMM decisions")
        self.analysis.hide()
        self.analysis.clicked.connect(self.open_tree)
        left_layout.addWidget(self.analysis)
        splitter = QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setSizes([300, 750])
        layout = QVBoxLayout(self)
        layout.addWidget(splitter)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.autoplay_step)
        if self.records:
            self.list.setCurrentRow(0)
        else:
            self.add.setEnabled(False)

    def apply_filters(self):
        text = self.id_filter.text().strip().casefold()
        minimum = self.pot_filter.value()
        self.records = [record for record in self.all_records
                        if record["result"]["pot"] >= minimum
                        and (not text or text in record["game_id"].casefold()
                             or any(text in player["name"].casefold()
                                    for player in record["players"]))]
        self.list.clear()
        for record in self.records:
            names = " vs ".join(player["name"] for player in record["players"]
                                if player.get("participated", True))
            result = ", ".join(record["result"]["winner_names"]) or "No contested winner"
            self.list.addItem(f"{record['finished_at'][:16]}  {names}\n{result}")
        self.details.setPlainText("No matching hands" if not self.records else "")
        self.add.setEnabled(False)
        if self.records:
            self.list.setCurrentRow(0)

    def open_tree(self):
        from .almm_tree import DecisionTree
        record = self.records[self.index]
        data = load_gzip_json(tree_path(self.log, record))
        trees = data["trees"]
        index = sum(t["seq"] < self.event_index for t in trees)
        self.explorer = DecisionTree(trees, max(0, index - 1), self)
        if data["reconstructed"]:
            self.explorer.setWindowTitle("ALMM · Reconstructed decision explorer")
        self.explorer.show()

    def select_hand(self, index):
        if self.records:
            self.list.setCurrentRow(max(0, min(len(self.records) - 1, index)))

    def select(self, index):
        self.analysis.hide()
        if index < 0:
            return
        record = self.records[index]
        if any(p.get("bot_type") == "almm" for p in record["players"]):
            self.analysis.show()
            self.analysis.setEnabled(tree_path(self.log, record).is_file())
        self.index = index
        self.event_index = 0
        self.slider.setRange(0, len(self.records[index]["events"]))
        self.show_prefix()

    def show_prefix(self):
        if not self.records:
            return
        record = self.records[self.index]
        state = record_state(record, self.event_index)
        names = [player["name"] for player in record["players"]]
        cards = [player.get("hole_cards") for player in record["players"]]
        self.table.show_state(state, names, cards)
        lines = deal_lines(record)
        lines += [event_line(event) for event in record["events"][:self.event_index]]
        if self.event_index == len(record["events"]):
            lines += result_lines(record)
        self.details.setPlainText("\n".join(lines))
        self.details.verticalScrollBar().setValue(self.details.verticalScrollBar().maximum())
        self.position.setText(f"Action {self.event_index} / {len(record['events'])}")
        if self.slider.value() != self.event_index:
            self.slider.setValue(self.event_index)
        humans = [player for player in record["players"]
                  if player.get("participated", True) and player.get("kind") == "human"]
        if not self.controller.predictor_import_busy:
            self.add.setText("Add to current predictor")
        self.add.setEnabled(bool(self.predictor and record["player_count"] == 2
                                 and len(humans) == 1
                                 and not self.controller.predictor_import_busy))

    def step(self, amount):
        if self.records:
            self.event_index = max(0, min(len(self.records[self.index]["events"]),
                                          self.event_index + amount))
            self.show_prefix()

    def seek(self, value):
        if self.records and value != self.event_index:
            self.event_index = value
            self.show_prefix()

    def autoplay_step(self):
        if self.event_index < len(self.records[self.index]["events"]):
            self.step(1)
        else:
            self.timer.stop()
            self.play.setText("Autoplay")

    def autoplay(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play.setText("Autoplay")
        else:
            if self.event_index == len(self.records[self.index]["events"]):
                self.event_index = 0
            self.timer.start(500)
            self.play.setText("Pause")

    def add_record(self):
        record = self.records[self.index]
        human = next(player for player in record["players"]
                     if player.get("participated", True) and player.get("kind") == "human")
        if self.controller.import_to_predictor(record, human["seat"]):
            self.add.setText("Adding...")
            self.add.setEnabled(False)

    def import_finished(self, result):
        record = self.records[self.index]
        if record["game_id"] == result["game_id"]:
            self.add.setText("Added" if result["changed"] else "Already in predictor")
        else:
            self.show_prefix()

    def import_failed(self, message):
        self.add.setText("Add to current predictor")
        self.show_prefix()
        self.position.setText("Predictor import failed: " + message)
