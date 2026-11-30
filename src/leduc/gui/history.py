import json

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (QHBoxLayout, QLabel, QListWidget, QPushButton,
                             QTextEdit, QVBoxLayout, QWidget)

from ..records import read_jsonl


class HistoryWindow(QWidget):
    def __init__(self, log_path, predictor=None):
        super().__init__()
        self.setWindowTitle("Full server history")
        self.records, self.issues = read_jsonl(log_path)
        self.records.reverse()
        self.predictor = predictor
        self.index = 0
        self.event_index = 0
        self.list = QListWidget()
        for record in self.records:
            self.list.addItem(record["game_id"])
        self.details = QTextEdit()
        self.details.setReadOnly(True)
        self.previous = QPushButton("Previous")
        self.next = QPushButton("Next")
        self.play = QPushButton("Autoplay")
        self.add = QPushButton("Add to current predictor")
        self.previous.clicked.connect(lambda: self.step(-1))
        self.next.clicked.connect(lambda: self.step(1))
        self.play.clicked.connect(self.autoplay)
        self.add.clicked.connect(self.add_record)
        self.list.currentRowChanged.connect(self.select)
        buttons = QHBoxLayout()
        for button in [self.previous, self.next, self.play, self.add]:
            buttons.addWidget(button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.list)
        layout.addWidget(self.details)
        layout.addLayout(buttons)
        self.timer = QTimer(self)
        self.timer.timeout.connect(lambda: self.step(1))
        if self.records:
            self.list.setCurrentRow(0)

    def select(self, index):
        self.index = index
        self.event_index = 0
        self.show_prefix()

    def show_prefix(self):
        if not self.records:
            self.add.setEnabled(False)
            return
        record = self.records[self.index]
        prefix = dict(record)
        prefix["events"] = record["events"][:self.event_index]
        self.details.setPlainText(json.dumps(prefix, indent=2))
        humans = [player for player in record["players"]
                  if player.get("participated", True) and player.get("kind") == "human"]
        self.add.setEnabled(bool(self.predictor and record["player_count"] == 2
                                 and len(humans) == 1))

    def step(self, amount):
        if self.records:
            self.event_index = max(0, min(len(self.records[self.index]["events"]),
                                          self.event_index + amount))
            self.show_prefix()

    def autoplay(self):
        if self.timer.isActive():
            self.timer.stop()
        else:
            self.timer.start(400)

    def add_record(self):
        record = self.records[self.index]
        human = next(player for player in record["players"]
                     if player.get("participated", True) and player.get("kind") == "human")
        result = self.predictor.import_hand(record, human["seat"])
        self.add.setText("Added" if result["changed"] else "Already in predictor")
        self.add.setEnabled(False)
