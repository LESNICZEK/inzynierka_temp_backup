from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QGridLayout, QHBoxLayout, QLabel, QMainWindow,
                             QPushButton, QProgressBar, QSpinBox, QSplitter,
                             QTextEdit, QVBoxLayout, QWidget)

from .narration import deal_lines, event_line, result_lines
from .table import TableWidget


class MainWindow(QMainWindow):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.setWindowTitle("Leduc Research")
        self.resize(1000, 650)
        self.table = TableWidget(len(controller.players))
        self.action_feed = QTextEdit()
        self.action_feed.setReadOnly(True)
        self.action_feed.setMaximumHeight(150)
        self.current_game_id = None
        self.event_count = 0
        self.history_button = QPushButton("History")
        self.predictor_button = QPushButton("Predictor memory")
        self.new_button = QPushButton("New hand")
        self.restart_button = QPushButton("Restart")
        self.add_button = QPushButton("Add to predictor")
        self.add_button.setEnabled(False)
        self.new_button.clicked.connect(controller.new_hand)
        self.restart_button.clicked.connect(controller.restart)
        self.add_button.clicked.connect(self.add_record)
        self.history_button.clicked.connect(self.open_history)
        self.predictor_button.clicked.connect(self.open_predictor)
        header = QHBoxLayout()
        for button in [self.history_button, self.predictor_button, self.new_button]:
            header.addWidget(button)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addLayout(header)
        left_layout.addWidget(self.table, 1)
        left_layout.addWidget(self.action_feed)
        self.range_bars = {}
        self.range_labels = {}
        range_panel = QVBoxLayout()
        for rank in "JQK":
            row = QHBoxLayout()
            label = QLabel(f"{rank}: 33.3%")
            bar = QProgressBar()
            bar.setRange(0, 1000)
            row.addWidget(label)
            row.addWidget(bar)
            range_panel.addLayout(row)
            self.range_bars[rank] = bar
            self.range_labels[rank] = label
        self.reasons = QLabel("No target actions yet")
        self.reasons.setWordWrap(True)
        range_panel.addWidget(self.reasons)
        self.status = QLabel("Waiting")
        self.fold_button = QPushButton("Fold")
        self.call_button = QPushButton("Check")
        self.raise_button = QPushButton("Raise to")
        self.raise_input = QSpinBox()
        self.raise_input.setRange(0, 1000000)
        self.min_button = QPushButton("Min")
        self.pot_button = QPushButton("Pot")
        self.all_in_button = QPushButton("All-in")
        self.fold_button.clicked.connect(lambda: self.submit({"action": "fold"}))
        self.call_button.clicked.connect(lambda: self.submit({"action": "check_call"}))
        self.raise_button.clicked.connect(self.raise_action)
        self.min_button.clicked.connect(lambda: self.raise_input.setValue(self.minimum))
        self.pot_button.clicked.connect(self.pot_raise)
        self.all_in_button.clicked.connect(lambda: self.raise_input.setValue(self.maximum))
        controls = QGridLayout()
        controls.addWidget(self.fold_button, 0, 0)
        controls.addWidget(self.call_button, 0, 1)
        controls.addWidget(self.raise_button, 0, 2)
        controls.addWidget(self.raise_input, 1, 0)
        controls.addWidget(self.min_button, 1, 1)
        controls.addWidget(self.pot_button, 1, 2)
        controls.addWidget(self.all_in_button, 1, 3)
        range_panel.addLayout(controls)
        range_panel.addWidget(self.restart_button)
        range_panel.addWidget(self.add_button)
        range_panel.addWidget(self.status)
        self.activity = QTextEdit()
        self.activity.setReadOnly(True)
        self.activity.setMaximumHeight(90)
        range_panel.addWidget(self.activity)
        right = QWidget()
        right.setLayout(range_panel)
        splitter = QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 38)
        splitter.setStretchFactor(1, 62)
        splitter.setSizes([380, 620])
        self.setCentralWidget(splitter)
        self.decision = None
        self.minimum = 0
        self.maximum = 0
        self.set_controls(False)
        controller.state_changed.connect(self.update_state)
        controller.hand_finished.connect(self.finished)
        controller.failed.connect(self.show_error)
        controller.range_changed.connect(self.update_range)
        if len(controller.players) == 3 or not controller.foundation:
            for bar in self.range_bars.values():
                bar.hide()
            for label in self.range_labels.values():
                label.hide()
            self.reasons.setText("Range is heads-up only" if len(controller.players) == 3
                                 else "Range unavailable: train and select a foundation.")
        self.setStyleSheet("QMainWindow {background: #f3f1eb;} QPushButton {padding: 6px;}")

    def submit(self, action):
        self.set_controls(False)
        if not self.controller.submit(action):
            self.set_controls(True)

    def raise_action(self):
        self.submit({"action": "raise", "target": self.raise_input.value()})

    def pot_raise(self):
        target = self.decision["current_bet"] + self.decision["pot"] + self.decision["to_call"]
        self.raise_input.setValue(max(self.minimum, min(self.maximum, target)))

    def set_controls(self, enabled):
        legal = self.decision["legal_actions"] if enabled and self.decision else []
        self.fold_button.setEnabled("fold" in legal)
        self.call_button.setEnabled("check_call" in legal)
        for button in [self.raise_button, self.min_button, self.pot_button, self.all_in_button,
                       self.raise_input]:
            button.setEnabled("raise" in legal)

    def update_state(self, state):
        public = state["public"]
        cards = []
        for seat in range(len(self.controller.nicknames)):
            card = None
            if seat == 0 and self.controller.game:
                card = self.controller.game.hole_cards[seat]
            elif self.controller.record and self.controller.record["result"]["reason"] == "showdown":
                player = self.controller.record["players"][seat]
                if not player["folded"]:
                    card = player["hole_cards"]
            cards.append(card)
        self.table.show_state(public, self.controller.nicknames, cards)
        if public["game_id"] != self.current_game_id:
            self.current_game_id = public["game_id"]
            self.event_count = 0
            self.action_feed.clear()
            deal_record = {"dealer_button": public["dealer"], "events": [],
                           "players": [{"seat": seat, "name": name, "participated": True}
                                       for seat, name in enumerate(self.controller.nicknames)]}
            for line in deal_lines(deal_record):
                self.action_feed.append(line)
        for event in public["events"][self.event_count:]:
            self.action_feed.append(event_line(event))
        self.event_count = len(public["events"])
        self.action_feed.verticalScrollBar().setValue(
            self.action_feed.verticalScrollBar().maximum())
        self.decision = state.get("decision")
        if self.decision:
            self.minimum = self.decision["min_raise_to"] or 0
            self.maximum = self.decision["max_raise_to"] or 0
            self.raise_input.setRange(self.minimum, self.maximum)
            self.raise_input.setValue(self.minimum)
            payable = min(self.decision["to_call"], public["stacks"][0])
            self.call_button.setText(f"Call {payable}" if payable else "Check")
            self.status.setText("Your turn")
        else:
            self.status.setText("Waiting")
        self.set_controls(bool(self.decision))

    def update_range(self, ranges):
        for rank, probability in ranges.items():
            self.range_labels[rank].setText(f"{rank}: {probability * 100:.1f}%")
            self.range_bars[rank].setValue(round(probability * 1000))
        if self.controller.inference and self.controller.inference.trace:
            from ..range.explain import explain_range
            explanation = explain_range(self.controller.inference)
            self.reasons.setText("\n".join(explanation["reasons"]))

    def finished(self, record):
        self.new_button.setEnabled(True)
        self.add_button.setEnabled(bool(self.controller.predictor and record["player_count"] == 2))
        self.activity.append(f"Hand complete: {record['result']['reason']}")
        for line in result_lines(record):
            self.action_feed.append(line)

    def open_history(self):
        from .history import HistoryWindow
        self.history_window = HistoryWindow(self.controller.log_path,
                                            self.controller.predictor)
        self.history_window.show()

    def open_predictor(self):
        if not self.controller.predictor:
            self.show_error("No predictor selected")
            return
        from .predictor import PredictorWindow
        self.predictor_window = PredictorWindow(self.controller.predictor)
        self.predictor_window.show()

    def add_record(self):
        try:
            result = self.controller.add_to_predictor()
            self.add_button.setText("Already in predictor" if not result["changed"] else "Added")
            self.add_button.setEnabled(False)
        except Exception as error:
            self.show_error(str(error))

    def show_error(self, message):
        self.status.setText(message)
        self.activity.append("Error: " + message)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        splitter = self.centralWidget()
        if splitter:
            splitter.setSizes([self.width() * 38 // 100, self.width() * 62 // 100])

    def closeEvent(self, event):
        self.controller.close()
        event.accept()
