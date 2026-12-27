from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QAbstractItemView, QCheckBox, QGridLayout, QHBoxLayout,
                             QHeaderView, QLabel, QMainWindow, QPushButton,
                             QProgressBar, QSpinBox, QSplitter, QTableWidget,
                             QTableWidgetItem, QTextEdit, QVBoxLayout, QWidget)

from .forecast import ForecastPanel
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
        self.importing_game_id = None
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
        sidebar = QVBoxLayout()
        self.hide_predictions = QCheckBox("Hide opponent predictions")
        self.hide_predictions.setVisible(bool(controller.foundation and len(controller.players) == 2))
        sidebar.addWidget(self.hide_predictions)
        self.predictions = QWidget()
        range_panel = QVBoxLayout(self.predictions)
        range_panel.setContentsMargins(0, 0, 0, 0)
        sidebar.addWidget(self.predictions, 1)
        size = self.predictions.sizePolicy()
        size.setRetainSizeWhenHidden(True)
        self.predictions.setSizePolicy(size)
        self.expert_panel = QWidget()
        expert_grid = QGridLayout(self.expert_panel)
        for column, text in enumerate(["Expert", "Weight", "J", "Q", "K"]):
            expert_grid.addWidget(QLabel(f"<b>{text}</b>"), 0, column)
        self.expert_cells = {}
        for row, key in enumerate(["population", "archetype", "personal"], 1):
            cells = [QLabel("-") for _ in range(5)]
            cells[0].setText(key.capitalize())
            for column, cell in enumerate(cells):
                expert_grid.addWidget(cell, row, column)
            self.expert_cells[key] = cells
        range_panel.addWidget(self.expert_panel)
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
        self.range_hover = QLabel("Full range · Hover here or over J / Q / K for replies")
        range_panel.addWidget(self.range_hover)
        self.reasons = QLabel("No target actions yet")
        self.reasons.setWordWrap(True)
        self.reasons.setAlignment(Qt.AlignmentFlag.AlignTop)
        range_panel.addWidget(self.reasons)
        self.evidence_table = QTableWidget(0, 3)
        self.evidence_table.setHorizontalHeaderLabels(
            ["Situation", "Impact %", "What Happened"])
        self.evidence_table.verticalHeader().hide()
        self.evidence_table.setWordWrap(True)
        self.evidence_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.evidence_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.evidence_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.evidence_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.evidence_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch)
        self.evidence_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents)
        self.evidence_table.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeMode.Stretch)
        self.evidence_table.setMinimumHeight(130)
        self.evidence_table.setMaximumHeight(200)
        self.evidence_table.hide()
        range_panel.addWidget(self.evidence_table)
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
        sidebar.addLayout(controls)
        sidebar.addWidget(self.restart_button)
        sidebar.addWidget(self.add_button)
        sidebar.addWidget(self.status)
        right = QWidget()
        right.setLayout(sidebar)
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
        self.forecast = ForecastPanel(self)
        self.hide_predictions.toggled.connect(self.predictions.setHidden)
        self.hide_predictions.toggled.connect(self.forecast.hide)
        self.hide_predictions.setChecked("almm" in controller.bot_kinds)
        self.set_controls(False)
        controller.state_changed.connect(self.update_state)
        controller.hand_finished.connect(self.finished)
        controller.failed.connect(self.show_error)
        controller.range_changed.connect(self.update_range)
        controller.predictor_import_succeeded.connect(self.import_finished)
        controller.predictor_import_failed.connect(self.import_failed)
        available = bool(controller.foundation and len(controller.players) == 2)
        self.expert_panel.setVisible(available)
        self.range_hover.setVisible(available)
        if len(controller.players) == 3 or not controller.foundation:
            for bar in self.range_bars.values():
                bar.hide()
            for label in self.range_labels.values():
                label.hide()
            self.reasons.setText("Range is heads-up only" if len(controller.players) == 3
                                 else "Range unavailable: train and select a foundation.")
        self.setStyleSheet("QMainWindow {background: #f3f1eb;} "
                           "QLabel {color: #202520; background: transparent;} "
                           "QPushButton {padding: 6px;} "
                           "QTextEdit, QTableWidget {background: white; color: #202520;} "
                           "QHeaderView::section {background: white; color: #202520;}")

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
        self.forecast.hide()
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
        from ..range.explain import explain_range
        inference = self.controller.inference
        if inference:
            expert_ranges = inference.expert_ranges()
            names = getattr(inference, "expert_names", {})
            for key, cells in self.expert_cells.items():
                cells[0].setText(names.get(key, key.capitalize()))
                weight = inference.mixture.get(key, 0.0)
                cells[1].setText(f"{weight:.1%}")
                for column, rank in enumerate("JQK", 2):
                    if key in expert_ranges:
                        cells[column].setText(f"{expert_ranges[key][rank]:.1%}")
                    else:
                        cells[column].setText("—")
        for rank, probability in ranges.items():
            self.range_labels[rank].setText(f"{rank}: {probability * 100:.1f}%")
            self.range_bars[rank].setValue(round(probability * 1000))
        explanation = explain_range(inference) if inference and inference.trace else None
        items = explanation["evidence"] if explanation else []
        self.evidence_table.setRowCount(len(items))
        for row, item in enumerate(items):
            values = [item["situation"], f"{item['impact']:.1%}",
                      item["what_happened"]]
            for column, value in enumerate(values):
                self.evidence_table.setItem(row, column, QTableWidgetItem(value))
        self.evidence_table.resizeRowsToContents()
        self.evidence_table.setVisible(bool(items))
        self.reasons.setVisible(not items)
        if not items:
            hands = getattr(self.controller, "range_hand_count", 0)
            message = "No range-changing target actions yet." if inference and inference.trace \
                else "No target actions yet."
            self.reasons.setText(f"Approved target hands: {hands}. {message}")

    def finished(self, record):
        busy = self.controller.predictor_import_busy
        self.new_button.setEnabled(not busy)
        self.restart_button.setEnabled(not busy)
        self.add_button.setEnabled(bool(self.controller.predictor
                                        and record["player_count"] == 2 and not busy))
        for line in result_lines(record):
            self.action_feed.append(line)

    def open_history(self):
        from .history import HistoryWindow
        self.history_window = HistoryWindow(self.controller.log_path,
                                            self.controller)
        self.history_window.show()

    def open_predictor(self):
        if not self.controller.predictor:
            self.show_error("No predictor selected")
            return
        from .predictor import PredictorWindow
        self.predictor_window = PredictorWindow(self.controller.predictor)
        self.predictor_window.show()

    def add_record(self):
        if self.controller.add_to_predictor():
            self.importing_game_id = self.controller.record["game_id"]
            self.add_button.setText("Adding...")
            self.add_button.setEnabled(False)
            self.new_button.setEnabled(False)
            self.restart_button.setEnabled(False)

    def import_finished(self, result):
        if result["game_id"] != self.importing_game_id:
            return
        self.importing_game_id = None
        self.add_button.setText("Added" if result["changed"] else "Already in predictor")
        self.new_button.setEnabled(True)
        self.restart_button.setEnabled(True)
        self.status.setText("Predictor updated; the next hand will use it")

    def import_failed(self, message):
        if not self.importing_game_id:
            return
        self.importing_game_id = None
        self.add_button.setText("Add to predictor")
        self.add_button.setEnabled(True)
        self.new_button.setEnabled(True)
        self.restart_button.setEnabled(True)
        self.show_error("Predictor import failed: " + message)

    def show_error(self, message):
        self.status.setText(message)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        splitter = self.centralWidget()
        if splitter:
            splitter.setSizes([self.width() * 38 // 100, self.width() * 62 // 100])

    def closeEvent(self, event):
        self.controller.close()
        event.accept()
