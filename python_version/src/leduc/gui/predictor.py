import json

from PyQt6.QtWidgets import QListWidget, QTextEdit, QVBoxLayout, QWidget


class PredictorWindow(QWidget):
    def __init__(self, memory):
        super().__init__()
        self.setWindowTitle("Predictor observer memory")
        self.setStyleSheet("QWidget {background: #f3f1eb; color: #202520;} "
                           "QTextEdit, QListWidget {background: white; color: #202520;}")
        self.memory = memory
        self.list = QListWidget()
        self.details = QTextEdit()
        self.details.setReadOnly(True)
        layout = QVBoxLayout(self)
        layout.addWidget(self.list)
        layout.addWidget(self.details)
        self.records = memory.records()
        for record in self.records:
            self.list.addItem(record["game_id"])
        self.list.currentRowChanged.connect(self.show_record)
        if memory.stats_path.exists():
            self.details.setPlainText(memory.stats_path.read_text(encoding="utf-8"))
        if self.records:
            self.list.setCurrentRow(0)

    def show_record(self, index):
        self.details.setPlainText(json.dumps(self.records[index], indent=2))
