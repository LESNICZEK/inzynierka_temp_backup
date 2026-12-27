from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtWidgets import QFrame, QGridLayout, QLabel

from ..model_spec import RANGE_SIZE_BUCKETS, RANGE_SIZE_EDGES
from ..range.actions import preview_rows


def action_label(event):
    if event["action"] == "check":
        return "Check"
    label = f'{event["action"].title()} to {event["to"]}'
    suffix = " · All-in" if event["all_in"] else ""
    ratio = (event["to"] - event["current_bet_before"]) / event["pot_before"]
    return f"{label} · {ratio:.0%}{suffix}"


def reply_headers():
    edges = [f"{edge:.0%}" for edge in RANGE_SIZE_EDGES]
    sizes = [f"<{edges[0]}"]
    sizes += [f"{a}–{b}" for a, b in zip(edges, edges[1:])]
    sizes.append(f"≥{edges[-1]}")
    headers = {"check": "Check", "fold": "Fold", "call": "Call"}
    for key, size in zip(RANGE_SIZE_BUCKETS, sizes):
        headers[key] = "Bet / raise\n" + size
    return headers


class ForecastPanel(QFrame):
    def __init__(self, window):
        super().__init__(window)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setStyleSheet("ForecastPanel {background: white; border: 1px solid #91aaa2;"
                           "border-radius: 8px;} QLabel {font-size: 13px; padding: 3px 8px;}")
        self.grid = QGridLayout(self)
        self.grid.setSpacing(0)
        self.sources = {window.range_hover: "Range"}
        for rank in "JQK":
            self.sources[window.range_labels[rank]] = rank
            self.sources[window.range_bars[rank]] = rank
        for widget in self.sources:
            widget.installEventFilter(self)
        self.hide()

    def eventFilter(self, source, event):
        if event.type() == QEvent.Type.Leave:
            self.hide()
        elif event.type() == QEvent.Type.Enter:
            window = self.parentWidget()
            inference = window.controller.inference
            if inference and window.call_button.isEnabled():
                rows = preview_rows(window.decision, inference, window.raise_input.value())
                self.display(source, rows)
        return False

    def cell(self, row, column, text, style="", span=1):
        label = QLabel(text)
        label.setTextFormat(Qt.TextFormat.PlainText)
        if column:
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if row > 0 and (column or span == 1):
            style += "border-right: 1px solid #879e96; border-bottom: 1px solid #879e96;"
            if column == 0:
                style += "border-left: 1px solid #879e96;"
        label.setStyleSheet(style)
        self.grid.addWidget(label, row, column, 1, span)

    def display(self, source, rows):
        while self.grid.count():
            old = self.grid.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        if not rows:
            self.hide()
            return
        rank = self.sources[source]
        if rank not in rows[0][1]:
            self.cell(0, 0, f"{rank} is blocked by your card and the board.")
        else:
            self.fill_table(rank, rows)
        self.adjustSize()
        window = self.parentWidget()
        bottom = source.mapTo(window, source.rect().bottomLeft()).y()
        self.move(max(0, window.width() - self.width() - 10),
                  min(bottom + 6, window.height() - self.height() - 6))
        self.raise_()
        self.show()

    def fill_table(self, rank, rows):
        keys = {key for _, forecasts in rows for key in forecasts[rank]}
        columns = [(key, title) for key, title in reply_headers().items() if key in keys]
        width = len(columns) + 1
        hand = "Full range" if rank == "Range" else rank
        self.cell(0, 0, f"Opponent replies · {hand}",
                  "font-size: 16px; font-weight: bold; color: #155437;", width)
        header = "background: #174e40; color: white; font-weight: bold;"
        self.cell(1, 0, "Your action", header)
        for column, (_, title) in enumerate(columns, 1):
            self.cell(1, column, title, header)
        row = 2
        if "check" not in keys and not self.parentWidget().decision["to_call"]:
            self.cell(row, 0, "Check", "font-weight: bold;")
            self.cell(row, 1, "Ends the round · no reply", "color: #526461;", width - 1)
            row += 1
        for event, forecasts in rows:
            chances = forecasts[rank]
            best = max(chances.values())
            stripe = "background: #edf3f1;" if row % 2 else "background: #fafbf9;"
            self.cell(row, 0, action_label(event), stripe + "font-weight: bold;")
            for column, (key, _) in enumerate(columns, 1):
                value = chances.get(key)
                style = stripe
                if value == best:
                    style = "background: #c6efdc; color: #104c36; font-weight: bold;"
                self.cell(row, column, "—" if value is None else f"{value:.1%}", style)
            row += 1
        self.cell(row, 0, "Size = increase as % of pot    ·    — unavailable    ·    "
                  "Green = most likely reply", "color: #405c53; font-size: 12px;", width)
