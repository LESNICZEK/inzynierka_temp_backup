from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget

from .narration import card_text


class SeatWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.name = QLabel()
        self.name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cards = QLabel()
        self.cards.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.money = QLabel()
        self.money.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 3, 5, 3)
        for label in [self.name, self.cards, self.money]:
            layout.addWidget(label)
        self.setStyleSheet("SeatWidget {background: #f8f6ef; border: 2px solid #aaa; "
                           "border-radius: 8px;} QLabel {border: none; color: #202520;}")

    def update(self, name, card, stack, bet, dealer, actor, folded):
        self.name.setText(("D  " if dealer else "") + name + (" (folded)" if folded else ""))
        self.cards.setText(card_text(card) if card else "[ hidden ]")
        color = "#b4232d" if card and card[1] == "h" else "#171717"
        self.cards.setStyleSheet(f"font-size: 25px; font-weight: bold; color: {color};")
        self.money.setText(f"Stack {stack}   Bet {bet}")
        border = "#f0b429" if actor else "#aaa"
        self.setStyleSheet(f"SeatWidget {{background: #f8f6ef; border: 3px solid {border}; "
                           "border-radius: 8px;} QLabel {border: none; color: #202520;}")


class TableWidget(QWidget):
    def __init__(self, player_count=2):
        super().__init__()
        self.setMinimumSize(360, 390)
        self.seats = [SeatWidget() for _ in range(player_count)]
        for seat in self.seats:
            seat.setParent(self)
        self.center = QLabel(self)
        self.center.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.center.setStyleSheet("color: white; font-size: 18px; font-weight: bold;")

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor("#20734a"))
        painter.setPen(QColor("#155437"))
        painter.drawEllipse(25, 45, max(1, self.width() - 50), max(1, self.height() - 90))

    def resizeEvent(self, event):
        count = len(self.seats)
        width = min(180, max(140, self.width() // 3))
        height = 88
        positions = [(self.width() // 2 - width // 2, self.height() - height - 5)]
        if count >= 2:
            positions.append((self.width() // 2 - width // 2, 5))
        if count == 3:
            positions[1] = (5, 45)
            positions.append((self.width() - width - 5, 45))
        for seat, position in zip(self.seats, positions):
            seat.setGeometry(position[0], position[1], width, height)
        self.center.setGeometry(30, self.height() // 2 - 40, self.width() - 60, 80)

    def show_state(self, state, names, cards):
        for seat, widget in enumerate(self.seats):
            widget.setVisible(seat < len(names))
            if seat >= len(names):
                continue
            card = cards[seat] if seat < len(cards) else None
            widget.update(names[seat], card, state["stacks"][seat],
                          state["street_bets"][seat], seat == state["dealer"],
                          seat == state.get("actor"), state["folded"][seat])
        board = card_text(state["board"]) if state["board"] else "No public card"
        self.center.setText(f"{board}\nPot {state['pot']}")
