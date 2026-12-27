from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (QComboBox, QDialog, QHBoxLayout, QLabel,
                             QPushButton, QTreeWidget, QTreeWidgetItem,
                             QVBoxLayout)

from .narration import search_time


def estimate(node, stack):
    if node["value"] is None:
        return f'≤ {node["bound"] - stack:+.3f}'
    return f'{node["value"] - stack:+.3f}'


class DecisionTree(QDialog):
    def __init__(self, trees, index, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("ALMM · Decision explorer")
        self.resize(1100, 660)
        self.setStyleSheet("QDialog {background: #f5f7fa;} QLabel {color: #192d40;}"
                           "QTreeWidget {background: white; alternate-background-color: #edf2f7;"
                           "color: #15283b; selection-background-color: #225d90;"
                           "selection-color: white;}")
        self.trees = trees
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        self.picker = QComboBox()
        for i, root in enumerate(trees, 1):
            street = root["board"] or "Preflop"
            self.picker.addItem(f'{i}    {street}   ·   Pot {root["pot"]}   ·   {root["selected"]}'
                                + search_time(root))
        header.addWidget(self.picker, 1)
        for text, slot in [("Parent", self.up), ("Root", self.reset)]:
            button = QPushButton(text)
            button.clicked.connect(slot)
            header.addWidget(button)
        layout.addLayout(header)
        self.summary = QLabel()
        layout.addWidget(self.summary)
        self.timeline = QLabel()
        self.timeline.setTextFormat(Qt.TextFormat.PlainText)
        self.timeline.setWordWrap(True)
        layout.addWidget(self.timeline)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Move", "Next", "Chance", "EV root", "EV step",
                                   "Pot", "J", "Q", "K", "Descendants"])
        self.tree.setColumnWidth(0, 245)
        self.tree.setColumnWidth(1, 120)
        for col in range(2, 9):
            self.tree.setColumnWidth(col, 83)
        self.tree.setAlternatingRowColors(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setStyleSheet("QTreeWidget::item {height: 28px;}")
        self.tree.itemExpanded.connect(self.expand)
        self.tree.currentItemChanged.connect(self.details)
        layout.addWidget(self.tree)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setMinimumHeight(75)
        layout.addWidget(self.info)
        layout.addWidget(QLabel("★ Best    ·    ● Played prefix    ·    ≤ Pruned    ·    "
                                "Chance after filtering    ·    EV in chips"))
        self.picker.setCurrentIndex(index)
        self.picker.currentIndexChanged.connect(self.reset)
        self.reset()

    def reset(self):
        self.root = self.trees[self.picker.currentIndex()]
        self.tree.clear()
        updates = []
        for event, belief in self.root["timeline"]:
            values = "   ".join(f"{r} {p:.1%}" for r, p in belief.items())
            updates.append(f"{event}   {values}")
        self.timeline.setText(f'ALMM estimate of {self.root["opponent"]} before this decision'
                              + "    ·    " + "    →    ".join(updates))
        item = self.add(self.tree, self.root, self.root)
        item.setExpanded(True)
        self.tree.setCurrentItem(item)
        self.summary.setText(f'Hand {self.root["move"]}    ·    '
                             f'Stack {self.root["stack"]}    ·    '
                             f'Best move  {self.root["selected"]}    ·    '
                             f'EV {estimate(self.root, self.root["stack"])}'
                             + search_time(self.root))

    def add(self, parent, node, previous):
        best = previous.get("selected") == node["move"]
        label = ("★ " if best else "") + node["move"]
        if node.get("played"):
            label = "● " + label
        p = node.get("p")
        columns = [label, node["kind"], "" if p is None else f"{p:.2%}",
                   estimate(node, self.root["stack"]), estimate(node, previous["stack"]),
                   str(node["pot"])] + [f"{p:.1%}" for p in node["ranks"].values()]
        columns.append(f'{node["descendants"]:,}')
        item = QTreeWidgetItem(parent, columns)
        item.node = node
        if best:
            item.setForeground(0, QColor("#16824b"))
        if node.get("children"):
            item.setChildIndicatorPolicy(QTreeWidgetItem.ChildIndicatorPolicy.ShowIndicator)
        return item

    def expand(self, item):
        if not item.childCount():
            for child in item.node["children"]:
                self.add(item, child, item.node)

    def up(self):
        item = self.tree.currentItem()
        if item and item.parent():
            self.tree.setCurrentItem(item.parent())

    def details(self, item):
        if not item:
            return
        node = item.node
        parent = item.parent()
        before = parent.node if parent else node
        changes = "    ".join(f'{r} {before["ranks"][r]:.2%} → {p:.2%}'
                              for r, p in node["ranks"].items())
        note = ""
        if "bound" in node:
            note = "   ·   Pruned by upper bound"
        elif node.get("omitted", 0) > 1e-10:
            note = f'   ·   Removed probability {node["omitted"]:.3%}'
        self.info.setText(f'Step {node["depth"]}    ·    Board {node["board"] or "—"}'
                          f'    ·    Stacks before payout {node["stacks"]}{note}\n'
                          f'Opponent range from ALMM’s perspective    {changes}\n'
                          'EV step uses the parent stack. EV root includes every later payment.')
