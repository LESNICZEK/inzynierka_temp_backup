import random
from pathlib import Path

from PyQt6.QtCore import QObject, QThread, pyqtSignal

from ..game import Game
from ..observations import decision_view, public_state
from ..players import HeuristicPlayer, HumanPlayer
from ..records import append_jsonl
from ..session import play_hand
from ..range.contexts import build_context, legal_range_actions
from ..range.model import RangeInference, event_size
from ..tree_player import TreePlayer


class GameController(QObject):
    state_changed = pyqtSignal(dict)
    hand_finished = pyqtSignal(dict)
    failed = pyqtSignal(str)
    range_changed = pyqtSignal(dict)

    def __init__(self, nicknames, stacks, bot_kinds, log_path, seed=None,
                 foundation=None, predictor=None):
        super().__init__()
        self.nicknames = nicknames
        self.initial_stacks = list(stacks)
        self.stacks = list(stacks)
        self.bot_kinds = bot_kinds
        self.log_path = Path(log_path)
        self.rng = random.Random(seed)
        self.dealer = 0
        self.human = HumanPlayer(nicknames[0])
        self.players = [self.human]
        self.foundation = foundation
        self.predictor = predictor
        self.thread = None
        self.game = None
        self.record = None
        self.pending_contexts = {}
        self.inference = None
        for index, kind in enumerate(bot_kinds[1:], 1):
            if kind == "heuristic":
                self.players.append(HeuristicPlayer(nicknames[index],
                                                    rng=random.Random(self.rng.random())))
            elif kind.startswith("tree:"):
                if len(nicknames) != 2:
                    raise ValueError("Tree players require heads-up play")
                from ..paths import tree_artifact
                self.players.append(TreePlayer(nicknames[index],
                                               tree_artifact(kind.split(":", 1)[1]) / "model.joblib"))
            else:
                raise ValueError(f"Unknown bot kind: {kind}")

    def start(self):
        self.new_hand(reset=False)

    def new_hand(self, reset=False):
        if self.thread and self.thread.isRunning():
            return False
        if reset:
            self.stacks = list(self.initial_stacks)
            self.dealer = 0
        elif self.record:
            self.stacks = self.record["result"]["final_stacks"]
            self.dealer = self._next_dealer()
        if sum(stack >= 1 for stack in self.stacks) < 2 or self.stacks[0] < 1:
            self.failed.emit("Fewer than two seats can continue")
            return False
        if self.dealer not in [seat for seat, stack in enumerate(self.stacks) if stack >= 1]:
            self.dealer = self._next_dealer()
        self.game = Game(self.stacks, dealer=self.dealer, rng=self.rng,
                         names=self.nicknames,
                         player_kinds=["human"] + ["bot"] * (len(self.players) - 1),
                         bot_types=[None] + [kind.split(":", 1)[0]
                                             for kind in self.bot_kinds[1:]])
        self.record = None
        self.pending_contexts = {}
        self.inference = None
        if self.foundation and len(self.players) == 2:
            self.inference = RangeInference(self.foundation, self.game.hole_cards[0])
            self.range_changed.emit(self.inference.range())
        self.human.closed = False
        self.thread = HandThread(self)
        self.thread.start()
        return True

    def _next_dealer(self):
        for offset in range(1, len(self.stacks) + 1):
            seat = (self.dealer + offset) % len(self.stacks)
            if self.stacks[seat] >= 1:
                return seat
        return self.dealer

    def restart(self):
        return self.new_hand(reset=True)

    def publish_decision(self, view):
        if view["seat"] != 0 and self.inference:
            self.pending_contexts[view["game_id"], len(view["events"])] = (
                build_context(view, view["seat"], 0), legal_range_actions(view))
        if view["seat"] == 0:
            self.state_changed.emit({"public": public_state(self.game), "decision": view})
        else:
            self.state_changed.emit({"public": public_state(self.game)})

    def publish_update(self, game):
        if self.inference:
            for event in game.events:
                if event.get("type") == "board_revealed" and self.inference.board != game.board:
                    self.inference.reveal_board(game.board)
                if event.get("type") != "action" or event["player"] == 0:
                    continue
                key = (game.game_id, event["seq"])
                if key not in self.pending_contexts:
                    continue
                context, legal = self.pending_contexts.pop(key)
                self.inference.update(context, event["action"], legal, event_size(event))
            self.range_changed.emit(self.inference.range())
        state = {"public": public_state(game)}
        if not game.complete and game.actor == 0:
            state["decision"] = decision_view(game)
        self.state_changed.emit(state)

    def completed(self, record):
        self.record = record
        self.state_changed.emit({"public": public_state(self.game)})
        self.hand_finished.emit(record)

    def submit(self, action):
        return self.human.submit_action(action)

    def add_to_predictor(self):
        if not self.record or not self.predictor:
            raise ValueError("No completed hand and predictor selected")
        return self.predictor.import_hand(self.record, 0)

    def close(self):
        self.human.close()
        if self.thread:
            self.thread.wait(3000)


class HandThread(QThread):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller

    def run(self):
        try:
            record = play_hand(self.controller.game, self.controller.players,
                               writer=lambda record: append_jsonl(self.controller.log_path, record),
                               on_update=self.controller.publish_update,
                               on_decision=self.controller.publish_decision)
            self.controller.completed(record)
        except Exception as error:
            self.controller.failed.emit(str(error))
