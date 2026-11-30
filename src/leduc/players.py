import queue
import random
import threading
from copy import deepcopy


class Player:
    def __init__(self, nickname):
        self.nickname = nickname

    def start_hand(self, view):
        self.hand_view = deepcopy(view)

    def choose_action(self, view):
        raise NotImplementedError

    def end_hand(self, view):
        pass


class PlayerCancelled(Exception):
    pass


class HumanPlayer(Player):
    def __init__(self, nickname):
        super().__init__(nickname)
        self.actions = queue.Queue()
        self.lock = threading.Lock()
        self.generation = 0
        self.awaiting = False
        self.closed = False

    def start_hand(self, view):
        super().start_hand(view)
        with self.lock:
            self.generation += 1
            self.awaiting = False
        while not self.actions.empty():
            try:
                self.actions.get_nowait()
            except queue.Empty:
                break

    def choose_action(self, view):
        with self.lock:
            if self.closed:
                raise PlayerCancelled("Human session was closed")
            self.awaiting = True
        while True:
            item = self.actions.get()
            if item is None:
                raise PlayerCancelled("Human session was closed")
            submitted_generation, action = item
            with self.lock:
                valid = submitted_generation == self.generation and not self.closed
                if valid:
                    self.awaiting = False
            if valid:
                return deepcopy(action)

    def submit_action(self, action, generation=None):
        with self.lock:
            generation = self.generation if generation is None else generation
            if generation != self.generation or not self.awaiting or self.closed:
                return False
            self.awaiting = False
            self.actions.put((generation, deepcopy(action)))
            return True

    def close(self):
        with self.lock:
            self.closed = True
            self.awaiting = False
        self.actions.put(None)


class HeuristicPlayer(Player):
    def __init__(self, nickname, seed=None, rng=None):
        super().__init__(nickname)
        self.rng = rng or random.Random(seed)
        self.aggression = 0.5
        self.calliness = 0.5

    def start_hand(self, view):
        super().start_hand(view)
        aggressive = self.rng.random() < 0.5
        caller = self.rng.random() < 0.5
        self.aggression = self.rng.uniform(0.55, 0.88) if aggressive else self.rng.uniform(0.15, 0.47)
        self.calliness = self.rng.uniform(0.55, 0.88) if caller else self.rng.uniform(0.15, 0.47)

    def _continue(self):
        return {"action": "check_call"}

    def _raise(self, view, fraction=None):
        if "raise" not in view["legal_actions"]:
            return self._continue()
        low = view["min_raise_to"]
        high = view["max_raise_to"]
        fraction = fraction or self.rng.uniform(0.35, 1.15) * (0.7 + self.aggression)
        target = view["current_bet"] + round(view["pot"] * fraction)
        target = max(low, min(high, target))
        if self.rng.random() < self.aggression * 0.08:
            target = high
        return {"action": "raise", "target": target}

    def choose_action(self, view):
        rank = view["private_card"][0]
        pair = view["board"] and rank == view["board"][0]
        facing = view["to_call"] > 0
        price = view["to_call"] / max(1, view["pot"] + view["to_call"])
        if pair:
            if facing and "raise" in view["legal_actions"]:
                return self._raise(view, self.rng.uniform(0.65, 1.4))
            if not facing and self.rng.random() < 0.55 + self.aggression * 0.4:
                return self._raise(view)
            return self._continue()
        if view["street"] == "preflop" and rank == "K" and facing:
            if self.rng.random() < self.aggression * 0.65:
                return self._raise(view)
            return self._continue()
        if facing:
            threshold = {"J": 0.15, "Q": 0.34, "K": 0.62}[rank]
            threshold += self.calliness * 0.35
            if self.rng.random() < max(0.03, threshold - price):
                return self._continue()
            if rank in "QK" and self.rng.random() < self.aggression * 0.12:
                return self._raise(view)
            return {"action": "fold"}
        open_chance = {"J": 0.055, "Q": 0.34, "K": 0.66}[rank]
        if self.rng.random() < open_chance + (self.aggression - 0.5) * 0.35:
            return self._raise(view)
        return self._continue()
