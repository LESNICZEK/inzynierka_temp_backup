"""Generate controlled short-stack responses without touching live memory."""

from itertools import permutations
from pathlib import Path

from ..game import DECK, Game
from ..paths import tree_artifact
from ..players import HeuristicPlayer, Player
from ..records import compact_json
from ..session import play_hand
from ..tree_player import TreePlayer


class ShortStackProbe(Player):
    def __init__(self, reserve):
        super().__init__("Probe")
        self.reserve = reserve

    def choose_action(self, view):
        if "raise" not in view["legal_actions"] or view["to_call"]:
            return {"action": "check_call"}
        target = view["max_raise_to"]
        if view["street"] == "preflop":
            target -= self.reserve
        return {"action": "raise", "target": target}


class OpenBetProbe(Player):
    """Offer different postflop prices with room to raise."""

    def __init__(self, opening, bet):
        super().__init__("Probe")
        self.opening = opening
        self.bet = bet

    def choose_action(self, view):
        if "raise" not in view["legal_actions"] or view["to_call"]:
            return {"action": "check_call"}
        target = self.opening if view["street"] == "preflop" else self.bet
        return {"action": "raise", "target": min(target, view["max_raise_to"])}


def generate(path, deep=False):
    tree = TreePlayer("DominikOctober", tree_artifact("DominikOctober") / "model.joblib")
    with Path(path).open("x", encoding="utf-8") as output:
        for i, (hero, other, board) in enumerate(permutations(DECK, 3)):
            probes = [(str(n), ShortStackProbe(n)) for n in (1, 5, 12, 24, 32)]
            if deep:
                probes = [(f"{opening}-{bet}", OpenBetProbe(opening, bet))
                          for opening in (5, 10, 20, 40) for bet in (4, 6, 9, 14)]
            for label, probe in probes:
                heuristic = HeuristicPlayer("HeuristicBot", seed=f"{i}-{label}" if deep
                                            else 100 * i + int(label))
                for kind, opponent in [("tree", tree), ("heuristic", heuristic)]:
                    game = Game([91, 91], dealer=1, hole_cards=[hero, other], board=board,
                                names=[probe.nickname, opponent.nickname],
                                bot_types=["probe", kind])
                    game.game_id = f"probe-{kind}-{i}-{label}" if deep else f"reserve-{kind}-{i}-{label}"
                    record = play_hand(game, [probe, opponent])
                    output.write(compact_json(record) + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--deep", action="store_true")
    args = parser.parse_args()
    generate(args.path, args.deep)
