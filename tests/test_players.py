import random
import threading

import pytest

from leduc.game import Game
from leduc.observations import decision_view
from leduc.players import HeuristicPlayer, HumanPlayer, Player, PlayerCancelled
from leduc.session import play_hand
from leduc.tree_player import TreePlayer


class CheckingPlayer(Player):
    def choose_action(self, view):
        return {"action": "check_call"}


def two_players(first=None, second=None):
    return [first or CheckingPlayer("A"), second or CheckingPlayer("B")]


def test_scripted_players_complete_session_and_observation_is_safe():
    game = Game([20, 20], dealer=0, rng=random.Random(2))
    view = decision_view(game)
    opponent_card = game.hole_cards[1 - game.actor]
    assert opponent_card not in str(view)
    assert "future_board" not in view
    view["events"].append({"bad": True})
    view["stacks"][0] = -500
    record = play_hand(game, two_players())
    assert game.complete
    assert not any("bad" in event for event in record["events"])
    assert sum(record["result"]["payoffs"]) == 0


def test_human_queue_runs_same_loop_and_rejects_duplicate():
    human = HumanPlayer("Human")
    game = Game([20, 20], dealer=0, rng=random.Random(3))
    players = two_players(human, CheckingPlayer("Bot"))
    thread = threading.Thread(target=play_hand, args=(game, players))
    thread.start()
    while not human.awaiting:
        pass
    assert human.submit_action({"action": "check_call"})
    assert not human.submit_action({"action": "check_call"})
    while thread.is_alive():
        if human.awaiting:
            human.submit_action({"action": "check_call"})
        thread.join(0.01)
    assert game.complete


def test_close_wakes_blocked_human():
    human = HumanPlayer("Human")
    game = Game([20, 20], rng=random.Random(1))
    human.start_hand({"game_id": game.game_id})
    errors = []
    def choose():
        try:
            human.choose_action(decision_view(game))
        except PlayerCancelled as error:
            errors.append(str(error))
    thread = threading.Thread(target=choose)
    thread.start()
    human.close()
    thread.join(1)
    assert not thread.is_alive()
    assert errors


def test_stale_generation_is_rejected():
    human = HumanPlayer("A")
    human.start_hand({"game_id": "one"})
    old = human.generation
    human.start_hand({"game_id": "two"})
    assert not human.submit_action({"action": "fold"}, old)


def test_heuristic_is_seeded_and_legal_over_many_hands():
    for seed in range(30):
        game = Game([30, 40], dealer=seed % 2, rng=random.Random(seed))
        players = [HeuristicPlayer("A", seed=seed),
                   HeuristicPlayer("B", seed=seed + 1)]
        record = play_hand(game, players)
        assert sum(record["result"]["payoffs"]) == 0
        assert min(record["result"]["final_stacks"]) >= 0
    one = HeuristicPlayer("A", seed=44)
    two = HeuristicPlayer("A", seed=44)
    view = {"game_id": "x"}
    one.start_hand(view)
    two.start_hand(view)
    assert (one.aggression, one.calliness) == (two.aggression, two.calliness)


def test_player_exception_is_not_hidden():
    class Broken(Player):
        def choose_action(self, view):
            raise RuntimeError("broken")
    with pytest.raises(RuntimeError, match="broken"):
        play_hand(Game([20, 20], rng=random.Random(1)), two_players(Broken("A")))


def test_tree_rejects_three_players_and_missing_artifact(tmp_path):
    with pytest.raises(ValueError, match="heads-up"):
        TreePlayer("Tree", tmp_path / "model.joblib", 3)
    with pytest.raises(FileNotFoundError):
        TreePlayer("Tree", tmp_path / "model.joblib", 2)


def test_tree_picks_bucket_before_all_in_and_keeps_shallow_shove():
    from leduc.tree_player import sizing_target

    view = {"current_bet": 0, "pot": 6, "min_raise_to": 4, "max_raise_to": 90}
    sizes = {"big|false": 1.0, "very_big|false": 1.5, "very_big|true": 15}
    classes = list(sizes)
    assert sizing_target(view, classes, [0.4, 0.25, 0.35], sizes) == 9
    assert sizing_target(view, ["very_big|true"], [1], {"very_big|true": 15}) == 12
    view["max_raise_to"] = 11
    assert sizing_target(view, classes, [0.4, 0.25, 0.35], sizes) == 11
    assert sizing_target(view, classes, [0.4, 0.35, 0.25], sizes) == 9


def test_heuristic_does_not_randomly_shove_deep_and_short_all_in_is_legal(monkeypatch):
    player = HeuristicPlayer("A", seed=1)
    monkeypatch.setattr(player.rng, "random", lambda: 0.0)
    game = Game([100, 100], dealer=1)
    assert player._raise(decision_view(game), 1.0)["target"] == 2
    game = Game([2, 100], dealer=1)
    game.apply(player._raise(decision_view(game), 1.0))
    assert game.events[-1]["all_in"]
    assert not game.events[-1]["full_raise"]
    assert game.legal_actions() == ["fold", "check_call"]


def test_shove_rights_depend_on_remaining_wagerers():
    from leduc.model_spec import bot_raise_to

    for stacks in [[5, 50], [5, 50, 50]]:
        game = Game(stacks, dealer=len(stacks) - 1)
        target = bot_raise_to(decision_view(game), 1.2, True)
        assert target == 4
        game.apply({"action": "raise", "target": target})
        assert game.events[-1]["all_in"]
        assert ("raise" in game.legal_actions()) == (len(stacks) == 3)
