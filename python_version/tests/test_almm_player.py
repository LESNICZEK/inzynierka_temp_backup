from copy import deepcopy

import pytest

from leduc.almm_player import ALMMPlayer, raise_to, ranks, size_groups, targets
from leduc.game import Game
from leduc.observations import decision_view
from leduc.range.actions import forecasts
from leduc.range.contexts import build_context, legal_range_actions
from leduc.range.model import CountModel, RangeInference
from leduc.simulation import run_simulation


def setup(game, model=None, **options):
    view = decision_view(game)
    bot = ALMMPlayer("ALMM", {"population": model or CountModel()}, "Opponent",
                     trace=True, **options)
    bot.start_hand(view)
    return bot, bot.initial_state(view)


def postflop(stack=14, hero="Jh", board="Ks"):
    game = Game([stack, stack], dealer=1, hole_cards=[hero, "Qs"], board=board)
    game.apply(raise_to(2))
    game.apply({"action": "check_call"})
    return game


def test_board_conditioning_and_isolation():
    game = Game([10, 10], dealer=1, hole_cards=["Jh", "Qs"], board="Ks")
    bot, state = setup(game)
    state.belief = {("population", r): p for r, p in zip("JQK", [.2, .3, .5])}
    before = deepcopy(vars(state.game))
    child = bot.next_state(state, {"action": "check_call"}, state.belief)
    pending = bot.next_state(child, {"action": "check_call"}, child.belief)
    boards = {r: (p, ranks(b)) for r, p, b in bot.possible_outcomes(pending)}
    assert pending.time == 2 and pending.game.pending
    assert vars(state.game) == before
    assert [boards[r][0] for r in "JQK"] == pytest.approx([.2, .425, .375])
    assert boards["J"][1] == pytest.approx({"J": 0, "Q": .375, "K": .625})


def test_exact_reply_marginals_match_forecast_and_replay():
    game = postflop(20)
    model = CountModel()
    game.apply(raise_to(5))
    view = decision_view(game)
    context = build_context(view, 1, 0)
    model.add(context, "K", "raise", "medium|false", 10)
    legal = legal_range_actions(view)
    game = postflop(20)
    bot, root = setup(game, model, exact=True)
    state = bot.next_state(root, raise_to(5), root.belief)
    inference = RangeInference(model, "Jh", "Ks")
    predicted = forecasts(inference, context, legal)["Range"]
    outcomes = list(bot.possible_outcomes(state))
    assert sum(p for _, p, _ in outcomes) == pytest.approx(1)
    assert sum(p for a, p, _ in outcomes if a["action"] == "fold") == pytest.approx(
        predicted["fold"])
    replies = {a["target"]: b for a, _, b in outcomes if "target" in a}
    assert sorted(replies) == list(range(10, 18))
    assert ranks(replies[10])["K"] > ranks(root.belief)["K"]
    game.apply(raise_to(5))
    game.apply(raise_to(10))
    assert bot.initial_state(decision_view(game)).belief == pytest.approx(replies[10])
    shove = bot.next_state(state, raise_to(17), replies[17])
    assert not any("target" in a for a in bot.possible_decisions(shove))


def test_root_ev_counts_all_subsequent_payments_only_once():
    game = postflop(30)
    bot, state = setup(game)
    start = game.stacks[0]
    belief = {("population", "K"): 1}
    check = {"action": "check_call"}
    for chain, expected in [([check, check], 0), ([raise_to(5), check], -5),
                            ([raise_to(5), {"action": "fold"}], 6),
                            ([raise_to(5), raise_to(10), raise_to(15), check], -15)]:
        child = state
        for action in chain:
            child = bot.next_state(child, action, belief)
        assert bot.quality(child) - start == expected


def test_hidden_cards_and_future_board_cannot_change_search():
    trees = []
    for opponent, board in [("Ks", "Jh"), ("Qh", "Kh")]:
        game = Game([7, 6], dealer=1, hole_cards=["Js", opponent], board=board)
        bot, _ = setup(game, exact=True)
        bot.choose_action(decision_view(game))
        trees.append(bot.trees[0])
    assert trees[0] == trees[1]


def test_short_all_in_integrates_board_and_refunds():
    game = Game([4, 12], dealer=1, hole_cards=["Jh", "Qs"], board="Ks")
    game.apply(raise_to(3))
    bot, state = setup(game)
    state.belief = {("population", "J"): 1}
    end = bot.next_state(state, {"action": "check_call"}, state.belief)
    assert not bot.is_goal(end)
    # Q wins on Q or K and loses on J. Eight contested chips, eight left.
    assert bot.evaluate(end, {}) == pytest.approx(14)


@pytest.mark.parametrize("stacks", [[5, 6], [8, 8], [9, 6]])
def test_bound_preserves_exhaustive_result(stacks):
    game = Game(stacks, dealer=0, hole_cards=["Kh", "Qs"], board="Js")
    values = []
    for prune in [False, True]:
        bot, state = setup(game, exact=True, prune=prune)
        trace = {}
        values.append((bot.evaluate(state, trace), trace["best"]))
    assert values[0][0] == pytest.approx(values[1][0])
    assert values[0][1] == values[1][1]


def test_exploitation_follows_model_only():
    for reply, card, amount in [("fold", "Jh", 4), ("call", "Kh", 11)]:
        game = postflop(hero=card)
        model = CountModel()
        passive = deepcopy(game)
        passive.apply({"action": "check_call"})
        context = build_context(decision_view(passive), 1, 0)
        for rank in "JQK":
            model.add(context, rank, "check", weight=100000)
        for target in range(4, 12):
            branch = deepcopy(game)
            branch.apply(raise_to(target))
            context = build_context(decision_view(branch), 1, 0)
            for rank in "JQK":
                model.add(context, rank, reply, weight=100000)
        bot, _ = setup(game, model, exact=True)
        action = bot.choose_action(decision_view(game))
        assert action == raise_to(amount)


def test_progressive_width_and_separate_shove():
    game = postflop(80)
    widths = [len(targets(game, depth, False)) for depth in (0, 1, 3, 5)]
    assert widths[0] >= 7 and widths == sorted(widths, reverse=True)
    context = build_context(decision_view(game), 0, 1)
    for depth in (1, 4):
        groups = size_groups(context, depth, False)
        assert groups["extreme|true"] == [77]
        assert 77 not in groups["extreme|false"]
        assert 77 not in groups["very_big|false"]


def test_simulation_rotates_almm_deterministically(tmp_path):
    from test_range_evaluation import make_inputs
    path = make_inputs(tmp_path)
    for opponent in ["heuristic", "tree:DominikOctober"]:
        runs = []
        for workers in [1, 2]:
            run = run_simulation(1, ["almm", opponent], seed=2, workers=workers,
                                 foundation=path, train_hands=4, root=tmp_path,
                                 run_id=f"{opponent}-{workers}")
            # Wall time varies with worker scheduling. Everything else must match.
            for record in run["records"]:
                for event in record["events"]:
                    if event.get("player_name") == "almm":
                        ns = event.pop("search_ns")
                        assert ns > 0
                        assert event.pop("search_seconds") == f"{ns / 1e9:.4f}"
                    else:
                        assert "search_ns" not in event
            runs.append(run["records"])
        assert runs[0] == runs[1]
        assert [r["players"][i]["bot_type"] for i, r in enumerate(runs[0])] == [
            "almm", "almm"]


def test_joint_expert_posterior_matches_live_prediction():
    from leduc.range.live import LiveBlendedInference
    game = postflop(16)
    models = {"population": CountModel(), "Dominik": CountModel()}
    data = {"archetype": "Dominik", "model": CountModel(),
            "weights": {"population": .45, "archetype": .35, "personal": .2}}
    bot = ALMMPlayer("ALMM", models, "Other", target_data=data, exact=True)
    view = decision_view(game)
    bot.start_hand(view)
    root = bot.initial_state(view)
    state = bot.next_state(root, raise_to(4), root.belief)
    view = decision_view(state.game)
    context = build_context(view, 1, 0)
    models["Dominik"].add(context, "K", "raise", "medium|true", 50)
    models["population"].add(context, "Q", "call", weight=50)
    data["model"].add(context, "J", "fold", weight=50)
    live = LiveBlendedInference(models, data, "Jh", "Ks")
    legal = legal_range_actions(view)
    expected = forecasts(live, context, legal)["Range"]
    outcomes = list(bot.possible_outcomes(state))
    for action, p, belief in outcomes:
        if action["action"] == "fold":
            assert p == pytest.approx(expected["fold"])
            assert ranks(belief) == pytest.approx(live.update(context, "fold", legal))
            break
    else:
        pytest.fail("Missing fold")


def test_probe_calibration_is_redacted_frozen_and_reproducible(monkeypatch):
    from leduc.range import probes
    seen = []
    original = probes.responsibilities

    def track(model, observed):
        assert "hole_cards" not in observed["players"][0]
        if not observed["target"]["revealed"]:
            assert observed["target"]["private_card"] is None
        seen.append(observed["target"]["revealed"])
        return original(model, observed)

    monkeypatch.setattr(probes, "responsibilities", track)
    models = {"population": CountModel()}
    first = probes.calibrate(models, "heuristic", {}, 40, 4)
    second = probes.calibrate(models, "heuristic", {}, 40, 4)
    assert set(seen) == {True, False}
    assert first.counts == second.counts
    assert not models["population"].counts


def test_separate_decision_trees_and_real_path():
    game = postflop(14)
    bot, _ = setup(game)
    bot.choose_action(decision_view(game))
    game.apply(raise_to(5))
    game.apply(raise_to(11))
    bot.choose_action(decision_view(game))
    game.apply({"action": "fold"})
    bot.end_hand({"events": game.events})
    first, second = bot.trees
    assert first["stack"] == 11 and second["stack"] == 6
    assert [c["move"] for c in first["children"] if c.get("played")] == ["bet 5"]
    assert [c["move"] for c in second["children"] if c.get("played")] == ["fold"]


def test_impossible_card_never_returns_and_three_seats_are_rejected():
    game = postflop(hero="Kh")
    bot, root = setup(game)
    assert ranks(root.belief)["K"] == 0
    child = bot.next_state(root, raise_to(5), root.belief)
    assert all(ranks(b)["K"] == 0 for _, _, b in bot.possible_outcomes(child))
    with pytest.raises(ValueError, match="heads-up"):
        setup(Game([10, 10, 10]))


def test_cli_probe_match_replays_same_deals(tmp_path):
    import json
    from leduc.cli import main
    from test_range_evaluation import make_inputs
    path = make_inputs(tmp_path)
    output = tmp_path / "almm"
    assert main(["simulate", "--players", "2", "--bots", "heuristic,almm",
                 "--names", "Other,ALMM", "--threads", "1", "--seed", "27",
                 "--spots", "1", "--probe-hands", "15", "--foundation", str(path),
                 "--output-dir", str(output)]) == 0
    config = json.loads((output / "config.json").read_text())
    assert config["probe_hands"] == 15
    a, b = [json.loads(line) for line in (output / "games.jsonl").read_text().splitlines()]
    assert a["players"][0]["hole_cards"] == b["players"][0]["hole_cards"]
    assert a["players"][0]["name"] == b["players"][1]["name"] == "Other"
    assert not (tmp_path / "PREDICTORS_MEMORY").exists()


def test_root_caps_and_short_stack_paths():
    # Pot 2. First seven chip amounts and small-stack shortcuts must obey caps.
    for stack, expected in [(5, [2, 3, 4]), (7, [2, 3, 4, 5, 6]),
                            (8, [2, 3, 4, 5]), (100, [2, 3, 4, 5])]:
        game = Game([stack, stack])
        assert list(targets(game, 0, False)) == expected
    game = Game([99, 101], dealer=1)
    game.apply(raise_to(2))
    game.apply(raise_to(4))
    game.apply({"action": "check_call"})
    game.apply({"action": "check_call"})
    assert list(targets(game, 0, False)) == [4, 5, 6, 7, 8, 9, 10, 15, 20, 25]
    assert targets(game, 3, False) == [10]
    assert targets(game, 4, False) == [7]
    assert targets(game, 9, False) == [7]
    assert 96 in targets(game, 0, True)


def test_raise_caps_use_increment_and_allow_forced_short_shoves():
    for stack in [16, 17, 18]:
        game = Game([100, stack], dealer=1)
        game.apply(raise_to(2))
        options = targets(game, 0, False)
        assert (stack - 1 in options) == (stack == 16)
        assert 12 in options  # price 2 plus 250% of pot 4
        assert targets(game, 4, False) == [5]
    game = Game([100, 4], dealer=1)
    game.apply(raise_to(2))
    assert targets(game, 4, False) == [3]


def test_effective_limit_keeps_legal_minimum_and_exact_mode():
    game = Game([100, 4], dealer=1)
    assert targets(game, 0, False) == [2, 3]
    assert max(targets(game, 0, True)) == 99
    game = Game([100, 2], dealer=1)
    assert targets(game, 0, False) == [2]
    game = Game([100, 9], dealer=0)
    game.apply(raise_to(3))
    assert max(targets(game, 0, False)) == 8
    assert targets(game, 3, False) == [8]


def test_search_clock_excludes_replay_and_ui(monkeypatch):
    from leduc.gui.narration import event_line
    game = postflop()
    bot, _ = setup(game)
    calls = []
    ticks = iter([100, 123456889])
    def clock():
        calls.append("clock")
        return next(ticks)

    monkeypatch.setattr("leduc.almm_player.perf_counter_ns", clock)
    original = bot.initial_state

    def prepare(view):
        calls.append("replay")
        return original(view)

    monkeypatch.setattr(bot, "initial_state", prepare)
    bot.choose_action(decision_view(game))
    assert calls == ["replay", "clock", "clock"]
    assert bot.search_ns == 123456789
    event = {"player_name": "ALMM", "action": "check"}
    assert event_line(event) == "ALMM checks."
    assert event_line(dict(event, search_ns=bot.search_ns)).endswith("0.1235 s")


@pytest.mark.parametrize("stacks", [[8, 8], [5, 9], [9, 5]])
def test_search_showdown_matches_engine_for_every_deal(stacks):
    from itertools import permutations
    from leduc.game import DECK
    for hero, other, board in permutations(DECK, 3):
        game = Game(stacks, dealer=1, hole_cards=[hero, other], board=board)
        bot, state = setup(game)
        belief = {("population", other[0]): 1}
        for action in (raise_to(stacks[0] - 1), {"action": "check_call"}):
            game.apply(action)
            state = bot.next_state(state, action, belief)
        state = bot.next_state(state, board[0], belief)
        assert bot.quality(state) == game.result["final_stacks"][0]


def test_filter_limits_combined_mass(monkeypatch):
    bot, state = setup(postflop(12))
    state.time = 6
    state.game.apply(raise_to(5))
    outcomes = [({"action": "fold"}, .985, state.belief),
                ({"action": "check_call"}, .008, state.belief),
                (raise_to(9), .007, state.belief)]
    monkeypatch.setattr(bot, "possible_outcomes", lambda state: iter(outcomes))
    node = {}
    bot.evaluate(state, node)
    assert node["omitted"] == pytest.approx(.007)
    assert sum(c["p"] for c in node["children"]) == pytest.approx(1)
    assert [c["move"] for c in node["children"]] == ["fold", "call"]


def test_near_shove_uses_effective_street_total_at_every_depth():
    from leduc.almm_player import round_shove
    assert round_shove(89, 100) == 89
    assert round_shove(90, 100) == 100
    # Pot 4, legal minimum 4, raise to 12 leaves only one chip.
    for stacks, dealer in [([100, 14], 1), ([14, 100], 1)]:
        game = Game(stacks, dealer=dealer)
        game.apply(raise_to(2))
        assert 12 in targets(game, 0, True)
        assert 12 not in targets(game, 0, False)
        assert 13 in targets(game, 0, False)
    game = Game([100, 100], dealer=1)
    game.apply(raise_to(2))
    game.apply(raise_to(10))
    game.apply(raise_to(35))
    for depth in (0, 1, 2, 3, 4, 9):
        options = targets(game, depth, False)
        assert all(10 * a < 9 * 99 or a == 99 for a in options)


def test_queen_reraise_merges_probability_and_rank_mass():
    game = Game([91, 109], dealer=1, hole_cards=["Kh", "Qh"], board="Ks")
    for amount in (2, 4, 10):
        game.apply(raise_to(amount))
    bot, root = setup(game)
    state = bot.next_state(root, raise_to(42), root.belief)
    view = decision_view(state.game)
    context = build_context(view, 0, 1)
    assert size_groups(context, 1, False)["big|false"] == [90]
    assert 85 in size_groups(context, 1, True)["big|false"]
    model = bot.models["population"]
    model.add(context, "K", "raise", "big|false", 40)
    model.add(context, "Q", "raise", "big|true", 10)
    replies = list(bot.possible_outcomes(state))
    assert sum(p for _, p, _ in replies) == pytest.approx(1)
    assert sorted(a["target"] for a, _, _ in replies if "target" in a) == [77, 90]
    _, chance, belief = next(row for row in replies if row[0] == raise_to(90))
    for pair, mass in root.belief.items():
        rank = pair[1]
        prob = model.action_distribution(rank, context, legal_range_actions(view))
        sizes = model.size_distribution(rank, context, "raise", size_groups(context, 1, True))
        expected = mass * prob["raise"] * (sizes["big|false"] + sizes["big|true"])
        assert chance * belief[pair] == pytest.approx(expected)
    # A real human can still raise to 85. Replay must preserve that action.
    game.apply(raise_to(42))
    game.apply(raise_to(85))
    actual = bot.initial_state(decision_view(game))
    assert actual.game.current_bet == 85 and actual.game.stacks[0] == 5


def test_final_call_price_accounts_for_refunds_and_cache():
    model = CountModel()
    cache = {}
    chances = []
    for amount in (89, 80, 85):
        game = Game([91, 109], dealer=1, hole_cards=["Kh", "Qh"], board="Js")
        game.apply(raise_to(42))
        game.apply({"action": "check_call"})
        game.apply(raise_to(amount - 42))
        bot, state = setup(game, model, cache=cache)
        child = bot.next_state(state, raise_to(66), state.belief)
        ctx = build_context(decision_view(child.game), 0, 1)
        assert ctx["price_factor"] == pytest.approx(5 * (90 - amount) / 182)
        replies = list(bot.possible_outcomes(child))
        fold = next(p for a, p, _ in replies if a["action"] == "fold")
        chances.append(fold)
        assert sum(p for _, p, _ in replies) == pytest.approx(1)
    assert 0 < chances[0] < .03
    assert chances[0] < chances[2] < chances[1]
