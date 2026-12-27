"""Heads-up Leduc. Only public observations can split a decision node."""

from copy import copy
from time import perf_counter_ns

from .game import DECK, Game, hand_value
from .model_spec import range_size
from .observations import decision_view
from .players import Player
from .range.actions import expert_actions
from .range.contexts import (NON_HISTORY, build_context, legal_range_actions,
                             replay_action)
from .range.live import start_inference
from .range.model import event_size, normalize


class SearchGame(Game):
    """Defer unknown cards. The engine still owns betting and settlement."""

    def _reveal_board(self):
        if self.future_board:
            super()._reveal_board()
        else:
            self.pending = True

    def _showdown(self):
        self.result = {"reason": "showdown"}

    def branch(self):
        game = copy(self)
        for key in ("stacks", "street_bets", "contributed", "folded", "paid_out",
                    "events", "needs_action", "raising_rights", "hole_cards"):
            setattr(game, key, getattr(self, key).copy())
        return game


class State:
    def __init__(self, game, belief, time=0):
        self.game = game
        self.belief = belief  # joint probabilities of (expert, opponent rank)
        self.time = time


def ranks(belief):
    values = dict.fromkeys("JQK", 0.0)
    for (_, rank), probability in belief.items():
        values[rank] += probability
    return values


def move_name(event):
    if event.get("type") == "board_revealed":
        return event["cards"][0][0]
    label = event["action"]
    if "to" in event:
        label += " " + str(event["to"])
    if event.get("all_in"):
        label += " all-in"
    return label


def raise_to(target):
    return {"action": "raise", "target": target}


def round_shove(target, limit):
    # Compare street totals, including chips already committed this street.
    return limit if 10 * target >= 9 * limit else target


def targets(game, depth, exact):
    low = game.min_raise_to(game.actor)
    high = game.max_raise_to(game.actor)
    if exact:
        return range(low, high + 1)

    # A larger bet can only produce a refund. Keep a legal minimum
    # when even that exceeds the opponent's remaining chips.
    effective = max(low, game.max_raise_to(1 - game.actor))
    limit = min(high, effective)
    price = game.current_bet
    pot = game.pot
    choices = set()
    if depth == 0:
        cap = min(effective, high - 1, price + 5 * pot // 2)
        count = 11 if high - low <= 10 else 7
        choices.update(range(low, min(low + count, cap + 1)))
        for ratio in (.2, .3, .5, .75, 1, 1.5, 2, 2.5):
            amount = min(cap, price + round(pot * ratio))
            if amount >= low:
                choices.add(amount)
    elif depth == 1:
        choices.update([low, max(low, price + pot)])
    else:
        ratio = 1 if depth <= 3 else 2 / 3
        choices.add(max(low, price + round(pot * ratio)))
    if depth < 2 and high <= effective:
        choices.add(high)
    choices = {round_shove(amount, limit) for amount in choices}
    if 2 * (limit - price) >= 7 * pot:
        choices.discard(limit)
    return sorted(choices)


def size_groups(context, depth, exact):
    """Keep the original likelihood labels, merge equivalent search moves."""
    current = context["current_bet"]
    high = context["max_raise_to"]
    groups = {}
    for amount in range(context["min_raise_to"], high):
        label = range_size((amount - current) / context["pot"], False)
        groups.setdefault(label, []).append(amount)
    if not exact:
        for amounts in groups.values():
            if depth > 1 or len(amounts) > 4:
                amounts[:] = [amounts[min(len(amounts) // 2, context["pot"])]]
        if depth >= 2 and groups:
            values = [a[0] for a in groups.values()]
            for amounts in groups.values():
                amounts[:] = [values[len(values) // 2]]
    groups[range_size((high - current) / context["pot"], True)] = [high]
    if not exact:
        # The observer just matched or set the current price.
        limit = max(context["min_raise_to"], min(high, current + context["observer_stack"]))
        for amounts in groups.values():
            # Preserve multiplicity: possible_outcomes sums mass per target.
            amounts[:] = [round_shove(a, limit) for a in amounts]
    return groups


class ALMMPlayer(Player):
    def __init__(self, nickname, foundations, opponent, predictor=None,
                 target_data=None, trace=False, exact=False, prune=True, cache=None):
        super().__init__(nickname)
        self.foundations = foundations
        self.opponent = opponent
        self.predictor = predictor
        self.target_data = target_data
        self.trace = trace
        self.exact = exact
        self.prune = prune
        self.cache = cache if cache is not None else {}
        self.trees = []

    def start_hand(self, view):
        if view["player_count"] != 2:
            raise ValueError("ALMM is heads-up only")
        self.seat = view["seat"]
        self.card = view["private_card"]
        self.trees = []
        if self.predictor:
            self.target_data = self.predictor.snapshot(self.opponent)
            self.cache.clear()

    def end_hand(self, view):
        # Mark the observed prefix only. An abstract size can miss the real bet.
        for root in self.trees:
            event = view["events"][root["seq"]]
            if "search_ns" in event:
                root["search_ns"] = event["search_ns"]
            node = root
            for event in view["events"][root["seq"]:]:
                move = move_name(event)
                children = node.get("children", [])
                node = next((child for child in children if child["move"] == move), None)
                if node is None:
                    break
                node["played"] = True

    def initial_state(self, view):
        stacks = [a + b for a, b in zip(view["stacks"], view["contributions"])]
        cards = [c for c in DECK if c not in (self.card, view["board"])]
        holes = [cards[0], cards[0]]
        holes[self.seat] = self.card
        game = SearchGame(stacks, dealer=view["dealer"], hole_cards=holes,
                          board=view["board"] or cards[1])
        game.pending = False
        game.future_board = view["board"]
        inference = start_inference(self.foundations, self.target_data, self.card)
        if self.trace:
            self.timeline = [("Deal", inference.range())]
        for event in view["events"]:
            if event["type"] == "board_revealed":
                inference.reveal_board(event["cards"][0])
                if self.trace:
                    self.timeline.append(("Board " + event["cards"][0], inference.range()))
            if event["type"] != "action":
                continue
            if game.actor != self.seat:
                before = decision_view(game, copy_events=False)
                context = build_context(before, game.actor, self.seat)
                inference.update(context, event["action"], legal_range_actions(before),
                                 event_size(event))
                if self.trace:
                    self.timeline.append((move_name(event), inference.range()))
            replay_action(game, event)
        self.models = inference.models
        raw = getattr(inference, "raw", {"population": inference.weights})
        joint = {}
        for name, weights in raw.items():
            for card, mass in weights.items():
                key = name, card[0]
                joint[key] = joint.get(key, 0) + inference.mixture[name] * mass
        return State(game, normalize({k: p for k, p in joint.items() if p}))

    def possible_decisions(self, state):
        game = state.game
        legal = game.legal_actions()
        if "fold" in legal:
            yield {"action": "fold"}
        yield {"action": "check_call"}
        if "raise" in legal:
            for amount in targets(game, state.time, self.exact):
                yield raise_to(amount)

    def board_outcomes(self, state):
        for rank in "JQK":
            available = 2 - (rank == self.card[0])
            joint = {key: p * (available - (key[1] == rank)) / 4
                     for key, p in state.belief.items() if available > (key[1] == rank)}
            if joint:
                yield rank, sum(joint.values()), normalize(joint)

    def possible_outcomes(self, state):
        game = state.game
        if game.pending:
            yield from self.board_outcomes(state)
            return
        view = decision_view(game, copy_events=False)
        context = build_context(view, game.actor, self.seat)
        legal = legal_range_actions(view)
        groups = {}
        if context["can_raise"]:
            groups = size_groups(context, state.time, self.exact)
        # History and non-history fields determine all Bayesian backoff keys.
        key = (tuple(context[k] for k in NON_HISTORY + ["history_full"]),
               tuple(groups), context["pot_odds"], context["price_band"],
               context["call_price"], context["shove_factor"])
        if len(self.cache) >= 12000:
            self.cache.clear()
        table = self.cache.setdefault(key, {})
        outcomes = {}
        for pair, mass in state.belief.items():
            name, rank = pair
            if pair not in table:
                table[pair] = expert_actions(self.models[name], rank, context,
                                              legal, groups)
            for label, p in table[pair].items():
                amounts = groups.get(label, [label])
                for move in amounts:
                    row = outcomes.setdefault(move, {})
                    row[pair] = row.get(pair, 0) + mass * p / len(amounts)
        for move, joint in outcomes.items():
            if isinstance(move, int):
                action = raise_to(move)
            else:
                action = {"action": "fold" if move == "fold" else "check_call"}
            if sum(joint.values()):
                yield action, sum(joint.values()), normalize(joint)

    def next_state(self, state, move, belief):
        """For fixed u or observed outcome ω, f_x is deterministic and f_t = t + 1."""
        game = state.game.branch()
        if game.pending:
            game.pending = False
            game.future_board = next(c for c in DECK if c[0] == move and c != self.card)
            game._reveal_board()
        else:
            game.apply(move)
        return State(game, belief, state.time + 1)

    def is_goal(self, state):
        return state.game.complete and not state.game.pending

    def is_non_admissible(self, state):
        game = state.game
        return min(game.stacks) < 0 or not state.belief or (
            not game.complete and not game.pending and game.actor is None)

    def quality(self, state):
        game = state.game
        if game.result["reason"] == "fold":
            return game.result["final_stacks"][self.seat]
        # Heads-up: unmatched chips are refunded and a tie is net zero.
        stake = min(game.contributed)
        hero = hand_value(self.card, game.board)
        value = 0
        for rank, p in ranks(state.belief).items():
            if p:
                opponent = hand_value(rank, game.board)
                net = stake if hero > opponent else -stake if hero < opponent else 0
                value += p * (game.starting_stacks[self.seat] + net)
        return value

    def evaluate(self, state, node, threshold=float("-inf")):
        game = state.game
        if self.is_non_admissible(state):
            raise ValueError("Invalid ALMM state")
        if self.is_goal(state):
            kind = game.result["reason"]
            value = self.quality(state)
        elif not game.pending and game.actor == self.seat:
            kind = "MAX"
            value = float("-inf")
            for action in self.possible_decisions(state):
                child = self.next_state(state, action, state.belief)
                branch = self.branch(node, child.game.events[len(game.events)])
                result = self.evaluate(child, branch, value)
                if result is not None and result > value + 1e-10:
                    value = result
                    node["best"] = action
                    node["selected"] = branch["move"]
        else:
            kind = "Board" if game.pending else "Opponent"
            value = self.expectation(state, node, threshold)
        if self.trace:
            node["descendants"] = sum(1 + c["descendants"] for c in node.get("children", []))
            node.update(kind=kind, value=value, pot=game.pot, board=game.board,
                        stacks=list(game.stacks), ranks=ranks(state.belief),
                        depth=state.time, stack=game.stacks[self.seat])
        return value

    def branch(self, node, event, probability=None):
        label = move_name(event)
        branch = {"move": label, "p": probability}
        if self.trace:
            node.setdefault("children", []).append(branch)
        return branch

    def expectation(self, state, node, threshold):
        outcomes = sorted(self.possible_outcomes(state), key=lambda row: -row[1])
        kept = outcomes
        if not self.exact and not state.game.pending:
            # Bound total discarded probability, even with many tiny sizes.
            budget = min(.01, .0005 * 4 ** (state.time - 1))
            while len(kept) > 1 and kept[-1][1] < budget:
                budget -= kept.pop()[1]
        mass = sum(p for _, p, _ in kept)
        if self.trace:
            node["omitted"] = 1 - mass
        total = 0
        remaining = 1
        game = state.game
        # Include the chips already bet but not yet matched by the opponent.
        upper = game.starting_stacks[self.seat] + min(game.starting_stacks)
        for move, p, belief in kept:
            if self.prune and total + remaining * upper < threshold - 1e-10:
                node["bound"] = total + remaining * upper
                return None
            child = self.next_state(state, move, belief)
            event = {"action": move} if game.pending else child.game.events[len(game.events)]
            branch = self.branch(node, event, p / mass)
            total += p / mass * self.evaluate(child, branch)
            remaining -= p / mass
        return total

    def choose_action(self, view):
        root = {"move": self.card, "seq": len(view["events"])}
        state = self.initial_state(view)
        start = perf_counter_ns()
        self.evaluate(state, root)
        self.search_ns = perf_counter_ns() - start
        if self.trace:
            root["timeline"] = self.timeline
            root["opponent"] = self.opponent
            self.trees.append(root)
        return root["best"]
