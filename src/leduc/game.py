import random
import uuid
from datetime import datetime, timezone

DECK = tuple(rank + suit for rank in "JQK" for suit in "sh")
RULES = {
    "ante": 1,
    "minimum_opening_bet_preflop": 2,
    "minimum_opening_bet_public_card_round": 4,
    "betting_structure": "no_limit",
    "raise_cap": None,
    "minimum_raise_rule": "at least the previous full bet/raise increment",
    "short_all_in_below_minimum_allowed": True,
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def clockwise(seats, dealer):
    return sorted(seats, key=lambda seat: (seat - dealer - 1) % 1000)


def effective_dealer(record, players):
    dealer = record["dealer_button"]
    seats = [player["seat"] for player in players]
    if dealer in seats:
        return dealer
    first = next((event["player"] for event in record["events"]
                  if event.get("type") == "action"), None)
    if first is None:
        return min(seats, key=lambda seat: (dealer - seat) % 1000 or 1000)
    return min(seats, key=lambda seat: (first - seat) % 1000 or 1000)


def hand_value(private, board):
    if private and board and private[0] == board[0]:
        return (1, 0)
    return (0, "JQK".index(private[0]))


class Game:
    def __init__(self, stacks, dealer=0, rng=None, hole_cards=None,
                 board=None, names=None, player_kinds=None, bot_types=None):
        self.starting_stacks = list(stacks)
        self.player_count = len(stacks)
        self.participants = [seat for seat, stack in enumerate(stacks) if stack >= 1]
        if self.player_count not in (2, 3) or len(self.participants) < 2:
            raise ValueError("A hand needs two or three seats and two participants")
        if dealer not in self.participants:
            raise ValueError("Dealer must participate")
        self.dealer = dealer
        self.order = clockwise(self.participants, dealer)
        self.names = list(names or [f"Player {seat}" for seat in range(self.player_count)])
        self.player_kinds = list(player_kinds or ["bot"] * self.player_count)
        self.bot_types = list(bot_types or [None] * self.player_count)
        rng = rng or random.Random()
        deck = list(DECK)
        rng.shuffle(deck)
        self.hole_cards = list(hole_cards or deck[:self.player_count])
        self.future_board = board or deck[self.player_count]
        if len(set(self.hole_cards + [self.future_board])) != self.player_count + 1:
            raise ValueError("Physical cards must be unique")
        if any(card not in DECK for card in self.hole_cards + [self.future_board]):
            raise ValueError("Unknown card")
        self.stacks = [stack - 1 if seat in self.participants else stack
                       for seat, stack in enumerate(self.starting_stacks)]
        self.contributed = [1 if seat in self.participants else 0
                            for seat in range(self.player_count)]
        self.street_bets = [0] * self.player_count
        self.folded = [False] * self.player_count
        self.paid_out = [0] * self.player_count
        self.board = None
        self.street = "preflop"
        self.current_bet = 0
        self.raise_increment = 2
        self.events = []
        self.result = None
        self.game_id = str(uuid.uuid4())
        self.started_at = utc_now()
        self.finished_at = None
        self.needs_action = {seat for seat in self.participants if self.stacks[seat]}
        self.raising_rights = set(self.needs_action)
        self.actor = self._first_actor(self.needs_action)
        if self.actor is None:
            self._reveal_board()
            self._showdown()

    def _first_actor(self, candidates):
        return next((seat for seat in self.order if seat in candidates), None)

    def _next_actor(self, candidates, after):
        index = self.order.index(after)
        rotated = self.order[index + 1:] + self.order[:index + 1]
        return next((seat for seat in rotated if seat in candidates), None)

    @property
    def complete(self):
        return self.result is not None

    @property
    def pot(self):
        return sum(self.contributed)

    def live(self):
        return [seat for seat in self.participants if not self.folded[seat]]

    def wagerers(self):
        return [seat for seat in self.live() if self.stacks[seat] > 0]

    def to_call(self, seat=None):
        seat = self.actor if seat is None else seat
        return max(0, self.current_bet - self.street_bets[seat])

    def legal_actions(self, seat=None):
        seat = self.actor if seat is None else seat
        if self.complete or seat != self.actor:
            return []
        actions = ["check_call"]
        if self.to_call(seat):
            actions.insert(0, "fold")
        if self.can_raise(seat):
            actions.append("raise")
        return actions

    def can_raise(self, seat):
        return (seat in self.raising_rights and len(self.wagerers()) >= 2
                and self.max_raise_to(seat) > self.current_bet)

    def max_raise_to(self, seat):
        return self.street_bets[seat] + self.stacks[seat]

    def min_raise_to(self, seat):
        if not self.can_raise(seat):
            return None
        return min(self.current_bet + self.raise_increment,
                   self.max_raise_to(seat))

    def _round_name(self):
        return "Preflop" if self.street == "preflop" else "Public card"

    def apply(self, action):
        if self.complete:
            raise ValueError("Hand is already complete")
        if not isinstance(action, dict) or action.get("action") not in self.legal_actions():
            raise ValueError("Illegal action or actor")
        seat = self.actor
        kind = action["action"]
        before = self._snapshot()
        pot_before = self.pot
        current_before = self.current_bet
        paid = 0
        full_raise = False
        target = None
        if kind == "fold":
            self.folded[seat] = True
            self.needs_action.discard(seat)
            self.raising_rights.discard(seat)
            logged = "fold"
        elif kind == "check_call":
            paid = min(self.to_call(seat), self.stacks[seat])
            self._pay(seat, paid)
            self.needs_action.discard(seat)
            self.raising_rights.discard(seat)
            logged = "call" if current_before > before["street_bets"][seat] else "check"
        else:
            target = action.get("target")
            if not isinstance(target, int) or isinstance(target, bool):
                raise ValueError("Raise target must be an integer")
            if not self.min_raise_to(seat) <= target <= self.max_raise_to(seat):
                raise ValueError("Raise target is outside legal bounds")
            paid = target - self.street_bets[seat]
            self._pay(seat, paid)
            full_raise = target >= current_before + self.raise_increment
            self.current_bet = max(self.current_bet, target)
            self.needs_action.discard(seat)
            self.raising_rights.discard(seat)
            if full_raise:
                self.raise_increment = target - current_before
                self.needs_action = set(self.wagerers()) - {seat}
                self.raising_rights = set(self.wagerers()) - {seat}
            else:
                for other in self.wagerers():
                    if other != seat and self.street_bets[other] < self.current_bet:
                        self.needs_action.add(other)
            logged = "bet" if current_before == 0 else "raise"
        event = {
            "seq": len(self.events), "type": "action", "round": self._round_name(),
            "street": self.street, "player": seat, "player_name": self.names[seat],
            "action": logged, "paid": paid, "pot_before": pot_before,
            "pot_after": self.pot, "current_bet_before": current_before,
            "to_call": max(0, current_before - before["street_bets"][seat]),
            "full_raise": full_raise, "all_in": self.stacks[seat] == 0 and paid > 0,
            "stacks_before": before["stacks"], "stacks_after": list(self.stacks),
            "bets_before": before["street_bets"], "bets_after": list(self.street_bets),
        }
        if target is not None:
            event["to"] = target
        self.events.append(event)
        self._advance(seat)

    def _pay(self, seat, amount):
        if amount < 0 or amount > self.stacks[seat]:
            raise ValueError("Payment exceeds stack")
        self.stacks[seat] -= amount
        self.street_bets[seat] += amount
        self.contributed[seat] += amount

    def _snapshot(self):
        return {"stacks": list(self.stacks), "street_bets": list(self.street_bets),
                "pot": self.pot}

    def _advance(self, previous_actor):
        if len(self.live()) == 1:
            self._settle(self.live()[0])
            return
        if self.needs_action:
            self.actor = self._next_actor(self.needs_action, previous_actor)
            if self.actor is None:
                raise RuntimeError("No legal next actor")
            return
        self.actor = None
        if self.street == "preflop":
            self._reveal_board()
            if len(self.wagerers()) < 2:
                self._showdown()
                return
            self.street = "postflop"
            self.street_bets = [0] * self.player_count
            self.current_bet = 0
            self.raise_increment = 4
            self.needs_action = set(self.wagerers())
            self.raising_rights = set(self.wagerers())
            self.actor = self._first_actor(self.needs_action)
        else:
            self._showdown()

    def _reveal_board(self):
        if self.board is None:
            self.board = self.future_board
            self.events.append({"seq": len(self.events), "type": "board_revealed",
                                "round": "Public card", "cards": [self.board]})

    def _settle(self, winner):
        previous = 0
        settlements = []
        levels = sorted({amount for amount in self.contributed if amount > 0})
        for level in levels:
            contributors = [seat for seat in self.participants
                            if self.contributed[seat] >= level]
            amount = (level - previous) * len(contributors)
            entry = {"level": level, "amount": amount,
                     "contributors": contributors, "eligible_seats": [winner],
                     "winner_seats": [], "odd_chip_recipients": []}
            if len(contributors) == 1:
                entry["kind"] = "refund"
            else:
                entry["kind"] = "main_pot" if previous == 0 else "side_pot"
                entry["winner_seats"] = [winner]
            self.paid_out[contributors[0] if len(contributors) == 1 else winner] += amount
            settlements.append(entry)
            previous = level
        self.result = self._make_result("fold", [winner], settlements)

    def _showdown(self):
        values = {seat: hand_value(self.hole_cards[seat], self.board)
                  for seat in self.live()}
        levels = sorted({amount for amount in self.contributed if amount > 0})
        previous = 0
        settlements = []
        winners = set()
        for level in levels:
            contributors = [seat for seat in self.participants
                            if self.contributed[seat] >= level]
            eligible = [seat for seat in contributors if not self.folded[seat]]
            amount = (level - previous) * len(contributors)
            entry = {"level": level, "amount": amount,
                     "contributors": contributors, "eligible_seats": eligible,
                     "winner_seats": [], "odd_chip_recipients": []}
            if len(contributors) == 1:
                entry["kind"] = "refund"
                recipients = contributors
            else:
                entry["kind"] = "main_pot" if previous == 0 else "side_pot"
                best = max(values[seat] for seat in eligible)
                recipients = [seat for seat in eligible if values[seat] == best]
                entry["winner_seats"] = recipients
                winners.update(recipients)
            share, odd = divmod(amount, len(recipients))
            for seat in recipients:
                self.paid_out[seat] += share
            odd_order = [seat for seat in self.order if seat in recipients]
            for seat in odd_order[:odd]:
                self.paid_out[seat] += 1
                entry["odd_chip_recipients"].append(seat)
            settlements.append(entry)
            previous = level
        self.result = self._make_result("showdown", sorted(winners), settlements)

    def _make_result(self, reason, winners, settlements):
        self.finished_at = utc_now()
        return {"pot": self.pot, "reason": reason, "winner_seats": winners,
                "winner_names": [self.names[seat] for seat in winners],
                "final_stacks": [self.stacks[seat] + self.paid_out[seat]
                                 for seat in range(self.player_count)],
                "payoffs": [self.paid_out[seat] - self.contributed[seat]
                            for seat in range(self.player_count)],
                "settlements": settlements}

    def server_record(self):
        if not self.complete:
            raise ValueError("Cannot serialize an unfinished hand")
        players = []
        for seat in range(self.player_count):
            players.append({
                "seat": seat, "name": self.names[seat], "kind": self.player_kinds[seat],
                "bot_type": self.bot_types[seat], "participated": seat in self.participants,
                "starting_stack": self.starting_stacks[seat],
                "final_stack": self.result["final_stacks"][seat],
                "net": self.result["payoffs"][seat], "hole_cards": self.hole_cards[seat],
                "folded": self.folded[seat], "contributed": self.contributed[seat],
                "paid_out": self.paid_out[seat],
            })
        return {"schema": "leduc-gui/2", "game_id": self.game_id,
                "started_at": self.started_at, "finished_at": self.finished_at,
                "variant": "leduc_holdem", "engine": {"name": "LeducHand", "version": "2.0"},
                "rules": dict(RULES), "dealer_button": self.dealer,
                "player_count": len(self.participants), "players": players, "board": self.board,
                "events": list(self.events), "result": dict(self.result)}
