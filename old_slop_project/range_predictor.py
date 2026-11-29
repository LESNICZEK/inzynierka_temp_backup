#!/usr/bin/env python3
"""Interpretable, rank-only Leduc opponent action-frequency model.

This module is intentionally standalone: it reads only the hand-history
``games.jsonl`` format and does not import or alter the GUI.  Its estimates
answer P(observed action | rank, visible decision context), independently
for J/Q/K.  They are not normalized across ranks.  An optional
availability-weighted range score also accounts for the remaining physical
copies of each rank after removing the hero's and board's cards.

Examples:
  python range_predictor.py --log games.jsonl --summary
  python range_predictor.py --log games.jsonl --evaluate
  python range_predictor.py --log games.jsonl --predict --game-id HAND_ID \
      --event-seq 12

Only standard-library Python is required.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

RANKS = ("J", "Q", "K")
SUITS = ("s", "h")
SOURCE_PLAYER_KINDS = {"human", "bot"}
DEFAULT_MIN_PERSONAL_HANDS = 50
SIZE_BUCKETS = ("very small", "small", "medium", "big", "very big")


def size_bucket(fraction: float) -> str:
    """Map a numeric bet/pot ratio into the user's five explanatory bands."""
    if not math.isfinite(fraction) or fraction < 0:
        raise ValueError("bet/pot fraction must be a finite, nonnegative number")
    if fraction < 0.25:
        return "very small"
    if fraction < 0.58:  # nearest named target: 50% rather than 66%
        return "small"
    if fraction < 0.755:  # midpoint between 66% and 85%
        return "medium"
    if fraction < 0.975:  # midpoint between 85% and 110%
        return "big"
    return "very big"


def size_bucket_detail(bucket: str) -> str:
    references = {
        "very small": "under 25% of the pot",
        "small": "around 50% of the pot",
        "medium": "around 66% of the pot",
        "big": "around 85% of the pot",
        "very big": "around 110% of the pot",
    }
    return f"{bucket} ({references[bucket]})"


def parse_card(code: object) -> tuple[str, str] | None:
    if not isinstance(code, str) or len(code.strip()) < 2:
        return None
    text = code.strip()
    rank, suit = text[0].upper(), text[1].lower()
    return (rank, suit) if rank in RANKS and suit in SUITS else None


def action_label(event: dict, actor_stack: int | None = None) -> str:
    action = str(event.get("action", "")).strip().lower()
    if action in ("check", "check_call"):
        return "check"
    if action == "call":
        return "call"
    if action == "fold":
        return "fold"
    if action in ("bet", "raise"):
        paid = max(0, int(event.get("paid", 0) or 0))
        is_all_in = bool(event.get("all_in")) or (
            actor_stack is not None and paid >= actor_stack and actor_stack > 0
        )
        if is_all_in:
            return "all_in"
        return "bet" if action == "bet" else "raise"
    return "unknown"


def _position(seat: int, participants: list[int], dealer: int, street: str) -> str:
    if len(participants) <= 1:
        return "only"
    ordered = ([dealer] + [s for s in participants if s != dealer]
               if street == "preflop" else
               [s for s in participants if s != dealer] + ([dealer] if dealer in participants else []))
    try:
        idx = ordered.index(seat)
    except ValueError:
        return "unknown"
    return "first" if idx == 0 else "last"


def _history_context(history: list[dict]) -> dict[str, str]:
    # Keep exact action records for explanations, but do not make every exact
    # chip amount its own predictive class. Prior bet sizes share the same five
    # pot-relative bands used for the current action.
    display = [json.dumps(step, sort_keys=True, separators=(",", ":"))
               for step in history]
    comparable = []
    for step in history:
        item = {key: step.get(key) for key in ("street", "actor", "action")}
        fraction = step.get("paid_over_pot")
        if (fraction is not None
                and str(step.get("action", "")).lower() in ("bet", "raise", "all_in")):
            item["size_band"] = size_bucket(float(fraction))
        comparable.append(json.dumps(item, sort_keys=True, separators=(",", ":")))
    return {
        "history_all": json.dumps(comparable, separators=(",", ":")),
        "history_last_3": json.dumps(comparable[-3:], separators=(",", ":")),
        "history_last_2": json.dumps(comparable[-2:], separators=(",", ":")),
        "history_last_1": json.dumps(comparable[-1:], separators=(",", ":")),
        "history_display_all": json.dumps(display, separators=(",", ":")),
    }


def _normalize_history(history: list[dict]) -> list[dict]:
    """Keep every prior action and its exact numeric sizing/pot context."""
    normalized = []
    for index, step in enumerate(history):
        if not isinstance(step, dict):
            raise ValueError(f"history action {index} must be a JSON object")
        street = str(step.get("street", "")).lower()
        if street not in ("preflop", "postflop"):
            raise ValueError(f"history action {index} has invalid street")
        actor = str(step.get("actor", "")).lower()
        if actor not in ("self", "opponent"):
            raise ValueError(f"history action {index} actor must be self or opponent")
        pot = max(1, int(step.get("pot_before", 1)))
        paid = max(0, int(step.get("paid", 0)))
        to_call = max(0, int(step.get("to_call", 0)))
        to = step.get("to")
        to = int(to) if to is not None else None
        raise_increment = max(0, int(step.get("raise_increment", paid - to_call)))
        normalized.append({
            "street": street,
            "actor": actor,
            "action": str(step.get("action", "unknown")).lower(),
            "paid": paid,
            "to": to,
            "pot_before": pot,
            "street_contribution_before": int(step.get("street_contribution_before", 0)),
            "total_invested_before": int(step.get("total_invested_before", 0)),
            "stack_before": int(step["stack_before"]) if step.get("stack_before") is not None else None,
            "stack_after": int(step["stack_after"]) if step.get("stack_after") is not None else None,
            "to_call": to_call,
            "paid_over_pot": round(paid / pot, 6),
            "to_over_pot": round(to / pot, 6) if to is not None else None,
            "raise_increment": raise_increment,
            "raise_increment_over_pot": round(raise_increment / pot, 6),
        })
    return normalized


def _context(event: dict, record: dict, street: str, prior_actions: int,
             raises: int, participants: list[int], history: list[dict]) -> dict[str, str]:
    seat = int(event.get("player", -1))
    bets = event.get("bets_before", [])
    stacks = event.get("stacks_before", [])
    hero_bet = int(bets[seat]) if 0 <= seat < len(bets) else 0
    current_bet = max((int(x) for x in bets), default=0)
    to_call = max(0, current_bet - hero_bet)
    pot = max(1, int(event.get("pot_before", 1) or 1))
    facing = "no" if to_call == 0 else "yes"
    fraction = to_call / pot
    board = parse_card(record.get("board")) if street == "postflop" else None
    # Numeric pot fraction is kept for inspection and future numeric models;
    # the full prior sequence below retains exact chip amounts as well.
    perspective_history = [
        {**{k: v for k, v in step.items() if k != "actor_seat"},
         "actor": "self" if step["actor_seat"] == seat else "opponent"}
        for step in history
    ]
    return {
        "street": street,
        "board": board[0] if board else "none",
        "position": _position(seat, participants, int(record.get("dealer_button", 0)), street),
        "facing": facing,
        "call_to_pot": f"{fraction:.6f}",
        "raise_count": str(min(raises, 3)),
        "action_count": "0-1" if prior_actions <= 1 else "2+",
        **_history_context(perspective_history),
    }


CONTEXT_LEVELS = (
    ("history_all", "street", "board", "facing", "raise_count", "position"),
    ("history_last_3", "street", "board", "facing", "raise_count", "position"),
    ("history_last_2", "street", "board", "facing", "raise_count", "position"),
    ("history_last_1", "street", "board", "facing", "raise_count", "position"),
    ("street", "board", "facing", "raise_count", "call_to_pot", "position"),
    ("street", "board", "facing", "raise_count"),
    ("street", "board", "facing"),
    ("street", "position", "facing"),
    ("street", "facing"),
    ("street",),
    (),
)


@dataclass(frozen=True)
class Decision:
    game_id: str
    player: str
    archetype: str
    rank: str
    context: dict[str, str]
    action: str
    hero_card: str | None
    board_card: str | None
    history: tuple[dict, ...]
    event_seq: int
    paid: int
    to: int | None
    size_pot_fraction: float | None = None


def load_decisions(path: Path, include_non_heads_up: bool = False) -> tuple[list[Decision], dict]:
    """Read eligible actions and report exactly what entered the dataset."""
    decisions: list[Decision] = []
    stats = {
        "source": str(path), "games_valid": 0, "malformed_lines": 0,
        "excluded_not_heads_up": 0, "excluded_non_target_players": 0,
        "eligible_hands": 0, "decisions_by_player": Counter(),
        "hands_by_player": defaultdict(set), "decisions_by_archetype": Counter(),
        "decisions_by_action": Counter(),
    }
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            try:
                rec = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                stats["malformed_lines"] += 1
                continue
            if not isinstance(rec, dict):
                stats["malformed_lines"] += 1
                continue
            stats["games_valid"] += 1
            if rec.get("variant") != "leduc_holdem":
                continue
            players = rec.get("players", [])
            active = [p for p in players if p.get("participated", True)]
            if len(active) != 2 and not include_non_heads_up:
                stats["excluded_not_heads_up"] += 1
                continue
            if len(active) != 2:
                continue
            by_seat = {int(p.get("seat", i)): p for i, p in enumerate(players)}
            # Keep heads-up hands containing one named human and one
            # heuristic bot. This excludes bot-vs-bot batch simulations while
            # allowing the human and bot names to be chosen by the user.
            named_humans = [p for p in active
                            if str(p.get("kind", "")).lower() == "human"
                            and str(p.get("name", "")).strip()]
            heuristic_bots = [p for p in active
                              if str(p.get("kind", "")).lower() == "bot"
                              and str(p.get("bot_type") or "").lower() == "heuristic"]
            allowed_hand = len(named_humans) == 1 and len(heuristic_bots) == 1
            if not allowed_hand:
                stats["excluded_non_target_players"] += 1
                continue
            target_info = {}
            for seat, p in by_seat.items():
                kind = str(p.get("kind", "")).lower()
                bot_type = str(p.get("bot_type") or "").lower()
                name = str(p.get("name", "unknown"))
                if kind == "human" and name.strip():
                    target_info[seat] = (name, "human")
                elif kind == "bot" and bot_type == "heuristic":
                    target_info[seat] = (name, "heuristic")
            if not target_info:
                stats["excluded_non_target_players"] += 1
                continue
            game_id = str(rec.get("game_id") or f"line-{line_no}")
            folded: set[int] = set()
            prior_action_count = 0
            raise_count = 0
            prior_history: list[dict] = []
            total_invested = Counter()
            for event in rec.get("events", []):
                if event.get("type") == "board_revealed":
                    raise_count = 0
                    continue
                if event.get("type") != "action":
                    continue
                seat = int(event.get("player", -1))
                street = "preflop" if str(event.get("round", "Preflop")).lower() == "preflop" else "postflop"
                living = [int(p.get("seat", i)) for i, p in enumerate(players)
                          if p.get("participated", True) and int(p.get("seat", i)) not in folded]
                if seat in target_info and len(living) == 2:
                    player, archetype = target_info[seat]
                    card = parse_card(by_seat.get(seat, {}).get("hole_cards"))
                    label = action_label(event, int(event.get("stacks_before", [0] * (seat + 1))[seat])
                                         if seat < len(event.get("stacks_before", [])) else None)
                    if card and label != "unknown":
                        ctx = _context(event, rec, street, prior_action_count, raise_count,
                                       living, prior_history)
                        paid = max(0, int(event.get("paid", 0) or 0))
                        pot_before = max(1, int(event.get("pot_before", 1) or 1))
                        size_fraction = (paid / pot_before
                                         if label in ("bet", "raise", "all_in") else None)
                        opponent_seats = [s for s in living if s != seat]
                        hero = parse_card(by_seat.get(opponent_seats[0], {}).get("hole_cards")) if opponent_seats else None
                        board = parse_card(rec.get("board"))
                        decisions.append(Decision(game_id, player, archetype, card[0], ctx, label,
                                                  "".join(hero) if hero else None,
                                                  "".join(board) if board else None,
                                                  tuple({**{k: v for k, v in step.items() if k != "actor_seat"},
                                                         "actor": "self" if step["actor_seat"] == seat else "opponent"}
                                                        for step in prior_history),
                                                  int(event.get("seq", prior_action_count)),
                                                  paid,
                                                  int(event["to"]) if event.get("to") is not None else None,
                                                  size_fraction))
                        stats["decisions_by_player"][player] += 1
                        stats["hands_by_player"][player].add(game_id)
                        stats["decisions_by_archetype"][archetype] += 1
                        stats["decisions_by_action"][label] += 1
                raw_action = str(event.get("action", "")).lower()
                if raw_action in ("bet", "raise"):
                    raise_count += 1
                if raw_action == "fold":
                    folded.add(seat)
                if raw_action:
                    bets = event.get("bets_before", [])
                    stacks = event.get("stacks_before", [])
                    actor_bet = int(bets[seat]) if 0 <= seat < len(bets) else 0
                    current_bet = max((int(x) for x in bets), default=0)
                    pot = max(1, int(event.get("pot_before", 1) or 1))
                    paid = max(0, int(event.get("paid", 0) or 0))
                    actor_stack = int(stacks[seat]) if 0 <= seat < len(stacks) else None
                    stack_after_values = event.get("stacks_after", [])
                    actor_stack_after = (int(stack_after_values[seat])
                                         if 0 <= seat < len(stack_after_values) else None)
                    to = event.get("to")
                    raise_increment = max(0, int(to) - current_bet) if to is not None else 0
                    prior_history.append({
                        "street": street,
                        "actor_seat": seat,
                        "action": action_label(event, actor_stack),
                        "paid": paid,
                        "to": int(to) if to is not None else None,
                        "pot_before": pot,
                        "street_contribution_before": actor_bet,
                        "total_invested_before": total_invested[seat],
                        "stack_before": actor_stack,
                        "stack_after": actor_stack_after,
                        "to_call": max(0, current_bet - actor_bet),
                        "paid_over_pot": round(paid / pot, 6),
                        "to_over_pot": round(int(to) / pot, 6) if to is not None else None,
                        "raise_increment": raise_increment,
                        "raise_increment_over_pot": round(raise_increment / pot, 6),
                    })
                    total_invested[seat] += paid
                prior_action_count += 1
        stats["eligible_hands"] = len({d.game_id for d in decisions})
    stats["decisions_by_player"] = dict(stats["decisions_by_player"])
    stats["hands_by_player"] = {k: len(v) for k, v in stats["hands_by_player"].items()}
    stats["decisions_by_archetype"] = dict(stats["decisions_by_archetype"])
    stats["decisions_by_action"] = dict(stats["decisions_by_action"])
    stats["decisions"] = len(decisions)
    return decisions, stats


class ActionFrequencyModel:
    """Smoothed rank-conditional action frequencies with readable backoff."""
    def __init__(self, decisions: Iterable[Decision], prior_strength: float = 4.0):
        self.decisions = list(decisions)
        self.prior_strength = prior_strength
        self.counts: dict[tuple[str, tuple[str, ...], tuple[str, ...]], Counter] = defaultdict(Counter)
        self.supports: Counter = Counter()
        self.sizes: Counter = Counter()
        self.size_totals: Counter = Counter()
        for d in self.decisions:
            if d.size_pot_fraction is not None and d.action in ("bet", "raise", "all_in"):
                bucket = size_bucket(d.size_pot_fraction)
                self.sizes[(d.rank, d.action, d.context["street"], bucket)] += 1
                self.size_totals[(d.rank, d.action, d.context["street"])] += 1
            for fields in CONTEXT_LEVELS:
                key = tuple(d.context.get(f, "unknown") for f in fields)
                self.counts[(d.rank, fields, key)][d.action] += 1
                self.supports[(d.rank, fields, key)] += 1

    def predict(self, context: dict[str, str], action: str, rank: str) -> dict:
        rank = rank.upper()
        if rank not in RANKS:
            raise ValueError(f"rank must be one of {RANKS}")
        # Backoff estimate: each finer level is shrunk toward its next coarser
        # estimate.  This is an output-level probability blend, never a blend
        # of model parameters or normalized rank probabilities.
        estimate = None
        trace = []
        for fields in reversed(CONTEXT_LEVELS):
            key = tuple(context.get(f, "unknown") for f in fields)
            count_key = (rank, fields, key)
            counts = self.counts.get(count_key, Counter())
            n = self.supports.get(count_key, 0)
            if n == 0:
                continue
            observed = counts.get(action, 0)
            prior = estimate if estimate is not None else 1.0 / max(1, len(self._actions_for_rank(rank)))
            rate = (observed + self.prior_strength * prior) / (n + self.prior_strength)
            estimate = rate
            readable_context = dict(zip(fields, key))
            history_level = None
            history_steps = None
            for history_field in ("history_all", "history_last_3",
                                  "history_last_2", "history_last_1"):
                if history_field in readable_context:
                    try:
                        history_steps = len(json.loads(readable_context[history_field]))
                        history_level = history_field
                    except (TypeError, json.JSONDecodeError):
                        pass
                    readable_context.pop(history_field, None)
            if history_level:
                readable_context["history_match_level"] = history_level
                readable_context["history_steps"] = history_steps
            trace.append({"context": readable_context, "matches": n,
                          "action_count": observed, "frequency": rate})
        if estimate is None:
            rank_rows = [d.action for d in self.decisions if d.rank == rank]
            total = len(rank_rows)
            observed = rank_rows.count(action)
            actions = set(self._actions_for_rank(rank)) | {action}
            estimate = (observed + 1.0) / (total + max(1, len(actions)))
            trace.append({"context": "rank baseline", "matches": total,
                          "action_count": observed, "frequency": estimate})
        return {"frequency": min(1.0, max(0.0, estimate)), "trace": trace}

    def _actions_for_rank(self, rank: str) -> set[str]:
        return {d.action for d in self.decisions if d.rank == rank}

    def predict_size(self, rank: str, action: str, context: dict[str, str],
                     size_pot_fraction: float) -> dict:
        street = context["street"]
        key = (rank.upper(), action, street)
        total = self.size_totals.get(key, 0)
        bucket = size_bucket(size_pot_fraction)
        matches = self.sizes.get((*key, bucket), 0)
        # A fixed five-band scale shares evidence across nearby chip amounts;
        # the model never makes a separate class for each exact amount.
        probability = (matches + 1) / (total + len(SIZE_BUCKETS))
        return {"bucket": bucket, "size_pot_fraction": size_pot_fraction,
                "matches": matches, "observations": total,
                "frequency": probability}

    @staticmethod
    def _history_description(context: dict[str, str], evidence_context: dict) -> str:
        level = evidence_context.get("history_match_level")
        try:
            encoded = json.loads(context.get("history_display_all",
                                             context.get("history_all", "[]")))
            steps = [json.loads(step) if isinstance(step, str) else step for step in encoded]
        except (TypeError, json.JSONDecodeError):
            return "the earlier betting sequence could not be read"
        if not steps:
            return "there were no earlier betting actions"
        if not level:
            match_note = "the model did not require this exact sequence"
            take = len(steps)
        else:
            match_note = {"history_all": "the full prior sequence",
                          "history_last_3": "the last three prior actions",
                          "history_last_2": "the last two prior actions",
                          "history_last_1": "the last prior action"}.get(level, "prior actions")
            take = {"history_all": len(steps), "history_last_3": 3,
                    "history_last_2": 2, "history_last_1": 1}.get(level, 0)
        steps = steps[-take:] if take else []
        if not steps:
            return "the recorded earlier betting sequence"
        readable = []
        for step in steps:
            actor = "they" if step.get("actor") == "self" else "you"
            action = str(step.get("action", "unknown"))
            verb = {"check": "checked", "call": "called", "fold": "folded",
                    "bet": "bet", "raise": "raised", "all_in": "went all-in"}.get(action, action)
            street = str(step.get("street", ""))
            paid = int(step.get("paid", 0) or 0)
            pot = int(step.get("pot_before", 0) or 0)
            detail = ""
            if action in ("bet", "raise", "all_in"):
                target = f" to {step['to']} chips" if step.get("to") is not None else ""
                category = (size_bucket_detail(float(step["paid_over_pot"]))
                            if step.get("paid_over_pot") is not None else "size unknown")
                detail = f"{target} (paid {paid} into a {pot}-chip pot; {category})"
            elif action == "call" and paid:
                detail = f" {paid} chips into a {pot}-chip pot"
            readable.append(f"{actor} {verb}{detail} {street}")
        return f"{match_note}: " + "; then ".join(readable)

    @classmethod
    def _scenario_description(cls, context: dict[str, str], evidence_context: dict) -> str:
        conditions = []
        street = evidence_context.get("street")
        if street:
            conditions.append("preflop" if street == "preflop" else "postflop")
        board = evidence_context.get("board")
        if board and board != "none":
            conditions.append(f"public card {board}")
        facing = evidence_context.get("facing")
        if facing == "yes":
            conditions.append("facing a bet")
        elif facing == "no":
            conditions.append("not facing a bet")
        call_ratio = evidence_context.get("call_to_pot")
        if call_ratio is not None:
            try:
                fraction = float(call_ratio)
                if fraction > 0:
                    conditions.append(f"amount to call about {fraction:.1f} pot")
            except (TypeError, ValueError):
                pass
        position = evidence_context.get("position")
        if position in ("first", "last"):
            conditions.append(f"acting {position}")
        raises = evidence_context.get("raise_count")
        if raises is not None:
            count = int(raises)
            if count == 0:
                conditions.append("with no earlier bets or raises this round")
            elif count == 1:
                conditions.append("after one earlier bet or raise this round")
            else:
                conditions.append(f"after {count} earlier bets or raises this round")
        history = cls._history_description(context, evidence_context)
        if not conditions:
            return "the recorded training situations"
        history = history[0].lower() + history[1:]
        return "; ".join([*conditions, history])

    def explanation_factors(self, context: dict[str, str], action: str,
                            rank: str, size: dict | None,
                            blocker_details: dict) -> list[str]:
        """Return up to three plain-language reasons for this rank's score."""
        rank = rank.upper()
        if blocker_details["remaining_combos"] == 0:
            known = " and ".join(card["card"] for card in blocker_details["known_blockers"])
            return [f"Your cards or the board show both {rank} cards ({known}), so this rank is impossible."]
        candidates: list[tuple[float, str]] = []

        # Explain the exact context fields that selected the closest examples,
        # rather than hiding behind the vague phrase "comparable hands".
        current = self.predict(context, action, rank)
        evidence = next((row for row in reversed(current["trace"])
                         if row.get("matches", 0) > 0), None)
        if evidence:
            n, hits = evidence["matches"], evidence["action_count"]
            rate = hits / n
            direction = ("makes this rank less plausible" if rate <= .35 else
                         "supports this rank" if rate >= .65 else
                         "does not strongly favor or rule out this rank")
            evidence_context = evidence.get("context")
            scenario = (self._scenario_description(context, evidence_context)
                        if isinstance(evidence_context, dict)
                        else "no matching street and action-history context was available")
            smoothing = ("The matching sample is small, so broader situations also influence the score."
                         if n < 10 else
                         "The score also blends this match with broader situations.")
            action_words = {"check": "checked", "call": "called", "fold": "folded",
                            "bet": "bet", "raise": "raised", "all_in": "went all-in"}
            chosen_action = action_words.get(action, action)
            strength = abs(rate - .5) * math.sqrt(n / (n + 6))
            candidates.append((strength,
                f"For {rank}, the closest training match was {scenario}. In {hits} of "
                f"{n} hands in that situation, they {chosen_action}; that {direction}. {smoothing}"))

        # Earlier actions by this same opponent are useful evidence about
        # their likely card. Hero actions are deliberately excluded.
        try:
            encoded_history = json.loads(context.get("history_all", "[]"))
        except (TypeError, json.JSONDecodeError):
            encoded_history = []
        for encoded in encoded_history:
            try:
                step = json.loads(encoded) if isinstance(encoded, str) else encoded
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(step, dict) or step.get("actor") != "self":
                continue
            prior_action = str(step.get("action", "unknown"))
            prior_street = str(step.get("street", ""))
            if prior_action not in {"check", "call", "fold", "bet", "raise", "all_in"}:
                continue
            rows = [d for d in self.decisions
                    if d.rank == rank and d.context.get("street") == prior_street]
            n = len(rows)
            hits = sum(d.action == prior_action for d in rows)
            if n < 4:
                continue
            rate = hits / n
            if rate <= .30 or rate >= .70:
                action_words = {"check": "check", "call": "call", "fold": "fold",
                                "bet": "bet", "raise": "raise", "all_in": "all-in action"}
                phrase = action_words[prior_action]
                strength = abs(rate - .5) * math.sqrt(n / (n + 6))
                if rate <= .30:
                    implication = f"that pattern weighs against {rank}"
                else:
                    implication = f"that pattern supports {rank}"
                candidates.append((strength,
                    f"Across all recorded {prior_street} decisions where they held {rank}, "
                    f"they chose to {phrase} {hits} of {n} times. This is a broad count "
                    f"that does not match the rest of this hand; {implication}."))

        if size is not None and size["observations"] >= 3:
            n, hits = size["observations"], size["matches"]
            rate = hits / n
            direction = ("is less common with this rank" if rate <= .35 else
                         "is more common with this rank" if rate >= .65 else
                         "is not strongly tied to this rank")
            candidates.append((abs(rate - .5) * math.sqrt(n / (n + 6)),
                f"For {rank} {action}s on this street, {size_bucket_detail(size['bucket'])} "
                f"bets occurred {hits} of {n} examples; that size {direction}."))

        known = blocker_details.get("known_blockers", [])
        if known:
            card_list = " and ".join(blocker["card"] for blocker in known)
            remaining = blocker_details["remaining_combos"]
            if remaining == 0:
                text = f"Your cards or the board show {card_list}, leaving no {rank} cards available."
            else:
                text = f"Your cards or the board show {card_list}, leaving only {remaining} of the two {rank} cards available."
            candidates.append((1.0, text))

        candidates.sort(key=lambda item: item[0], reverse=True)
        return [text for _, text in candidates[:3]]


def _submodel(decisions: list[Decision], archetype: str) -> ActionFrequencyModel:
    return ActionFrequencyModel(d for d in decisions if d.archetype == archetype)


def _blocker_details(hero_card: str | None, board_card: str | None) -> dict[str, dict]:
    known = [("hero", parse_card(hero_card)), ("board", parse_card(board_card))]
    known = [(source, card) for source, card in known if card]
    card_codes = [card for _, card in known]
    if len(card_codes) != len(set(card_codes)):
        raise ValueError("the same physical card cannot be both hero and board card")
    result = {}
    for rank in RANKS:
        removed = [{"source": source, "card": "".join(card)}
                   for source, card in known if card[0] == rank]
        remaining = max(0, 2 - len(removed))
        result[rank] = {"remaining_combos": remaining,
                        "removed_combos": len(removed),
                        "blocker_factor": remaining / 2.0,
                        "known_blockers": removed}
    return result


def _available_rank_counts(hero_card: str | None, board_card: str | None) -> dict[str, int]:
    return {rank: details["remaining_combos"]
            for rank, details in _blocker_details(hero_card, board_card).items()}


def predict_range(model: ActionFrequencyModel, context: dict[str, str], action: str,
                  hero_card: str | None = None, board_card: str | None = None,
                  size_pot_fraction: float | None = None) -> dict:
    blockers = _blocker_details(hero_card, board_card)
    out = {}
    for rank in RANKS:
        base = model.predict(context, action, rank)
        size = (model.predict_size(rank, action, context, size_pot_fraction)
                if size_pot_fraction is not None and action in ("bet", "raise", "all_in") else None)
        detail = blockers[rank]
        frequency = 0.0 if detail["remaining_combos"] == 0 else base["frequency"]
        score = ((frequency * size["frequency"] if size else frequency)
                 * detail["blocker_factor"])
        out[rank] = {
            "score": score,
            "remaining_combos": detail["remaining_combos"],
            "factors": model.explanation_factors(context, action, rank, size, detail),
        }
    return out


def predict_live_action(model: ActionFrequencyModel, events: list[dict], event_index: int,
                        dealer_button: int, participants: list[int], hero_card: str,
                        board_card: str | None) -> dict:
    """Score a just-observed action using only public history and hero blockers."""
    event = events[event_index]
    seat = int(event.get("player", -1))
    prior_events = events[:event_index]
    folded: set[int] = set()
    prior_history: list[dict] = []
    prior_action_count = 0
    raises = 0
    total_invested = Counter()
    for previous in prior_events:
        if previous.get("type") == "board_revealed":
            raises = 0
            continue
        if previous.get("type") != "action":
            continue
        prior_seat = int(previous.get("player", -1))
        previous_street = ("preflop" if str(previous.get("round", "Preflop")).lower() == "preflop"
                           else "postflop")
        raw_action = str(previous.get("action", "")).lower()
        if raw_action in ("bet", "raise"):
            raises += 1
        if raw_action == "fold":
            folded.add(prior_seat)
        bets = previous.get("bets_before", [])
        stacks = previous.get("stacks_before", [])
        stacks_after = previous.get("stacks_after", [])
        actor_bet = int(bets[prior_seat]) if 0 <= prior_seat < len(bets) else 0
        current_bet = max((int(x) for x in bets), default=0)
        pot = max(1, int(previous.get("pot_before", 1) or 1))
        paid = max(0, int(previous.get("paid", 0) or 0))
        to = previous.get("to")
        actor_stack = int(stacks[prior_seat]) if 0 <= prior_seat < len(stacks) else None
        actor_stack_after = int(stacks_after[prior_seat]) if 0 <= prior_seat < len(stacks_after) else None
        raise_increment = max(0, int(to) - current_bet) if to is not None else 0
        prior_history.append({
            "street": previous_street, "actor_seat": prior_seat,
            "action": action_label(previous, actor_stack), "paid": paid,
            "to": int(to) if to is not None else None, "pot_before": pot,
            "street_contribution_before": actor_bet,
            "total_invested_before": total_invested[prior_seat],
            "stack_before": actor_stack, "stack_after": actor_stack_after,
            "to_call": max(0, current_bet - actor_bet),
            "paid_over_pot": round(paid / pot, 6),
            "to_over_pot": round(int(to) / pot, 6) if to is not None else None,
            "raise_increment": raise_increment,
            "raise_increment_over_pot": round(raise_increment / pot, 6),
        })
        total_invested[prior_seat] += paid
        prior_action_count += 1
    street = "preflop" if str(event.get("round", "Preflop")).lower() == "preflop" else "postflop"
    living = [p for p in participants if p not in folded]
    context = _context(event, {"board": board_card, "dealer_button": dealer_button},
                       street, prior_action_count, raises, living, prior_history)
    stacks = event.get("stacks_before", [])
    actor_stack = int(stacks[seat]) if 0 <= seat < len(stacks) else None
    action = action_label(event, actor_stack)
    board_rank = parse_card(board_card)
    pot_before = max(1, int(event.get("pot_before", 1) or 1))
    paid = max(0, int(event.get("paid", 0) or 0))
    size_fraction = (paid / pot_before
                     if action in ("bet", "raise", "all_in") else None)
    return predict_range(model, context, action, hero_card,
                         "".join(board_rank) if board_rank else None,
                         size_fraction)


def fit_personalized_models(decisions: list[Decision], minimum_hands: int) -> tuple[dict, dict]:
    """Choose one closest expert by outputs, then update it with player data.

    For scoring, each candidate is built without the target player's own rows.
    After the threshold, the returned model is a newly fitted count model made
    from the selected expert's records plus that player's decisions. There is
    no parameter/weight averaging across experts.
    """
    per_player = defaultdict(list)
    for d in decisions:
        per_player[d.player].append(d)
    result, models = {}, {}
    for player, own in per_player.items():
        hands = len({d.game_id for d in own})
        if hands < minimum_hands:
            result[player] = {"status": "population", "hands": hands,
                              "selected_expert": "population"}
            models[player] = ActionFrequencyModel(decisions)
            continue
        scores = {}
        candidate_records = {}
        unavailable_experts = []
        for expert in ("population", "human", "heuristic"):
            other_records = [d for d in decisions if d.player != player]
            train = other_records if expert == "population" else [
                d for d in other_records if d.archetype == expert
            ]
            if not train:
                unavailable_experts.append(expert)
                continue
            candidate_records[expert] = train
            model = ActionFrequencyModel(train)
            losses = []
            for d in own:
                pred = model.predict(d.context, d.action, d.rank)["frequency"]
                losses.append(-math.log(max(1e-8, pred)))
            scores[expert] = sum(losses) / len(losses) if losses else float("inf")
        if not scores:
            result[player] = {"status": "population", "hands": hands,
                              "selected_expert": "population",
                              "unavailable_experts": unavailable_experts}
            models[player] = ActionFrequencyModel(decisions)
            continue
        selected = min(scores, key=scores.get)
        result[player] = {"status": "fine_tuned", "hands": hands,
                          "selected_expert": selected, "behavior_nll": scores,
                          "unavailable_experts": unavailable_experts,
                          "personal_decisions": len(own),
                          "fine_tuning": "selected expert refit with this player's decisions"}
        # Updating one selected expert with actual per-player examples is an
        # output-frequency update. No models' weights are mixed together.
        models[player] = ActionFrequencyModel(candidate_records[selected] + own)
    return models, result


def evaluate(decisions: list[Decision], seed: int = 41) -> dict:
    """Deterministic game-disjoint 80/20 held-out action likelihood check."""
    games = sorted({d.game_id for d in decisions})
    random.Random(seed).shuffle(games)
    cut = max(1, int(len(games) * .8)) if len(games) > 1 else len(games)
    train_games, test_games = set(games[:cut]), set(games[cut:])
    if not test_games:
        return {"train_hands": len(train_games), "test_hands": 0,
                "log_loss": None, "baseline_log_loss": None,
                "rank_frequency_mae": None}
    train = [d for d in decisions if d.game_id in train_games]
    test = [d for d in decisions if d.game_id in test_games]
    model = ActionFrequencyModel(train)
    losses, base_losses, maes = [], [], []
    size_losses, size_base_losses = [], []
    rank_action_counts = Counter((d.rank, d.context["street"], d.action) for d in train)
    rank_context_counts = Counter((d.rank, d.context["street"]) for d in train)
    global_actions = Counter(d.action for d in train)
    total = sum(global_actions.values())
    global_size_counts = Counter((d.action, d.context["street"], size_bucket(d.size_pot_fraction))
                                 for d in train if d.size_pot_fraction is not None
                                 and d.action in ("bet", "raise", "all_in"))
    global_size_totals = Counter((d.action, d.context["street"])
                                 for d in train if d.size_pot_fraction is not None
                                 and d.action in ("bet", "raise", "all_in"))
    for d in test:
        p = model.predict(d.context, d.action, d.rank)["frequency"]
        losses.append(-math.log(max(1e-8, p)))
        base = (global_actions[d.action] + 1) / (total + max(1, len(global_actions)))
        base_losses.append(-math.log(base))
        observed = rank_action_counts[(d.rank, d.context["street"], d.action)]
        support = rank_context_counts[(d.rank, d.context["street"])]
        empirical = (observed + 1) / (support + max(1, len(global_actions)))
        maes.append(abs(p - empirical))
        if d.size_pot_fraction is not None and d.action in ("bet", "raise", "all_in"):
            bucket = size_bucket(d.size_pot_fraction)
            size_p = model.predict_size(
                d.rank, d.action, d.context, d.size_pot_fraction
            )["frequency"]
            size_losses.append(-math.log(max(1e-8, size_p)))
            size_key = (d.action, d.context["street"])
            size_base = (global_size_counts[(d.action, d.context["street"], bucket)] + 1) / (
                global_size_totals[size_key] + len(SIZE_BUCKETS))
            size_base_losses.append(-math.log(max(1e-8, size_base)))
    return {"train_hands": len(train_games), "test_hands": len(test_games),
            "train_decisions": len(train), "test_decisions": len(test),
            "log_loss": sum(losses) / len(losses),
            "baseline_log_loss": sum(base_losses) / len(base_losses),
            "rank_frequency_mae": sum(maes) / len(maes),
            "size_band_test_decisions": len(size_losses),
            "size_band_log_loss": sum(size_losses) / len(size_losses) if size_losses else None,
            "size_band_baseline_log_loss": (sum(size_base_losses) / len(size_base_losses)
                                            if size_base_losses else None)}


def _context_from_args(args, history: list[dict] | None = None) -> dict[str, str]:
    history = _normalize_history(history or [])
    return {"street": args.street, "board": (parse_card(args.board_card) or ("none", ""))[0],
            "position": args.position, "facing": "yes" if args.facing == "yes" else "no",
            "call_to_pot": f"{args.call_to_pot:.6f}", "raise_count": str(args.raise_count),
            "action_count": args.action_count,
            **_history_context(history)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", type=Path, default=Path("games.jsonl"))
    parser.add_argument("--summary", action="store_true", help="print dataset/player counts and stop")
    parser.add_argument("--evaluate", action="store_true", help="run game-disjoint held-out evaluation")
    parser.add_argument("--predict", action="store_true", help="print a sample range prediction")
    parser.add_argument("--game-id", help="predict at a logged decision from this hand")
    parser.add_argument("--event-seq", type=int, help="event sequence number within --game-id")
    parser.add_argument("--history-json", type=Path,
                        help="JSON file containing the chronological actions before this decision")
    parser.add_argument("--player-name", default=None,
                        help="use this player's fitted model when they meet the hand threshold")
    parser.add_argument("--min-personal-hands", type=int, default=DEFAULT_MIN_PERSONAL_HANDS)
    parser.add_argument("--hero-card", default=None)
    parser.add_argument("--board-card", default=None)
    parser.add_argument("--street", choices=("preflop", "postflop"), default="postflop")
    parser.add_argument("--position", choices=("first", "last", "unknown"), default="last")
    parser.add_argument("--facing", choices=("yes", "no"), default="yes")
    parser.add_argument("--call-to-pot", type=float, default=0.5,
                        help="numeric amount to call divided by pot before the decision")
    parser.add_argument("--raise-count", type=int, default=1)
    parser.add_argument("--action-count", choices=("0-1", "2+"), default="2+")
    parser.add_argument("--action", choices=("check", "call", "fold", "bet", "raise", "all_in"), default="raise")
    parser.add_argument("--size-pot-fraction", type=float,
                        help="numeric chips paid divided by pot before the action; mapped into five shared size bands")
    args = parser.parse_args(argv)
    try:
        decisions, stats = load_decisions(args.log)
    except OSError as exc:
        parser.error(str(exc))
    print(f"RANGE PREDICTOR DATASET (source: {args.log})")
    print(json.dumps(stats, indent=2, sort_keys=True))
    if args.summary:
        return 0
    personal_models, personalization = fit_personalized_models(
        decisions, max(1, args.min_personal_hands)
    )
    print("PLAYER ADAPTATION")
    print(json.dumps(personalization, indent=2, sort_keys=True))
    if args.evaluate:
        print("HELD-OUT EVALUATION (80/20 split by game id)")
        print(json.dumps(evaluate(decisions), indent=2, sort_keys=True))
    if args.predict:
        decision = None
        if args.game_id:
            matches = [d for d in decisions if d.game_id == args.game_id
                       and (args.event_seq is None or d.event_seq == args.event_seq)]
            if not matches:
                parser.error("no eligible logged decision matched --game-id/--event-seq")
            if len(matches) > 1:
                parser.error("--game-id has multiple target decisions; specify --event-seq")
            decision = matches[0]
        player_state = personalization.get(args.player_name) if args.player_name else None
        use_personal = player_state and player_state.get("status") == "fine_tuned"
        model = personal_models[args.player_name] if use_personal else ActionFrequencyModel(decisions)
        print("MODEL USED:", "fine-tuned:" + args.player_name if use_personal else "population")
        history = []
        if args.history_json:
            try:
                history_data = json.loads(args.history_json.read_text(encoding="utf-8"))
                if not isinstance(history_data, list):
                    parser.error("--history-json must contain a JSON array of action objects")
                history = _normalize_history(history_data)
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                parser.error(f"invalid --history-json: {exc}")
        context = decision.context if decision else _context_from_args(args, history)
        target_action = decision.action if decision else args.action
        hero_card = args.hero_card
        board_card = args.board_card
        size_pot_fraction = args.size_pot_fraction
        if decision:
            print("LOGGED DECISION:", json.dumps({
                "game_id": decision.game_id, "event_seq": decision.event_seq,
                "player": decision.player, "street": decision.context["street"],
                "action": decision.action, "paid": decision.paid, "to": decision.to,
                "prior_history": decision.history,
            }, indent=2))
            hero_card = decision.hero_card or hero_card
            board_card = decision.board_card or board_card
            size_pot_fraction = (decision.size_pot_fraction
                                 if decision.size_pot_fraction is not None
                                 else size_pot_fraction)
        elif history:
            print("PREDICTION HISTORY:")
            print(json.dumps(history, indent=2))
        if size_pot_fraction is not None and (
                not math.isfinite(size_pot_fraction) or size_pot_fraction < 0):
            parser.error("--size-pot-fraction must be a finite, nonnegative number")
        pred = predict_range(model, context, target_action, hero_card, board_card,
                             size_pot_fraction)
        print("RANK SCORES (separate scores; they do not add up to 100%)")
        for rank in RANKS:
            item = pred[rank]
            print(f"  {rank}: {item['score']:.1%} ({item['remaining_combos']} of 2 cards available)")
            for factor in item["factors"]:
                print(f"    - {factor}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
