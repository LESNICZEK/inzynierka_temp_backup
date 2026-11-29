#!/usr/bin/env python3
"""Leduc Hold'em desktop table with per-hand heuristic styles and replay.

Install:
    python -m pip install PyQt6 qt-material

Examples:
    python leduc_gui.py
    python leduc_gui.py --players 3 --stack 150 --nickname Dominik
    python leduc_gui.py --players 3 --stacks 150,120,180 --nickname Dominik --log data/games.jsonl

Rules: six-card deck (J/Q/K in two suits), ante 1, no-limit betting with a
minimum opening bet of 2 chips before the public card and 4 chips after it.
Bet sizes are chosen freely above the minimum, and there is no raise cap;
stacks naturally cap each player's maximum wager. Completed hands append one
JSON object per line to the JSONL file.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import json
import random
import re
import sys
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path

from leduc_features import (
    extend_features, FEATURE_SCHEMA_VERSION, FEATURE_COLUMNS,
    estimate_leduc_equity, smoothed_tree_predict_proba,
)
from range_predictor import (
    ActionFrequencyModel, fit_personalized_models, load_decisions,
    predict_live_action, size_bucket, size_bucket_detail,
)

try:
    from PyQt6.QtCore import Qt, QRectF, QPointF, QTimer
    from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen, QBrush
    from PyQt6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QLabel, QPushButton, QFrame,
        QHBoxLayout, QVBoxLayout, QGridLayout, QTextEdit, QMessageBox,
        QSizePolicy, QSpacerItem, QSpinBox, QScrollArea, QDialog,
        QListWidget, QSlider, QComboBox,
    )
except ImportError as exc:
    print(
        "PyQt6 is required to run this app. Install it with:\n"
        "  python -m pip install PyQt6 qt-material",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc

try:
    from qt_material import apply_stylesheet
except ImportError:
    apply_stylesheet = None

APP_NAME = "Leduc Table"
ANTE = 1
SMALL_BET = 2
BIG_BET = 4
SCHEMA = "leduc-gui/2"
RANKS = ("J", "Q", "K")
SUITS = ("s", "h")  # Two suits only; suit does not affect hand strength.
SUIT_GLYPHS = {"s": "♠", "h": "♥"}
RED_SUITS = {"h"}
RANK_VALUE = {"J": 11, "Q": 12, "K": 13}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def card_code(card: tuple[str, str] | None) -> str | None:
    return None if card is None else f"{card[0]}{card[1]}"


def card_text(card: tuple[str, str] | None) -> str:
    if card is None:
        return ""
    return f"{card[0]}{SUIT_GLYPHS[card[1]]}"


def card_from_code(code: str | None) -> tuple[str, str] | None:
    if not code:
        return None
    return (code[:-1], code[-1])


def money(value: int) -> str:
    return f"{value:,}".replace(",", " ")


LEDUC_DECK = tuple((rank, suit) for rank in RANKS for suit in SUITS)


def strategy_key(name: str) -> str:
    """Lower-case filesystem key used for every trained strategy model."""
    normalized = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    key = re.sub(r"[^a-z0-9_-]+", "_", normalized.casefold()).strip("_-")
    if not key:
        raise ValueError("Strategy name has no usable filename characters")
    return key


def normalize_bot_type(value: str) -> str:
    """Normalize bot kinds without lowercasing a tree player's display name."""
    raw = str(value).strip()
    lowered = raw.casefold()
    if lowered in ("random", "heuristic"):
        return lowered
    if lowered.startswith("tree:"):
        return "tree:" + raw[5:].strip()
    return lowered


def build_player_names(nickname: str, bot_types: dict[int, str], bot_names: str = "") -> list[str]:
    """Build stable display names used in hand logs and player models."""
    seats = sorted(bot_types)
    supplied = [part.strip() for part in bot_names.split(",") if part.strip()]
    if supplied and len(supplied) != len(seats):
        raise SystemExit(f"--bot-names needs exactly {len(seats)} comma-separated names")
    type_labels = {"random": "Random", "heuristic": "Heuristic"}
    names = [str(nickname).strip() or "human"]
    for index, seat in enumerate(seats):
        kind = bot_types[seat]
        default = (f"Bot {seat} (Tree: {kind[5:]})" if kind.startswith("tree:")
                   else f"Bot {seat} ({type_labels[kind]})")
        names.append(supplied[index] if supplied else default)
    normalized = [name.casefold() for name in names]
    if len(set(normalized)) != len(normalized):
        raise SystemExit("Player names must be unique so their learning histories stay separate")
    return names


class Bot:
    """Base bot interface. Subclass and override choose_action(observation)."""

    def __init__(self, name: str = "Bot"):
        self.name = name

    def choose_action(self, observation: dict) -> str | dict:
        """Return a legal action or {'action': 'raise', 'target': raise_to_amount}."""
        action = random.choice(observation["legal_actions"])
        if action == "raise":
            low, high = observation["min_raise_to"], observation["max_raise_to"]
            target = high if high < low else random.randint(low, high)
            return {"action": "raise", "target": target}
        return action


class RandomBot(Bot):
    """Baseline bot that samples uniformly from the legal actions."""


class HeuristicBot(Bot):
    """Parameterized heuristic bot; hidden call/bet tendencies change each hand.

    Personality axes are continuous:
      calliness: 0 = tighter, 1 = looser when facing a bet
      aggression: 0 = checks/calls more, 1 = bets/raises more

    Each new hand samples one of four broad quadrants (aggressive-folder,
    aggressive-caller, passive-folder, passive-caller) and then samples
    continuous parameters within that quadrant. The quadrant and parameters
    are deliberately not shown in the table or written to the public log.

    The bot uses the GUI's existing interface and returns only "check_call",
    "fold", or {"action": "raise", "target": raise_to_total_street_amount}.
    """

    def __init__(self, name: str = "Heuristic"):
        super().__init__(name)
        self.calliness = 0.5
        self.aggression = 0.5
        self.new_hand_style()

    def new_hand_style(self) -> None:
        """Draw a fresh, hidden, continuous style point at the start of each hand."""
        quadrant = random.choice(("aggro_folder", "aggro_caller",
                                  "passive_folder", "passive_caller"))
        if quadrant == "aggro_folder":
            self.calliness = random.uniform(0.15, 0.47)
            self.aggression = random.uniform(0.55, 0.88)
        elif quadrant == "aggro_caller":
            self.calliness = random.uniform(0.55, 0.88)
            self.aggression = random.uniform(0.55, 0.88)
        elif quadrant == "passive_folder":
            self.calliness = random.uniform(0.15, 0.47)
            self.aggression = random.uniform(0.15, 0.47)
        else:
            self.calliness = random.uniform(0.55, 0.88)
            self.aggression = random.uniform(0.15, 0.47)
        # Keep this a generic strategy class, not a public per-hand archetype.
        self._quadrant = quadrant

    @staticmethod
    def _rank(card: str | None) -> str | None:
        if not card:
            return None
        rank = str(card).strip().upper()[:1]
        return rank if rank in ("J", "Q", "K") else None

    @staticmethod
    def _clamp(value: int, low: int, high: int) -> int:
        return max(low, min(value, high))

    def _raise_action(self, observation: dict, pot_fraction: float | None = None) -> str | dict:
        """Choose a valid, variable-sized raise-to amount."""
        legal = observation.get("legal_actions", [])
        if "raise" not in legal:
            return "check_call"

        minimum = int(observation.get("min_raise_to", 1))
        maximum = int(observation.get("max_raise_to", minimum))
        street_bets = observation.get("street_bets", [0])
        current_bet = max(street_bets, default=0)
        if maximum <= current_bet:
            return "check_call"
        if maximum < minimum:  # Permitted short all-in.
            return {"action": "raise", "target": maximum}

        pot = max(1, int(observation.get("pot", 1)))
        if pot_fraction is None:
            # Aggressive styles select larger sizes more often, but every style
            # has some sizing variety and none is locked to a single bet size.
            pot_fraction = random.uniform(0.25, 0.85 + 0.45 * self.aggression)
        target = minimum + int(pot * pot_fraction)
        target = self._clamp(target, minimum, maximum)
        return {"action": "raise", "target": target}

    @staticmethod
    def _history_stats(observation: dict) -> tuple[int, int, int]:
        """Return raises/bets this street, opponent aggression, and opponent calls."""
        seat = observation.get("seat")
        round_name = observation.get("round")
        bets = opponent_aggression = opponent_calls = 0
        for event in observation.get("action_history", []):
            if event.get("round") != round_name:
                continue
            action = str(event.get("action", "")).lower()
            is_opponent = event.get("player") != seat
            if action in ("bet", "raise"):
                bets += 1
                if is_opponent:
                    opponent_aggression += 1
            elif action == "call" and is_opponent:
                opponent_calls += 1
        return bets, opponent_aggression, opponent_calls

    def _call_threshold(self, rank: str, preflop: bool, late_position: bool) -> float:
        """Pot-odds threshold: looseness shifts a sensible rank baseline."""
        if preflop:
            baseline = {"K": 0.42, "Q": 0.22, "J": 0.095}[rank]
        else:
            baseline = {"K": 0.33, "Q": 0.18, "J": 0.075}[rank]
        # Continuous X axis: caller types accept a worse price; folder types need
        # a more attractive price. Late position widens the continue range a bit.
        multiplier = 0.68 + 0.78 * self.calliness
        if late_position:
            multiplier += 0.07
        return min(0.62, baseline * multiplier)

    def choose_action(self, observation: dict) -> str | dict:
        legal = observation.get("legal_actions", ["check_call"])
        if "check_call" not in legal:
            return legal[0] if legal else "check_call"

        private = self._rank(observation.get("private_card"))
        board = self._rank(observation.get("board"))
        if private is None:
            return "check_call"

        pot = max(1, int(observation.get("pot", 1)))
        to_call = max(0, int(observation.get("to_call", 0)))
        stack = max(0, int(observation.get("stack", 0)))
        preflop = board is None
        made_pair = board is not None and private == board

        aggression_count, opponent_aggression, opponent_calls = self._history_stats(observation)
        position = str(observation.get("position", "middle")).lower()
        late_position = position in ("late", "last", "button")
        price = to_call / max(1, pot + to_call)

        # 1) Any pair is the nuts in Leduc. If facing a bet, raise whenever
        # raising is legal; otherwise call. When checked to, sometimes trap.
        if made_pair:
            if to_call > 0:
                if "raise" in legal:
                    return self._raise_action(
                        observation,
                        random.uniform(0.55, 1.35) if self.aggression > 0.48
                        else random.uniform(0.35, 0.90),
                    )
                return "check_call"

            bet_frequency = 0.66 + 0.22 * self.aggression
            if aggression_count >= 2:
                bet_frequency -= 0.10  # Occasionally let an opponent catch up.
            if "raise" in legal and random.random() < bet_frequency:
                return self._raise_action(observation)
            return "check_call"

        # 2) Preflop King: never fold. Mix calls and raises so King isn't exposed
        # by an automatic raise every time.
        if preflop and private == "K":
            if "raise" in legal:
                if to_call == 0:
                    raise_freq = 0.35 + 0.52 * self.aggression
                else:
                    raise_freq = 0.08 + 0.48 * self.aggression
                    if opponent_aggression >= 2:
                        raise_freq *= 0.68
                if random.random() < raise_freq:
                    return self._raise_action(observation)
            return "check_call"

        # 3) When no bet is faced, use hand strength and Y (betting tendency) to
        # select opens. The floor keeps passive types from being dysfunctional;
        # the ceiling preserves some checks and traps.
        if to_call == 0:
            if "raise" not in legal:
                return "check_call"
            base = {"K": 0.66, "Q": 0.34, "J": 0.055}[private]
            frequency = base + (self.aggression - 0.5) * 0.75
            if private == "J":
                # Bluff Jacks only when unpaired. Less likely into prior aggression.
                frequency = max(0.015, frequency)
                if aggression_count:
                    frequency *= 0.45
            frequency = max(0.02, min(0.94, frequency))
            if random.random() < frequency:
                return self._raise_action(observation)
            return "check_call"

        # 4) Facing a bet with unpaired cards. Compare the call price to a
        # pot-odds-inspired threshold, shifted by the hidden calliness parameter.
        threshold = self._call_threshold(private, preflop, late_position)

        # Queens get some preflop 3-bets and postflop semi-bluffs. Jacks bluff
        # much less often, and only into limited aggression.
        if private == "Q" and "raise" in legal:
            if preflop:
                bluff_or_value_raise = 0.02 + 0.37 * self.aggression
                if price > threshold * 1.1:
                    bluff_or_value_raise *= 0.45
            else:
                bluff_or_value_raise = 0.015 + 0.14 * self.aggression
                if opponent_aggression >= 2:
                    bluff_or_value_raise *= 0.35
            if price <= threshold * 1.15 and random.random() < bluff_or_value_raise:
                return self._raise_action(observation)

        if private == "J" and "raise" in legal:
            bluff_frequency = 0.015 + 0.11 * self.aggression
            if opponent_aggression >= 1:
                bluff_frequency *= 0.35
            if price <= threshold and random.random() < bluff_frequency:
                return self._raise_action(observation, 0.30)

        # Never fold a preflop King (handled above). For unpaired Q/J and
        # postflop K, tighten somewhat against multiple aggressive actions.
        if opponent_aggression >= 2:
            threshold *= 0.82
        elif opponent_calls >= 2:
            threshold *= 1.04

        # Small randomization near the margin makes continuous styles visible
        # without turning decisions into random noise.
        if price <= threshold:
            return "check_call"
        if price <= threshold * (1.12 + 0.12 * self.calliness):
            marginal_call_frequency = 0.10 + 0.68 * self.calliness
            if random.random() < marginal_call_frequency:
                return "check_call"

        return "fold" if "fold" in legal else "check_call"


class TrainedTreeBot(Bot):
    """Pure player-imitation tree: no CFR policy and no equity-based overrides."""
    def __init__(self, name, strategy_name, player_count):
        super().__init__(name)
        try:
            import joblib
        except ImportError as exc:
            raise RuntimeError("Install dependencies: pip install scikit-learn pandas joblib") from exc
        self.strategy_name = strategy_name
        self.strategy_key = strategy_key(strategy_name)
        self.models = {}
        incompatible = []
        for count in (2, 3):
            path = Path("trained_strategies") / f"{self.strategy_key}_{count}p.joblib"
            if path.exists():
                payload = joblib.load(path)
                schema_version = int(payload.get("feature_schema_version", 0))
                if schema_version != FEATURE_SCHEMA_VERSION:
                    incompatible.append(f"{path.name}: schema {schema_version} (needs {FEATURE_SCHEMA_VERSION})")
                    continue
                if list(payload.get("features", [])) != list(FEATURE_COLUMNS):
                    incompatible.append(f"{path.name}: feature-column contract differs")
                    continue
                self.models[count] = payload
        if not self.models:
            reason = (" Incompatible files: " + "; ".join(incompatible) + ".") if incompatible else ""
            raise FileNotFoundError(
                f"No compatible models for {strategy_name!r}. Expected "
                f"trained_strategies/{self.strategy_key}_2p.joblib and/or "
                f"trained_strategies/{self.strategy_key}_3p.joblib; run train_tree.py first."
                + reason
            )
        if incompatible:
            print("Ignoring incompatible stale tree model(s): " + "; ".join(incompatible))

    def _decision_row(self, obs, opponents, opponent_raise_counts, n):
        hero = int(obs.get("seat", 0))
        aggressor = obs.get("preflop_aggressor")
        closer = obs.get("preflop_closer")
        last_aggressor = obs.get("last_aggressor")
        street = "preflop" if obs.get("round_index", 0) == 0 else "postflop"
        private = (obs.get("private_card") or "?")[0].upper()
        board_code = obs.get("board") or "none"
        board = board_code[0].upper() if board_code != "none" else "none"
        stacks = obs.get("stacks", [])
        opponent_positions = obs.get("opponent_positions", {})
        opponent_stacks = [int(stacks[s]) if s < len(stacks) else 0 for s in opponents]
        opponent_stacks += [0] * max(0, 2 - len(opponent_stacks))
        hero_stack = int(obs.get("stack", 0))
        effective_stack = min([hero_stack] + opponent_stacks[:len(opponents)]) if opponents else hero_stack
        pot = max(1, int(obs.get("pot", 1)))
        to_call = max(0, int(obs.get("to_call", 0)))
        street_bets = [int(x) for x in obs.get("street_bets", [])]
        current_bet = max(street_bets, default=0)
        min_raise_to = int(obs.get("min_raise_to", current_bet))
        max_raise_to = int(obs.get("max_raise_to", current_bet))
        history = obs.get("action_history", [])
        round_name = obs.get("round", "Preflop")
        raise_count = int(obs.get("raise_count_this_street", sum(
            1 for e in history
            if e.get("round") == round_name and str(e.get("action", "")).lower() in ("bet", "raise")
        )))
        preflop_actions = int(obs.get("preflop_action_count", sum(
            1 for e in history
            if e.get("round") == "Preflop" and e.get("type", "action") == "action"
        )))
        last_raise_size = int(obs.get("last_raise_size", 2 if street == "preflop" else 4))
        base = {
            # All original features remain in the model's feature frame.
            "street": street,
            "private_rank": private,
            "board_rank": board,
            "position": obs.get("position", "middle"),
            "bet_level": obs.get("bet_level", "not_facing_bet"),
            "last_aggressor": "none" if last_aggressor is None else ("hero" if int(last_aggressor) == hero else "opponent"),
            "preflop_aggressor": "none" if aggressor is None else ("hero" if int(aggressor) == hero else "opponent"),
            "preflop_closer": "none" if closer is None else ("hero" if int(closer) == hero else "opponent"),
            "num_active": str(n),
            "made_pair": str(bool(street == "postflop" and private == board)),
            "opp1_position": opponent_positions.get(str(opponents[0]), "none") if len(opponents) > 0 else "none",
            "opp2_position": opponent_positions.get(str(opponents[1]), "none") if len(opponents) > 1 else "none",
            "pot": pot,
            "hero_stack": hero_stack,
            "opp1_stack": opponent_stacks[0],
            "opp2_stack": opponent_stacks[1],
            "spr": effective_stack / pot,
            "bet_to_pot": to_call / pot,
            "call_price": to_call / max(1, pot + to_call),
            "preflop_pot": int(obs.get("preflop_pot", pot)),
            "equity": estimate_leduc_equity(obs.get("private_card"), obs.get("board"), opponent_raise_counts),
            "opponent_raises": int(sum(opponent_raise_counts)),
        }
        context = {
            "min_raise_increment": max(0, min_raise_to - current_bet),
            "max_raise_increment": max(0, max_raise_to - current_bet),
            "raise_count_this_street": raise_count,
            "preflop_action_count": preflop_actions,
            "dealer_distance": int(obs.get("dealer_distance", 0)),
            "last_raise_size": last_raise_size,
            "can_fold": "fold" in obs.get("legal_actions", []),
            "can_raise": "raise" in obs.get("legal_actions", []),
            "ante": ANTE,
        }
        return extend_features(base, context)

    @staticmethod
    def _history_opponent_raise_counts(obs, opponents):
        counts = {seat: 0 for seat in opponents}
        for event in obs.get("action_history", []):
            if str(event.get("action", "")).lower() in ("bet", "raise"):
                seat = int(event.get("player", -1))
                if seat in counts:
                    counts[seat] += 1
        return [counts[seat] for seat in opponents]

    def choose_action(self, obs):
        import pandas as pd
        legal = obs.get("legal_actions", [])
        if not legal:
            return "check_call"
        hero = int(obs.get("seat", 0))
        opponents = sorted(int(k) for k in obs.get("opponent_positions", {}))
        player_count = max(2, len(opponents) + 1)
        model = self.models.get(player_count) or self.models.get(3) or self.models.get(2)
        if model is None:
            return "check_call"

        opponent_raise_counts = self._history_opponent_raise_counts(obs, opponents)
        row = self._decision_row(obs, opponents, opponent_raise_counts, player_count)
        frame = pd.DataFrame([{col: row[col] for col in model["features"]}], columns=model["features"])
        # The model controls whether to choose the most likely action (mode)
        # or sample from the leaf distribution (sample). Both are trained and
        # cross-validated using the matching runtime decision rule.
        action_pipe = model["pipeline"]
        prediction_mode = str(model.get("prediction_mode", "sample")).lower()
        action_smoothing = float(model.get(
            "action_probability_smoothing",
            model.get("probability_smoothing", 2.0),
        ))
        action_probabilities = smoothed_tree_predict_proba(
            action_pipe, frame, alpha=action_smoothing
        )[0]
        if prediction_mode == "mode":
            # Deterministic imitation: choose the most likely recorded action
            # in the matching tree leaf. This maximizes per-decision exact-match
            # probability; use --prediction-mode sample during training to
            # reproduce mixed action frequencies instead.
            best_index = max(
                range(len(action_probabilities)),
                key=lambda i: float(action_probabilities[i]),
            )
            prediction = str(action_pipe.classes_[best_index])
        else:
            prediction = str(random.choices(
                list(action_pipe.classes_), weights=action_probabilities, k=1
            )[0])

        # This is imitation: do not replace the user's learned action with an
        # equity heuristic. Only enforce the engine's legal-action contract.
        if prediction == "fold":
            return "fold" if "fold" in legal else "check_call"
        if prediction != "raise" or "raise" not in legal:
            return "check_call"

        size_model = model.get("size_model")
        if size_model is not None:
            size_smoothing = float(model.get(
                "size_probability_smoothing",
                model.get("probability_smoothing", 2.0),
            ))
            size_probabilities = smoothed_tree_predict_proba(
                size_model, frame, alpha=size_smoothing
            )[0]
            if prediction_mode == "mode":
                best_size_index = max(
                    range(len(size_probabilities)),
                    key=lambda i: float(size_probabilities[i]),
                )
                size = str(size_model.classes_[best_size_index])
            else:
                size = str(random.choices(
                    list(size_model.classes_), weights=size_probabilities, k=1
                )[0])
        else:
            size = str(model.get("size_default", "medium"))
        minimum = int(obs.get("min_raise_to", 1))
        maximum = int(obs.get("max_raise_to", minimum))
        street_bets = [int(x) for x in obs.get("street_bets", [])]
        current_bet = max(street_bets, default=0)
        if size == "all_in":
            target = maximum
        else:
            # Discrete representative actions; actual legal minimum/maximum
            # are respected, including short all-in raises.
            defaults = {"small": 0.25, "medium": 0.75, "large": 1.25, "overbet": 2.00}
            representatives = model.get("size_representatives", {})
            fraction = float(representatives.get(size, defaults.get(size, 1.00)))
            requested_increment = max(1, int(round(max(1, int(obs.get("pot", 1))) * fraction)))
            target = min(maximum, max(minimum, current_bet + requested_increment))
        if target <= current_bet:
            return "check_call"
        return {"action": "raise", "target": target}


class LeducHand:
    """Small no-limit Leduc engine, independent of external poker engines."""

    def __init__(self, stacks: list[int], names: list[str], dealer_button: int,
                 seed: int | None = None, bot_types: dict[int, str] | None = None):
        self.starting_stacks = list(stacks)
        self.stacks = list(stacks)
        self.names = list(names)
        self.bot_types = dict(bot_types or {})
        self.player_count = len(stacks)
        self.dealer_button = dealer_button % self.player_count
        self.rng = random.Random(seed)
        self.hand_id = str(uuid.uuid4())
        self.started_at = utc_now()
        self.finished_at: str | None = None

        deck = [(rank, suit) for rank in RANKS for suit in SUITS]
        self.rng.shuffle(deck)
        self.deck = deck
        self.hole_cards: list[tuple[str, str] | None] = [None] * self.player_count
        self.board: tuple[str, str] | None = None
        self.in_hand = [stack >= ANTE for stack in self.stacks]
        self.folded = [False] * self.player_count
        self.participants = [i for i, playing in enumerate(self.in_hand) if playing]
        if len(self.participants) < 2:
            raise ValueError("At least two players need a positive stack to start a hand.")

        # Deal one private card to each participating seat in clockwise order.
        deal_order = self._clockwise_from(self.dealer_button, self.participants)
        for seat in deal_order:
            self.hole_cards[seat] = self.deck.pop()

        self.total_contrib = [0] * self.player_count
        for seat in self.participants:
            self._pay(seat, min(ANTE, self.stacks[seat]))
        self.street_bets = [0] * self.player_count
        self.round_index = 0
        self.last_raise_size = self.bet_size
        self.raise_rights = set(self._can_act_seats())
        self.pending = set(self._can_act_seats())
        self.actor_index: int | None = self._next_pending(self.dealer_button)
        self.events: list[dict] = []
        self.finished = False
        self.showdown_revealed = False
        self.winner_seats: list[int] = []
        self.payouts = [0] * self.player_count
        self.finish_reason = ""
        self._maybe_skip_betting()

    @property
    def pot(self) -> int:
        return sum(self.total_contrib)

    @property
    def live_seats(self) -> list[int]:
        return [i for i in range(self.player_count) if self.in_hand[i] and not self.folded[i]]

    @property
    def bet_size(self) -> int:
        return SMALL_BET if self.round_index == 0 else BIG_BET

    @property
    def round_name(self) -> str:
        return "Preflop" if self.round_index == 0 else "Public card"

    @property
    def current_bet(self) -> int:
        return max((self.street_bets[i] for i in self.participants), default=0)

    @property
    def to_call(self) -> int:
        if self.actor_index is None:
            return 0
        return max(0, self.current_bet - self.street_bets[self.actor_index])

    def _clockwise_from(self, seat: int, allowed: list[int] | set[int]) -> list[int]:
        allowed_set = set(allowed)
        return [((seat + step) % self.player_count) for step in range(1, self.player_count + 1)
                if ((seat + step) % self.player_count) in allowed_set]

    def _next_pending(self, after_seat: int) -> int | None:
        if not self.pending:
            return None
        order = self._clockwise_from(after_seat, self.pending)
        return order[0] if order else None

    def _can_act_seats(self) -> list[int]:
        return [i for i in self.participants if self.in_hand[i] and not self.folded[i] and self.stacks[i] > 0]

    def _pay(self, seat: int, amount: int) -> int:
        paid = min(max(0, amount), self.stacks[seat])
        self.stacks[seat] -= paid
        self.total_contrib[seat] += paid
        return paid

    def legal_actions(self, seat: int | None = None) -> list[str]:
        if self.finished or self.actor_index is None:
            return []
        seat = self.actor_index if seat is None else seat
        if seat != self.actor_index:
            return []
        actions = ["check_call"]
        due = max(0, self.current_bet - self.street_bets[seat])
        if due > 0:
            actions.append("fold")
        max_target = self.max_raise_to(seat)
        # A player may make an under-minimum raise only by putting their entire
        # remaining stack in; such a short all-in does not reopen raising rights.
        if seat in self.raise_rights and len(self._can_act_seats()) >= 2 and max_target > self.current_bet:
            actions.append("raise")
        return actions

    def raise_target(self, seat: int | None = None) -> int:
        return self.min_raise_to(seat)

    def min_raise_to(self, seat: int | None = None) -> int:
        if self.current_bet == 0:
            return self.bet_size
        return self.current_bet + self.last_raise_size

    def max_raise_to(self, seat: int | None = None) -> int:
        if seat is None:
            seat = self.actor_index if self.actor_index is not None else 0
        return self.street_bets[seat] + self.stacks[seat]

    def observation_for(self, seat: int) -> dict:
        legal = self.legal_actions(seat)
        return {
            "seat": seat,
            "name": self.names[seat],
            "round": self.round_name,
            "round_index": self.round_index,
            "private_card": card_code(self.hole_cards[seat]),
            "board": card_code(self.board),
            "made_pair": bool(self.board is not None and self.hole_cards[seat] is not None and self.hole_cards[seat][0] == self.board[0]),
            "pot": self.pot,
            "stack": self.stacks[seat],
            "stacks": list(self.stacks),
            "street_bets": list(self.street_bets),
            "total_contributions": list(self.total_contrib),
            "folded": list(self.folded),
            "in_hand": list(self.in_hand),
            "legal_actions": legal,
            "to_call": max(0, self.current_bet - self.street_bets[seat]),
            "raise_target": self.raise_target(seat),
            "min_raise_to": self.min_raise_to(seat),
            "max_raise_to": self.max_raise_to(seat),
            "action_history": [event for event in self.events if event.get("type") == "action"],
            "live_opponents": max(0, len(self.live_seats) - 1),
            "position": self._position_name(seat),
            "opponent_positions": {str(other): self._position_name(other) for other in self.live_seats if other != seat},
            "last_aggressor": self._last_aggressor_for_round(),
            "bet_level": self._bet_level_for_seat(seat),
            "preflop_aggressor": self._preflop_aggressor(),
            "preflop_closer": self._preflop_closer(),
            "preflop_pot": self._preflop_pot(),
            "spr": self._effective_stack(seat) / max(1, self.pot),
            "ante": ANTE,
            "last_raise_size": self.last_raise_size,
            "dealer_distance": self._clockwise_from(self.dealer_button, self.participants).index(seat)
                if seat in self._clockwise_from(self.dealer_button, self.participants) else 0,
            "raise_count_this_street": sum(
                1 for event in self.events
                if event.get("type") == "action" and event.get("round") == self.round_name
                and event.get("action") in ("bet", "raise")
            ),
            "preflop_action_count": sum(
                1 for event in self.events
                if event.get("type") == "action" and event.get("round") == "Preflop"
            ),
        }

    def _effective_stack(self, seat: int) -> int:
        opponents = [self.stacks[i] for i in self.live_seats if i != seat]
        return min([self.stacks[seat]] + opponents) if opponents else self.stacks[seat]

    def _last_aggressor_for_round(self):
        for event in reversed(self.events):
            if event.get("type") == "action" and event.get("round") == self.round_name and event.get("action") in ("bet", "raise"):
                return event.get("player")
        return None


    def _bet_level_for_seat(self, seat):
        due=max(0,self.current_bet-self.street_bets[seat])
        if due==0: return "not_facing_bet"
        aggressions=sum(1 for e in self.events if e.get("type")=="action" and e.get("round")==self.round_name and e.get("action") in ("bet","raise"))
        return {1:"opening_bet",2:"2-bet",3:"3-bet"}.get(aggressions,"4-bet_plus")

    def _preflop_aggressor(self):
        for event in reversed(self.events):
            if event.get("type") == "action" and event.get("round") == "Preflop" and event.get("action") in ("bet", "raise"):
                return event.get("player")
        return None


    def _preflop_closer(self):
        actions = [e for e in self.events if e.get("type") == "action" and e.get("round") == "Preflop"]
        return actions[-1].get("player") if actions else None


    def _preflop_pot(self):
        if self.board is None:
            return self.pot
        for idx, event in enumerate(self.events):
            if event.get("type") == "board_revealed":
                for prior in reversed(self.events[:idx]):
                    if prior.get("type") == "action" and prior.get("round") == "Preflop":
                        return int(prior.get("pot_after", self.pot))
                return self.pot
        return self.pot



    def _position_name(self, seat: int) -> str:
        order = self._clockwise_from(self.dealer_button, self.participants)
        if seat not in order or len(order) <= 1:
            return "middle"
        index = order.index(seat)
        if index == len(order) - 1:
            return "last"
        if index == 0:
            return "first"
        return "middle"

    def act(self, seat: int, action: str, target: int | None = None) -> dict:
        if self.finished or self.actor_index != seat:
            raise ValueError("Action submitted out of turn.")
        if action not in self.legal_actions(seat):
            raise ValueError(f"Illegal action {action!r}; legal actions are {self.legal_actions(seat)}")

        pot_before = self.pot
        stacks_before = list(self.stacks)
        bets_before = list(self.street_bets)
        round_before = self.round_name
        due = max(0, self.current_bet - self.street_bets[seat])
        action_record: dict = {"action": action}

        if action == "fold":
            self.folded[seat] = True
            self.pending.discard(seat)
            self.raise_rights.discard(seat)
            action_record["paid"] = 0
        elif action == "check_call":
            paid = self._pay(seat, due)
            self.street_bets[seat] += paid
            self.pending.discard(seat)
            self.raise_rights.discard(seat)
            action_record = {"action": "check" if due == 0 else "call", "paid": paid}
        elif action == "raise":
            minimum = self.min_raise_to(seat)
            maximum = self.max_raise_to(seat)
            target = self.raise_target(seat) if target is None else int(target)
            is_short_all_in = target == maximum and target < minimum
            if target > maximum or target <= self.current_bet or (target < minimum and not is_short_all_in):
                raise ValueError(f"Raise-to must be between {minimum} and {maximum} (except a short all-in).")
            old_current_bet = self.current_bet
            paid = self._pay(seat, target - self.street_bets[seat])
            self.street_bets[seat] += paid
            actual_target = self.street_bets[seat]
            raise_increment = actual_target - old_current_bet
            is_full_raise = actual_target >= minimum
            if is_full_raise:
                self.last_raise_size = raise_increment
                # A full raise reopens action for all other active players.
                self.raise_rights = set(s for s in self._can_act_seats() if s != seat)
                self.pending = set(s for s in self._can_act_seats() if s != seat)
            else:
                # Short all-in: anyone now facing a higher price must respond,
                # but previously acted players do not regain raising rights.
                self.raise_rights.discard(seat)
                self.pending.discard(seat)
                self.pending.update(s for s in self._can_act_seats() if self.street_bets[s] < self.current_bet)
            action_record = {
                "action": "bet" if old_current_bet == 0 else "raise",
                "to": actual_target, "paid": paid, "full_raise": is_full_raise,
            }

        self.events.append({
            "seq": len(self.events),
            "type": "action",
            "round": round_before,
            "player": seat,
            "player_name": self.names[seat],
            **action_record,
            "pot_before": pot_before,
            "pot_after": self.pot,
            "stacks_before": stacks_before,
            "stacks_after": list(self.stacks),
            "bets_before": bets_before,
            "bets_after": list(self.street_bets),
        })

        if len(self.live_seats) <= 1:
            self._award_by_fold()
        elif self.pending:
            self.actor_index = self._next_pending(seat)
        else:
            self._finish_betting_round()
        return action_record

    def _finish_betting_round(self) -> None:
        if len(self.live_seats) <= 1:
            self._award_by_fold()
            return
        if self.round_index == 0:
            self.board = self.deck.pop()
            self.events.append({
                "seq": len(self.events), "type": "board_revealed",
                "round": "Public card", "cards": [card_code(self.board)],
            })
            self.round_index = 1
            self.street_bets = [0] * self.player_count
            self.pending = set(self._can_act_seats())
            self.last_raise_size = self.bet_size
            self.raise_rights = set(self._can_act_seats())
            if len(self.pending) < 2:
                self._showdown()
            else:
                self.actor_index = self._next_pending(self.dealer_button)
        else:
            self._showdown()

    def _maybe_skip_betting(self) -> None:
        # This is mainly for very short stacks: no meaningful action round exists
        # if fewer than two players can still wager against one another. Leduc
        # still reveals the public card before resolving hands.
        if len(self.pending) < 2 and len(self.live_seats) > 1:
            if self.board is None:
                self.board = self.deck.pop()
                self.events.append({
                    "seq": len(self.events), "type": "board_revealed",
                    "round": "Public card", "cards": [card_code(self.board)],
                })
                self.round_index = 1
            self._showdown()

    def _hand_strength(self, seat: int) -> tuple[int, int]:
        private = self.hole_cards[seat]
        if private is None or self.board is None:
            return (0, 0)
        if private[0] == self.board[0]:
            return (2, RANK_VALUE[private[0]])  # Pair beats a non-pair.
        return (1, RANK_VALUE[private[0]])

    def _split_amount(self, amount: int, winners: list[int]) -> None:
        if not winners or amount <= 0:
            return
        ordered = self._clockwise_from(self.dealer_button, winners)
        if not ordered:
            ordered = sorted(winners)
        share, remainder = divmod(amount, len(ordered))
        for i in ordered:
            self.stacks[i] += share
            self.payouts[i] += share
        # Any odd chip is awarded clockwise after the dealer/button.
        for i in ordered[:remainder]:
            self.stacks[i] += 1
            self.payouts[i] += 1

    def _showdown(self) -> None:
        if self.finished:
            return
        self.showdown_revealed = True
        self.finish_reason = "showdown"
        live = self.live_seats
        if len(live) == 1:
            self._split_amount(self.pot, live)
            self.winner_seats = live[:]
        else:
            # Tiered contributions implement main/side pots for short all-ins.
            levels = sorted({value for value in self.total_contrib if value > 0})
            previous = 0
            winner_set: set[int] = set()
            for level in levels:
                contributors = [i for i, total in enumerate(self.total_contrib) if total >= level]
                tier = (level - previous) * len(contributors)
                eligible = [i for i in live if self.total_contrib[i] >= level]
                previous = level
                if tier <= 0:
                    continue
                if not eligible:
                    eligible = live[:]
                best = max(self._hand_strength(i) for i in eligible)
                winners = [i for i in eligible if self._hand_strength(i) == best]
                winner_set.update(winners)
                self._split_amount(tier, winners)
            self.winner_seats = sorted(winner_set)
        self._finish()

    def _award_by_fold(self) -> None:
        if self.finished:
            return
        live = self.live_seats
        if len(live) == 1:
            self.finish_reason = "fold"
            self.winner_seats = live[:]
            self._split_amount(self.pot, live)
            self._finish()
        else:
            self._showdown()

    def _finish(self) -> None:
        self.finished = True
        self.actor_index = None
        self.pending.clear()
        self.finished_at = utc_now()

    def log_record(self) -> dict:
        return {
            "schema": SCHEMA,
            "game_id": self.hand_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at or utc_now(),
            "variant": "leduc_holdem",
            "engine": {"name": "LeducHand", "version": "2.0"},
            "rules": {
                "ante": ANTE,
                "minimum_opening_bet_preflop": SMALL_BET,
                "minimum_opening_bet_public_card_round": BIG_BET,
                "betting_structure": "no_limit",
                "raise_cap": None,
                "minimum_raise_rule": "at least the previous full bet/raise increment",
                "short_all_in_below_minimum_allowed": True,
            },
            "dealer_button": self.dealer_button,
            "player_count": len(self.participants),
            "players": [
                {
                    "seat": i,
                    "name": self.names[i],
                    # In normal GUI play seat 0 is human; in batch mode
                    # bot_types also contains seat 0, so preserve that fact.
                    "kind": "bot" if i in self.bot_types else "human",
                    "bot_type": self.bot_types.get(i),
                    "participated": i in self.participants,
                    "starting_stack": self.starting_stacks[i],
                    "final_stack": self.stacks[i],
                    "net": self.stacks[i] - self.starting_stacks[i],
                    "hole_cards": card_code(self.hole_cards[i]),
                    "folded": self.folded[i],
                    "contributed": self.total_contrib[i],
                    "paid_out": self.payouts[i],
                }
                for i in range(self.player_count)
            ],
            "board": card_code(self.board),
            "events": self.events,
            "result": {
                "pot": self.pot,
                "reason": self.finish_reason,
                "winner_seats": self.winner_seats,
                "winner_names": [self.names[i] for i in self.winner_seats],
                "final_stacks": self.stacks,
                "payoffs": [self.stacks[i] - self.starting_stacks[i] for i in range(self.player_count)],
            },
        }


def append_jsonl(path: str, record: dict) -> None:
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n")


def print_player_session_summary(records: list[dict], log_path: Path) -> None:
    """Print hands played and cumulative net chips by exact player display name."""
    totals: dict[str, dict[str, int]] = {}

    # The JSONL records are hand-level snapshots. Sum each player's per-hand
    # net (final stack minus starting stack); do not compare only the first
    # and last stack because players may bust and later sit out.
    for record in records:
        for player in record.get("players", []):
            if not isinstance(player, dict):
                continue
            if player.get("participated", True) is False:
                continue

            name = str(player.get("name") or f"Seat {player.get('seat', '?')}")
            try:
                starting = int(player.get("starting_stack", 0))
                final = int(player.get("final_stack", starting))
                net = int(player.get("net", final - starting))
            except (TypeError, ValueError):
                continue

            if name not in totals:
                totals[name] = {"hands": 0, "net": 0}
            totals[name]["hands"] += 1
            totals[name]["net"] += net

    print("\n" + "=" * 66)
    print(f"SESSION RESULTS  |  {log_path}")
    print("=" * 66)

    if not totals:
        print("No completed hands with participating players were found.")
        print("=" * 66 + "\n")
        return

    name_width = min(36, max(8, max(len(name) for name in totals)))
    hands_width = 8
    net_width = 16
    border = f"+{'-' * (name_width + 2)}+{'-' * (hands_width + 2)}+{'-' * (net_width + 2)}+"
    print(border)
    print(
        f"| {'PLAYER':<{name_width}} | {'HANDS':>{hands_width}} | "
        f"{'NET CHIPS':>{net_width}} |"
    )
    print(border)

    for name, values in sorted(totals.items(), key=lambda item: (-item[1]["hands"], item[0].casefold())):
        shown_name = name if len(name) <= name_width else name[:name_width - 1] + "…"
        net = values["net"]
        net_text = f"{net:+,}"
        print(
            f"| {shown_name:<{name_width}} | {values['hands']:>{hands_width},} | "
            f"{net_text:>{net_width}} |"
        )

    print(border)
    print("Net chips = sum of (final stack − starting stack) across played hands.")
    print("=" * 66 + "\n")


class PokerTableWidget(QWidget):
    """Custom-painted oval felt table, seats, cards, pot, and stacks."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(620, 500)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.hand: LeducHand | None = None
        self.names: list[str] = []

    def set_hand(self, hand: LeducHand | None, names: list[str]) -> None:
        self.hand = hand
        self.names = names
        self.update()

    def _draw_card(self, p: QPainter, x: float, y: float, card: tuple[str, str] | None,
                   face_up: bool, w: float = 48, h: float = 68) -> None:
        rect = QRectF(x, y, w, h)
        p.setPen(QPen(QColor("#e1e6e9"), 1.2))
        if face_up and card is not None:
            p.setBrush(QColor("#f7f4eb"))
            p.drawRoundedRect(rect, 5, 5)
            color = QColor("#d94b55") if card[1] in RED_SUITS else QColor("#17232c")
            p.setPen(color)
            p.setFont(QFont("DejaVu Sans", max(10, int(w * 0.28)), QFont.Weight.Bold))
            p.drawText(QRectF(x + 5, y + 4, w - 10, 25), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, card[0])
            p.setFont(QFont("DejaVu Sans", max(14, int(w * 0.39)), QFont.Weight.Normal))
            p.drawText(rect.adjusted(0, 10, -2, -4), Qt.AlignmentFlag.AlignCenter, SUIT_GLYPHS[card[1]])
        else:
            p.setBrush(QColor("#182b4a"))
            p.drawRoundedRect(rect, 5, 5)
            inner = rect.adjusted(5, 5, -5, -5)
            p.setPen(QPen(QColor("#7d9bc2"), 1.0))
            p.setBrush(QColor("#233e64"))
            p.drawRoundedRect(inner, 3, 3)
            p.setPen(QPen(QColor("#a8bdd8"), 0.75))
            for i in range(3):
                off = 7 + i * 8
                p.drawLine(QPointF(x + off, y + 8), QPointF(x + w - 6, y + h - off))
                p.drawLine(QPointF(x + 6, y + off), QPointF(x + w - off, y + h - 6))

    def _seat_centres(self, count: int, w: float, h: float) -> dict[int, tuple[float, float]]:
        if count == 2:
            return {0: (w * 0.50, h * 0.80), 1: (w * 0.50, h * 0.22)}
        return {0: (w * 0.50, h * 0.80), 1: (w * 0.24, h * 0.29), 2: (w * 0.76, h * 0.29)}

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        p.fillRect(self.rect(), QColor("#10181d"))

        # Outer rail and green felt.
        outer = QRectF(28, 28, w - 56, h - 56)
        rail_grad = QLinearGradient(outer.topLeft(), outer.bottomRight())
        rail_grad.setColorAt(0.0, QColor("#79583a"))
        rail_grad.setColorAt(0.45, QColor("#3e281a"))
        rail_grad.setColorAt(1.0, QColor("#1c130f"))
        p.setPen(QPen(QColor("#aa8656"), 2.4))
        p.setBrush(QBrush(rail_grad))
        p.drawEllipse(outer)

        felt = outer.adjusted(17, 16, -17, -16)
        felt_grad = QLinearGradient(felt.topLeft(), felt.bottomRight())
        felt_grad.setColorAt(0.0, QColor("#167b5a"))
        felt_grad.setColorAt(0.48, QColor("#0d6348"))
        felt_grad.setColorAt(1.0, QColor("#07412f"))
        p.setPen(QPen(QColor("#3b9b76"), 1.5))
        p.setBrush(QBrush(felt_grad))
        p.drawEllipse(felt)
        p.setPen(QPen(QColor(220, 232, 217, 45), 1.0, Qt.PenStyle.DashLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(felt.adjusted(14, 14, -14, -14))

        hand = self.hand
        if hand is None:
            p.setPen(QColor("#dce9e2"))
            p.setFont(QFont("DejaVu Sans", 20, QFont.Weight.Bold))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "LEDUC HOLD'EM")
            p.end()
            return

        # Central pot and public card area.
        centre_x = w / 2
        centre_y = h * 0.49
        p.setPen(QColor("#d9e8df"))
        p.setFont(QFont("DejaVu Sans", 10, QFont.Weight.DemiBold))
        street_label = "PRE-FLOP · 2 CHIP BET" if hand.round_index == 0 else "PUBLIC CARD · 4 CHIP BET"
        p.drawText(QRectF(centre_x - 170, centre_y - 92, 340, 22), Qt.AlignmentFlag.AlignCenter, street_label)
        p.setPen(QColor("#f4e3b4"))
        p.setFont(QFont("DejaVu Sans", 15, QFont.Weight.Bold))
        p.drawText(QRectF(centre_x - 150, centre_y - 69, 300, 26), Qt.AlignmentFlag.AlignCenter, f"POT  {money(hand.pot)}")

        board_card = hand.board
        if board_card is not None:
            self._draw_card(p, centre_x - 24, centre_y - 31, board_card, True, 48, 68)
        else:
            # Empty board-card slot signals the forthcoming public card.
            slot = QRectF(centre_x - 24, centre_y - 31, 48, 68)
            p.setPen(QPen(QColor(230, 242, 233, 110), 1.1, Qt.PenStyle.DashLine))
            p.setBrush(QColor(5, 28, 22, 35))
            p.drawRoundedRect(slot, 5, 5)
            p.setPen(QColor(215, 231, 220, 160))
            p.setFont(QFont("DejaVu Sans", 9))
            p.drawText(slot, Qt.AlignmentFlag.AlignCenter, "BOARD")

        centres = self._seat_centres(len(self.names), w, h)
        for seat, (cx, cy) in centres.items():
            participating = hand.in_hand[seat]
            folded = hand.folded[seat]
            current = seat == hand.actor_index and not hand.finished
            panel = QRectF(cx - 105, cy - 38, 210, 76)
            if current:
                border = QColor("#e9c66a")
                fill = QColor("#203b32")
                pen_width = 2.6
            elif seat == 0:
                border = QColor("#63c8a0")
                fill = QColor("#162c27")
                pen_width = 1.7
            else:
                border = QColor("#57786a")
                fill = QColor("#172925")
                pen_width = 1.2
            p.setPen(QPen(border, pen_width))
            p.setBrush(fill)
            p.drawRoundedRect(panel, 11, 11)

            if not participating:
                status = "OUT"
            elif folded:
                status = "FOLDED"
            elif hand.stacks[seat] == 0:
                status = "ALL-IN"
            elif current:
                status = "YOUR TURN" if seat == 0 else "ACTING"
            elif hand.finished and seat in hand.winner_seats:
                status = "WINNER"
            else:
                status = "IN HAND"

            p.setPen(QColor("#e9eee9"))
            p.setFont(QFont("DejaVu Sans", 10, QFont.Weight.Bold))
            p.drawText(QRectF(panel.x() + 59, panel.y() + 7, 142, 18), Qt.AlignmentFlag.AlignLeft, self.names[seat][:19])
            p.setPen(QColor("#b9ccc2"))
            p.setFont(QFont("DejaVu Sans", 8, QFont.Weight.Medium))
            p.drawText(QRectF(panel.x() + 59, panel.y() + 26, 142, 15), Qt.AlignmentFlag.AlignLeft, status)
            p.setPen(QColor("#f0dba7"))
            p.setFont(QFont("DejaVu Sans", 9, QFont.Weight.DemiBold))
            p.drawText(QRectF(panel.x() + 59, panel.y() + 44, 142, 17), Qt.AlignmentFlag.AlignLeft,
                       f"Stack {money(hand.stacks[seat])}   Bet {money(hand.street_bets[seat])}")

            # Keep opponent private cards hidden except at a live showdown.
            # Reveal every dealt hole card when the hand ends, including after a fold.
            show = seat == 0 or hand.finished
            card = hand.hole_cards[seat]
            self._draw_card(p, panel.x() + 10, panel.y() + 8, card, show, 40, 59)

            # Dealer/button marker.
            if seat == hand.dealer_button:
                p.setPen(QPen(QColor("#f7e5ad"), 1.0))
                p.setBrush(QColor("#e1bf6b"))
                p.drawEllipse(QRectF(panel.right() - 15, panel.top() - 10, 21, 21))
                p.setPen(QColor("#3b2b14"))
                p.setFont(QFont("DejaVu Sans", 8, QFont.Weight.Bold))
                p.drawText(QRectF(panel.right() - 15, panel.top() - 10, 21, 21), Qt.AlignmentFlag.AlignCenter, "D")

        # A small rules note on felt, far from the center cards.
        p.setPen(QColor(221, 235, 225, 150))
        p.setFont(QFont("DejaVu Sans", 8))
        p.drawText(QRectF(centre_x - 210, h - 78, 420, 18), Qt.AlignmentFlag.AlignCenter,
                   "J / Q / K · pair beats high card · no-limit betting")
        p.end()


class HistoryReplayDialog(QDialog):
    """Minimal JSONL hand browser with step-by-step action replay."""

    def __init__(self, log_path: str, parent=None, alternate_log: str | None = None):
        super().__init__(parent)
        self.log_path = Path(log_path).expanduser()
        self.primary_log = self.log_path
        self.alternate_log = Path(alternate_log).expanduser() if alternate_log else None
        self.records: list[dict] = []
        self.all_records: list[dict] = []
        self.current_record: dict | None = None
        self.history_decisions = []
        self.current_history_models: dict[str, ActionFrequencyModel] = {}
        self.current_history_population: ActionFrequencyModel | None = None
        self.history_model_error: str | None = None
        self.event_step = 0  # Number of events applied; 0 means before first action.
        self.play_timer = QTimer(self)
        self.play_timer.setInterval(650)
        self.play_timer.timeout.connect(self._play_next)
        self.setWindowTitle("Hand History / Replay")
        self.resize(1050, 690)
        self._build_ui()
        self._load_records()

    def _change_source(self, index: int) -> None:
        selected=self.source_combo.currentData()
        if selected:
            self.log_path=Path(selected).expanduser()
            self._load_records()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)
        heading_row = QHBoxLayout()
        heading = QLabel("HAND HISTORY / REPLAY")
        heading.setStyleSheet("font-size: 15px; font-weight: 800;")
        heading_row.addWidget(heading)
        heading_row.addStretch(1)
        self.source_combo = QComboBox()
        self.source_combo.addItem(f"Current log: {self.primary_log}", str(self.primary_log))
        if self.alternate_log:
            self.source_combo.addItem(f"Batch log: {self.alternate_log}", str(self.alternate_log))
        self.source_combo.currentIndexChanged.connect(self._change_source)
        heading_row.addWidget(self.source_combo)
        heading_row.addWidget(QLabel("Min pot:"))
        self.min_pot_spin=QSpinBox(); self.min_pot_spin.setRange(0,100000000); self.min_pot_spin.setValue(0)
        self.min_pot_spin.valueChanged.connect(self._apply_pot_filter)
        heading_row.addWidget(self.min_pot_spin)
        root.addLayout(heading_row)

        body = QHBoxLayout()
        self.hand_list = QListWidget()
        self.hand_list.setMinimumWidth(250)
        self.hand_list.currentRowChanged.connect(self._select_hand)
        body.addWidget(self.hand_list, 0)

        right = QVBoxLayout()
        self.summary = QLabel("Select a hand to replay.")
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet(
            "background:#172229; border:1px solid #293b43; "
            "border-radius:8px; padding:10px;"
        )
        right.addWidget(self.summary)
        self.event_view = QTextEdit()
        self.event_view.setReadOnly(True)
        self.event_view.setMinimumHeight(350)
        right.addWidget(self.event_view, 1)

        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.setRange(0, 0)
        self.timeline.valueChanged.connect(self._set_step)
        right.addWidget(self.timeline)

        controls = QHBoxLayout()
        self.prev_button = QPushButton("◀ Previous action")
        self.play_button = QPushButton("Play")
        self.next_button = QPushButton("Next action ▶")
        self.reload_button = QPushButton("Reload file")
        self.prev_button.clicked.connect(self._previous)
        self.play_button.clicked.connect(self._toggle_play)
        self.next_button.clicked.connect(self._next)
        self.reload_button.clicked.connect(self._load_records)
        controls.addWidget(self.prev_button)
        controls.addWidget(self.play_button)
        controls.addWidget(self.next_button)
        controls.addStretch(1)
        controls.addWidget(self.reload_button)
        right.addLayout(controls)
        body.addLayout(right, 1)
        root.addLayout(body, 1)

    def _load_records(self) -> None:
        was_playing = self.play_timer.isActive()
        self.play_timer.stop()
        self.play_button.setText("Play")
        self.records = []
        self.all_records = []
        self.history_decisions = []
        self.current_history_models = {}
        self.current_history_population = None
        self.hand_list.clear()
        self.current_record = None
        self.event_view.clear()

        if not self.log_path.exists():
            self.summary.setText(
                f"No history file found at:\n{self.log_path}\n\n"
                "Play and finish a hand to create the JSONL log."
            )
            self._enable_controls(False)
            return

        malformed = 0
        try:
            self.history_decisions, _ = load_decisions(self.log_path)
            with self.log_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict) and isinstance(obj.get("events"), list):
                            self.records.append(obj)
                        else:
                            malformed += 1
                    except json.JSONDecodeError:
                        malformed += 1
        except OSError as exc:
            self.history_model_error = str(exc)
            self.summary.setText(f"Could not read history file:\n{exc}")
            self._enable_controls(False)
            return
        except ValueError as exc:
            self.history_model_error = str(exc)
            self.history_decisions = []
        else:
            self.history_model_error = None

        # Newest first in the selector; each record retains chronological events.
        self.records.reverse()
        self.all_records=list(self.records)

        # Every time History is opened (or Reload file is pressed), print a
        # cumulative session table for every distinct human/bot display name.
        print_player_session_summary(self.records, self.log_path)

        self._apply_pot_filter()

        if malformed:
            self.summary.setText(
                f"Loaded {len(self.records)} hands. Skipped {malformed} malformed line(s)."
            )
        elif not self.records:
            self.summary.setText("The history file exists but contains no completed hands.")
        else:
            self.summary.setText(f"Loaded {len(self.records)} completed hands. Select one to replay.")

        self._enable_controls(bool(self.records))

    def _apply_pot_filter(self, *args) -> None:
        if not hasattr(self, "hand_list"):
            return
        threshold=self.min_pot_spin.value() if hasattr(self,"min_pot_spin") else 0
        filtered=[r for r in self.all_records if int(r.get("result",{}).get("pot",0))>=threshold]
        self.records=filtered
        self.hand_list.clear()
        for i,record in enumerate(self.records):
            result=record.get("result",{}); winners=", ".join(result.get("winner_names",[])) or "Unknown result"
            started=str(record.get("started_at",""))[:19].replace("T"," ")
            self.hand_list.addItem(f"Hand {i+1:04d} · pot {result.get('pot',0)} · {started}\n{winners}")
        if self.records:
            self.hand_list.setCurrentRow(0)
            self._enable_controls(True)
        else:
            self.current_record=None
            self.event_view.clear()
            self.summary.setText(f"No hands have a final pot >= {threshold}.")
            self._enable_controls(False)

    def _enable_controls(self, enabled: bool) -> None:
        self.hand_list.setEnabled(enabled)
        self.timeline.setEnabled(enabled)
        self.prev_button.setEnabled(enabled)
        self.play_button.setEnabled(enabled)
        self.next_button.setEnabled(enabled)

    def _select_hand(self, row: int) -> None:
        self.play_timer.stop()
        self.play_button.setText("Play")
        if row < 0 or row >= len(self.records):
            self.current_record = None
            self.event_view.clear()
            return
        self.current_record = self.records[row]
        game_id = str(self.current_record.get("game_id", ""))
        training = [decision for decision in self.history_decisions
                    if decision.game_id != game_id]
        self.current_history_models, _ = fit_personalized_models(training, minimum_hands=50)
        self.current_history_population = ActionFrequencyModel(training)
        events = self.current_record.get("events", [])
        self.timeline.blockSignals(True)
        self.timeline.setRange(0, len(events))
        self.timeline.setValue(0)
        self.timeline.blockSignals(False)
        self.event_step = 0
        self._render_step()

    def _set_step(self, step: int) -> None:
        self.event_step = step
        self._render_step()

    def _previous(self) -> None:
        self.timeline.setValue(max(0, self.timeline.value() - 1))

    def _next(self) -> None:
        self.timeline.setValue(min(self.timeline.maximum(), self.timeline.value() + 1))

    def _toggle_play(self) -> None:
        if not self.current_record:
            return
        if self.play_timer.isActive():
            self.play_timer.stop()
            self.play_button.setText("Play")
        else:
            if self.timeline.value() >= self.timeline.maximum():
                self.timeline.setValue(0)
            self.play_button.setText("Pause")
            self.play_timer.start()

    def _play_next(self) -> None:
        if self.timeline.value() >= self.timeline.maximum():
            self.play_timer.stop()
            self.play_button.setText("Play")
            return
        self.timeline.setValue(self.timeline.value() + 1)

    def _history_range_snapshot(self, record: dict, prefix: list[dict], board: str | None) -> list[str]:
        if not prefix:
            return ["No actions yet."]
        players = record.get("players", [])
        by_seat = {int(player.get("seat", index)): player
                   for index, player in enumerate(players)}
        participants = [seat for seat, player in by_seat.items()
                        if player.get("participated", True)]
        lines = []
        for seat in participants:
            event_index = next((index for index in range(len(prefix) - 1, -1, -1)
                                if prefix[index].get("type") == "action"
                                and int(prefix[index].get("player", -1)) == seat), None)
            if event_index is None:
                continue
            player = by_seat.get(seat, {})
            name = str(player.get("name", f"Player {seat}"))
            # Use a named profile when available. Before its 50-hand threshold,
            # use all eligible heads-up examples as a shared starting point.
            model = self.current_history_models.get(name, self.current_history_population)
            if model is None:
                continue
            action = str(prefix[event_index].get("action", "action")).lower()
            amount = prefix[event_index].get("to")
            paid = int(prefix[event_index].get("paid", 0) or 0)
            size_fraction = (int(prefix[event_index].get("paid", 0) or 0)
                             / max(1, int(prefix[event_index].get("pot_before", 1) or 1)))
            action_text = (f"{action} ({size_bucket_detail(size_bucket(size_fraction))})"
                           if action in ("bet", "raise", "all_in") else
                           f"call {paid}" if action in ("call", "check_call") and paid else
                           "check" if action == "check_call" else action)
            # The replay viewer knows seat 0's cards. That card may block the
            # bot's range; a target's own hidden card never enters its estimate.
            known_other_card = (str(by_seat.get(0, {}).get("hole_cards") or "")
                                if seat != 0 else None)
            try:
                prediction = predict_live_action(
                    model, prefix, event_index, int(record.get("dealer_button", 0)),
                    participants, known_other_card, board,
                )
            except (ValueError, KeyError, TypeError):
                continue
            scores = "  ".join(f"{rank} {prediction[rank]['score']:.0%}"
                               for rank in ("J", "Q", "K"))
            lines.append(f"{name} — after {action_text}:  {scores}")
        return lines or ["No player actions to score yet."]

    def _render_step(self) -> None:
        record = self.current_record
        if not record:
            return
        events = record.get("events", [])
        step = min(self.event_step, len(events))
        prefix = events[:step]
        players = record.get("players", [])
        result = record.get("result", {})

        # In a replay, all hole cards are known because the hand is complete.
        roster = []
        starting_pot = 0
        stacks = []
        bets = [0] * len(players)
        for player in players:
            participated = player.get("participated", True)
            ante = 1 if participated else 0
            starting_pot += ante
            stacks.append(max(0, int(player.get("starting_stack", 0)) - ante))
            roster.append(
                f"{player.get('name', 'Player')} — "
                f"{player.get('hole_cards') or 'no card'}"
                f"{' (folded)' if player.get('folded') else ''}"
            )

        pot = starting_pot
        board = None
        for event in prefix:
            if event.get("type") == "board_revealed":
                cards = event.get("cards", [])
                board = cards[0] if cards else board
            if event.get("type") == "action":
                pot = int(event.get("pot_after", pot))
                stacks = list(event.get("stacks_after", stacks))
                bets = list(event.get("bets_after", bets))

        # After the round transition, show the public card only if its reveal
        # event has been reached in the replay timeline.
        board_text = board or "(not revealed yet)"
        if step >= len(events):
            # The last action event is recorded before the pot is paid out.
            # At the completed replay position, show the actual final stacks.
            stacks = [int(player.get("final_stack", stacks[i])) for i, player in enumerate(players)]
            pot = int(result.get("pot", pot))

        title = (
            f"Hand {record.get('game_id', '')[:8]}  ·  step {step}/{len(events)}\n"
            f"Pot: {pot}  ·  Public card: {board_text}\n"
            f"Stacks: " + " | ".join(
                f"{players[i].get('name', i)} {stacks[i]}"
                for i in range(min(len(players), len(stacks)))
            )
        )
        range_lines = self._history_range_snapshot(record, prefix, board)
        self.summary.setText(title + "\n\nPREDICTED RANGES AT THIS STEP\n" + "\n".join(range_lines))

        lines = ["DEALT HOLE CARDS (revealed here because this is a completed hand):"]
        lines.extend(roster)
        lines.append("")
        if step == 0:
            lines.append("▶ Hand start — antes posted; no player action yet.")
        else:
            for idx, event in enumerate(prefix, start=1):
                if event.get("type") == "board_revealed":
                    cards = event.get("cards", [])
                    board_card = cards[0] if cards else "?"
                    lines.append(f"{'▶ ' if idx == step else '  '}PUBLIC CARD REVEALED: {board_card}")
                elif event.get("type") == "action":
                    player_name = event.get("player_name", f"Seat {event.get('player', '?')}")
                    action = str(event.get("action", "action")).upper()
                    if action in ("BET", "RAISE"):
                        detail = f" to {event.get('to', '?')}"
                    elif event.get("paid", 0):
                        detail = f" {event.get('paid')}"
                    else:
                        detail = ""
                    lines.append(
                        f"{'▶ ' if idx == step else '  '}{idx:03d}. {player_name}: "
                        f"{action}{detail}  | pot {event.get('pot_after', '?')}"
                    )
                else:
                    lines.append(f"{'▶ ' if idx == step else '  '}{idx:03d}. {event}")

        if step == len(events):
            lines.extend([
                "", f"RESULT: {', '.join(result.get('winner_names', [])) or 'Unknown'}",
                f"Reason: {result.get('reason', 'unknown')}  · Final pot: {result.get('pot', '?')}",
            ])
        self.event_view.setPlainText("\n".join(lines))
        self.event_view.verticalScrollBar().setValue(
            self.event_view.verticalScrollBar().maximum()
        )


class LeducWindow(QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.player_count = args.players
        self.bot_types = self._parse_bot_types(args)
        self.names = build_player_names(args.nickname, self.bot_types, args.bot_names)
        self.initial_stacks = self._parse_stacks(args)
        self.stacks = list(self.initial_stacks)
        self.dealer_button = 0
        self.hand_number = 0
        self.hand: LeducHand | None = None
        self.bots = {i: self._make_bot(i) for i in range(1, self.player_count)}
        self.bot_timer_pending = False
        self.bot_action_delay_ms = 520
        self._last_logged_hand_id: str | None = None
        self.range_model: ActionFrequencyModel | None = None
        self.population_range_model: ActionFrequencyModel | None = None
        self.personalized_range_models: dict[str, ActionFrequencyModel] = {}
        self.range_player_hands: dict[str, int] = {}
        self.range_model_personalized = False
        self.range_model_error: str | None = None
        self._last_range_board_card: str | None = None
        if self.player_count == 2:
            self._refresh_range_models()

        self.setWindowTitle(f"{APP_NAME} — No-Limit Leduc Hold'em")
        self.resize(1390, 910)
        self.setMinimumSize(980, 650)
        self.setStyleSheet(self._stylesheet())
        self._build_ui()
        self._new_hand(restart=False)

    def _make_bot(self, seat):
        kind = self.bot_types[seat]
        if kind == "heuristic":
            return HeuristicBot(self.names[seat])
        if kind.startswith("tree:"):
            return TrainedTreeBot(self.names[seat], kind[5:], self.player_count)
        return RandomBot(self.names[seat])

    def _refresh_range_models(self) -> None:
        """Reload completed hands and rebuild named-player profiles."""
        try:
            decisions, _ = load_decisions(Path(self.args.log).expanduser())
            models, status = fit_personalized_models(decisions, minimum_hands=50)
            self.population_range_model = ActionFrequencyModel(decisions)
            self.personalized_range_models = models
            self.range_player_hands = {
                name: int(player_status.get("hands", 0))
                for name, player_status in status.items()
            }
            opponent = self.names[1] if self.player_count == 2 else ""
            opponent_status = status.get(opponent, {})
            self.range_model_personalized = opponent_status.get("status") == "fine_tuned"
            self.range_model = (models.get(opponent) if self.range_model_personalized
                                else self.population_range_model)
            self.range_model_error = None
        except (OSError, ValueError) as exc:
            self.range_model_error = str(exc)

    @staticmethod
    def _parse_stacks(args) -> list[int]:
        if args.stacks:
            try:
                values = [int(part.strip()) for part in args.stacks.split(",")]
            except ValueError as exc:
                raise SystemExit("--stacks must be comma-separated integers, e.g. 150,120,180") from exc
            if len(values) != args.players:
                raise SystemExit(f"--stacks requires exactly {args.players} values")
            stacks = values
        else:
            stacks = [args.stack] * args.players
        if any(v < ANTE for v in stacks):
            raise SystemExit(f"Every stack must be at least the ante ({ANTE})")
        return stacks

    @staticmethod
    def _parse_bot_types(args) -> dict[int, str]:
        choices = [normalize_bot_type(part) for part in args.bots.split(",") if part.strip()]
        if not choices or any(not (kind in ("random", "heuristic") or (kind.startswith("tree:") and len(kind) > 5)) for kind in choices):
            raise SystemExit("--bots accepts random, heuristic, or tree:PLAYER_NAME, e.g. --bots tree:Dominik,heuristic")
        needed = args.players - 1
        if len(choices) == 1:
            choices *= needed
        elif len(choices) != needed:
            raise SystemExit(f"--bots needs either one type or exactly {needed} comma-separated types")
        return {i + 1: choices[i] for i in range(needed)}

    @staticmethod
    def _stylesheet() -> str:
        return """
        QMainWindow, QWidget { background: #10181d; color: #e5ece8; font-family: 'Segoe UI', 'Arial'; }
        QLabel { background: transparent; }
        QFrame#Panel { background: #172229; border: 1px solid #293b43; border-radius: 12px; }
        QLabel#Title { color: #f0f5f1; font-size: 23px; font-weight: 800; }
        QLabel#SubTitle { color: #94aaa1; font-size: 11px; }
        QLabel#SectionTitle { color: #d8e8df; font-size: 13px; font-weight: 800; }
        QLabel#StatNumber { color: #f2dca8; font-size: 20px; font-weight: 800; }
        QLabel#Muted { color: #94aaa1; font-size: 11px; }
        QLabel#Status { background: #1d322a; color: #bfe9d3; border: 1px solid #34624e; border-radius: 8px; padding: 9px 11px; font-weight: 700; }
        QPushButton { min-height: 22px; border-radius: 7px; padding: 7px 10px; background: #263740; color: #edf3ef; border: 1px solid #40545d; font-size: 12px; font-weight: 700; }
        QPushButton:hover { background: #344c56; }
        QPushButton:disabled { color: #91a19b; background: #263239; border-color: #405057; }
        QPushButton#FoldButton { background: #7c3540; color: #ffffff; border: 1px solid #c45c68; }
        QPushButton#FoldButton:hover { background: #93424d; }
        QPushButton#CallButton { background: #12664c; color: #ffffff; border: 1px solid #39ad7f; }
        QPushButton#CallButton:hover { background: #18785a; }
        QPushButton#RaiseButton { background: #9a7032; border: 1px solid #e2b962; color: #ffffff; }
        QPushButton#RaiseButton:hover { background: #b7863b; }
        QPushButton#PrimaryButton { background: #1c7557; border: 1px solid #3da37d; }
        QScrollArea { border: none; background: transparent; }
        QScrollArea > QWidget > QWidget { background: transparent; }
        QTextEdit { background: #10191e; color: #c6d4ce; border: 1px solid #293b43; border-radius: 8px; padding: 8px; font-family: Consolas, monospace; font-size: 11px; }
        QScrollBar:vertical { background: #172229; width: 10px; margin: 2px; }
        QScrollBar::handle:vertical { background: #405750; min-height: 22px; border-radius: 4px; }
        """

    def _build_ui(self) -> None:
        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(20, 16, 20, 16)
        outer.setSpacing(13)

        header = QHBoxLayout()
        identity = QVBoxLayout()
        identity.setSpacing(2)
        title = QLabel("LEDUC  /  TABLE")
        title.setObjectName("Title")
        subtitle = QLabel("NO-LIMIT LEDUC  •  UNCAPPED RAISES  •  HIDDEN BOT STYLE VARIATION")
        subtitle.setObjectName("SubTitle")
        identity.addWidget(title)
        identity.addWidget(subtitle)
        header.addLayout(identity)
        header.addItem(QSpacerItem(20, 1, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum))

        self.hand_number_label = QLabel("HAND 001")
        self.hand_number_label.setObjectName("Muted")
        self.hand_number_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.hand_number_label)
        self.history_button = QPushButton("History / Replay")
        self.history_button.clicked.connect(self._open_history)
        header.addWidget(self.history_button)
        self.new_hand_button = QPushButton("New hand  ↻")
        self.new_hand_button.setObjectName("PrimaryButton")
        self.new_hand_button.clicked.connect(self._handle_new_hand_clicked)
        header.addWidget(self.new_hand_button)
        outer.addLayout(header)

        content = QHBoxLayout()
        content.setSpacing(14)
        self.table = PokerTableWidget()
        content.addWidget(self.table, 1)

        sidebar = QVBoxLayout()
        sidebar.setSpacing(12)
        sidebar.setContentsMargins(0, 0, 0, 0)

        stats = QFrame()
        stats.setObjectName("Panel")
        stats_layout = QVBoxLayout(stats)
        stats_layout.setContentsMargins(15, 14, 15, 14)
        stats_layout.setSpacing(9)
        stats_title = QLabel("HAND OVERVIEW")
        stats_title.setObjectName("SectionTitle")
        stats_layout.addWidget(stats_title)
        stat_grid = QGridLayout()
        stat_grid.setHorizontalSpacing(12)
        stat_grid.setVerticalSpacing(2)
        pot_caption = QLabel("POT")
        pot_caption.setObjectName("Muted")
        self.pot_value = QLabel("0")
        self.pot_value.setObjectName("StatNumber")
        round_caption = QLabel("ROUND")
        round_caption.setObjectName("Muted")
        self.round_value = QLabel("Preflop")
        self.round_value.setStyleSheet("font-weight: 800; font-size: 14px; color: #dbe8e0;")
        stat_grid.addWidget(pot_caption, 0, 0)
        stat_grid.addWidget(round_caption, 0, 1)
        stat_grid.addWidget(self.pot_value, 1, 0)
        stat_grid.addWidget(self.round_value, 1, 1)
        stats_layout.addLayout(stat_grid)
        self.status_label = QLabel("Starting hand…")
        self.status_label.setObjectName("Status")
        self.status_label.setWordWrap(True)
        stats_layout.addWidget(self.status_label)
        self.stack_summary = QLabel("")
        self.stack_summary.setObjectName("Muted")
        self.stack_summary.setWordWrap(True)
        stats_layout.addWidget(self.stack_summary)
        sidebar.addWidget(stats)

        range_panel = QFrame()
        range_panel.setObjectName("Panel")
        range_layout = QVBoxLayout(range_panel)
        range_layout.setContentsMargins(15, 12, 15, 12)
        range_layout.setSpacing(6)
        range_title = QLabel("OPPONENT RANK RANGE")
        range_title.setObjectName("SectionTitle")
        range_layout.addWidget(range_title)
        self.range_summary = QLabel("Range updates after each opponent action.")
        self.range_summary.setObjectName("Muted")
        self.range_summary.setWordWrap(True)
        range_layout.addWidget(self.range_summary)
        range_legend = QLabel(
            "Each player's score combines their action, its pot-relative size band when betting, and available cards. "
            "Your own estimate hides your private card from the prediction; the bot estimate uses your card as a blocker. "
            "Scores are separate for each rank and do not add up to 100%."
        )
        range_legend.setObjectName("Muted")
        range_legend.setWordWrap(True)
        range_layout.addWidget(range_legend)
        sidebar.addWidget(range_panel)

        action_panel = QFrame()
        action_panel.setObjectName("Panel")
        action_layout = QVBoxLayout(action_panel)
        action_layout.setContentsMargins(15, 14, 15, 14)
        action_layout.setSpacing(8)
        action_title = QLabel("YOUR ACTION")
        action_title.setObjectName("SectionTitle")
        action_layout.addWidget(action_title)
        self.action_prompt = QLabel("Waiting for the table…")
        self.action_prompt.setObjectName("Muted")
        self.action_prompt.setWordWrap(True)
        action_layout.addWidget(self.action_prompt)
        self.fold_button = QPushButton("Fold")
        self.fold_button.setObjectName("FoldButton")
        self.fold_button.setMinimumHeight(42)
        self.call_button = QPushButton("Check")
        self.call_button.setObjectName("CallButton")
        self.call_button.setMinimumHeight(42)
        self.raise_button = QPushButton("Bet 2")
        self.raise_button.setObjectName("RaiseButton")
        self.raise_button.setMinimumHeight(42)
        self.raise_amount = QSpinBox()
        self.raise_amount.setRange(1, 1_000_000)
        self.raise_amount.setSingleStep(1)
        self.raise_amount.setMinimumHeight(40)
        self.raise_amount.setButtonSymbols(QSpinBox.ButtonSymbols.UpDownArrows)
        self.raise_amount.setToolTip("Total amount you will have committed on this betting round (raise-to amount).")
        self.raise_amount.valueChanged.connect(self._update_raise_button_label)
        amount_label = QLabel("BET / RAISE TO")
        amount_label.setObjectName("Muted")
        action_layout.addWidget(amount_label)
        action_layout.addWidget(self.raise_amount)
        for button, action in ((self.fold_button, "fold"), (self.call_button, "check_call")):
            button.clicked.connect(lambda checked=False, a=action: self._human_action(a))
        self.raise_button.clicked.connect(self._human_raise)
        action_layout.addWidget(self.fold_button)
        action_layout.addWidget(self.call_button)
        action_layout.addWidget(self.raise_button)
        amount_presets = QHBoxLayout()
        self.min_raise_button = QPushButton("Min")
        self.pot_raise_button = QPushButton("Pot")
        self.all_in_button = QPushButton("All-in")
        for preset in (self.min_raise_button, self.pot_raise_button, self.all_in_button):
            preset.setMinimumHeight(34)
            amount_presets.addWidget(preset)
        self.min_raise_button.clicked.connect(self._set_min_raise)
        self.pot_raise_button.clicked.connect(self._set_pot_raise)
        self.all_in_button.clicked.connect(self._set_all_in)
        action_layout.addLayout(amount_presets)
        self.rules_note = QLabel("ANTE 1   •   MIN OPEN 2 / 4\nNO-LIMIT · NO RAISE CAP · STACK-CAPPED")
        self.rules_note.setObjectName("Muted")
        action_layout.addWidget(self.rules_note)
        sidebar.addWidget(action_panel)

        log_panel = QFrame()
        log_panel.setObjectName("Panel")
        log_layout = QVBoxLayout(log_panel)
        log_layout.setContentsMargins(15, 12, 15, 12)
        log_layout.setSpacing(7)
        log_header = QHBoxLayout()
        log_title = QLabel("TABLE ACTIVITY")
        log_title.setObjectName("SectionTitle")
        log_header.addWidget(log_title)
        log_header.addItem(QSpacerItem(10, 1, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum))
        clear_button = QPushButton("Clear")
        clear_button.setMaximumWidth(70)
        clear_button.setMaximumHeight(30)
        clear_button.clicked.connect(lambda: self.activity.clear())
        log_header.addWidget(clear_button)
        log_layout.addLayout(log_header)
        self.activity = QTextEdit()
        self.activity.setReadOnly(True)
        self.activity.setMinimumHeight(145)
        log_layout.addWidget(self.activity, 1)
        sidebar.addWidget(log_panel, 1)
        sidebar_widget = QWidget()
        sidebar_widget.setLayout(sidebar)
        sidebar_widget.setMinimumWidth(285)
        sidebar_widget.setMaximumWidth(335)
        # Let the sidebar keep its size hints. Without a scroll area, Qt can
        # compress the action buttons to a few pixels when the window is short,
        # leaving only the colored background visible and hiding the labels.
        sidebar_scroll = QScrollArea()
        sidebar_scroll.setObjectName("SidebarScroll")
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setFrameShape(QFrame.Shape.NoFrame)
        sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sidebar_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        sidebar_scroll.setMinimumWidth(300)
        sidebar_scroll.setMaximumWidth(355)
        sidebar_scroll.setWidget(sidebar_widget)
        content.addWidget(sidebar_scroll, 0)
        outer.addLayout(content, 1)

        footer = QHBoxLayout()
        self.footer_label = QLabel("No-limit table ready.")
        self.footer_label.setObjectName("Muted")
        footer.addWidget(self.footer_label)
        footer.addItem(QSpacerItem(20, 1, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum))
        self.log_path_label = QLabel(f"JSONL  ·  {self.args.log}")
        self.log_path_label.setObjectName("Muted")
        footer.addWidget(self.log_path_label)
        outer.addLayout(footer)

        self.setCentralWidget(root)

    def _handle_new_hand_clicked(self, checked: bool = False) -> None:
        restart = self.new_hand_button.text().lower().startswith("restart")
        self._new_hand(restart=restart)

    def _new_hand(self, restart: bool = False) -> None:
        if self.hand is not None and not self.hand.finished and not restart:
            return
        if restart:
            self.stacks = list(self.initial_stacks)
            self.dealer_button = 0
            self.activity.clear()

        solvent = [i for i, stack in enumerate(self.stacks) if stack >= ANTE]
        if len(solvent) < 2 or self.stacks[0] < ANTE:
            self.hand = None
            self.table.set_hand(None, self.names)
            self.status_label.setText("Session ended. Restart stacks to play again.")
            self.action_prompt.setText("At least two funded seats are needed. Restart resets all stacks to their configured starting values.")
            self.footer_label.setText("Session complete.")
            self.new_hand_button.setText("Restart stacks  ↻")
            self.new_hand_button.setEnabled(True)
            self._set_action_buttons(False, False, False)
            self.pot_value.setText("—")
            self.round_value.setText("—")
            self._update_stack_summary()
            return

        self.hand_number += 1
        self._last_range_board_card = None
        if self.player_count != 2:
            self.range_summary.setText("Rank range display currently supports heads-up hands.")
        elif self.range_model_error:
            self.range_summary.setText(f"Range model unavailable: {self.range_model_error}")
        elif self.range_model is None or not self.range_model.decisions:
            self.range_summary.setText(f"No eligible training hands found in {self.args.log} yet.")
        else:
            opponent = self.names[1]
            hands = self.range_player_hands.get(opponent, 0)
            if self.range_model_personalized:
                profile = f"Using {opponent}’s learned profile from {hands} hands."
            else:
                profile = (f"Using shared history; {hands} hands for {opponent}. "
                           "A personal profile starts after 50 hands.")
            self.range_summary.setText(f"Waiting for the opponent’s first action.\n{profile}")
        # Same HeuristicBot class every hand, but each seat gets a newly sampled
        # hidden calliness/aggression point. The public UI still says "Heuristic".
        for bot in self.bots.values():
            if isinstance(bot, HeuristicBot):
                bot.new_hand_style()
        try:
            self.hand = LeducHand(
                self.stacks, self.names, self.dealer_button,
                self.args.seed if self.hand_number == 1 else None,
                bot_types=self.bot_types,
            )
        except ValueError as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))
            return
        self.bot_timer_pending = False
        self.new_hand_button.setText("New hand  ↻")
        self.new_hand_button.setEnabled(False)
        self.hand_number_label.setText(f"HAND {self.hand_number:03d}")
        self.activity.append(f"<span style='color:#79c7a3'>— HAND {self.hand_number:03d} STARTED —</span>")
        self.activity.append(f"Ante posted · pot {money(self.hand.pot)}")
        self.footer_label.setText(f"Hand {self.hand_number:03d} · dealer button at {self.names[self.dealer_button]}")
        self._refresh()
        self._drive_game()

    def _refresh(self) -> None:
        hand = self.hand
        if hand is None:
            return
        self.table.set_hand(hand, self.names)
        self.pot_value.setText(money(hand.pot))
        self.round_value.setText("Preflop" if hand.round_index == 0 else "Public card")
        self._update_stack_summary()

        if hand.finished:
            winner_text = ", ".join(self.names[i] for i in hand.winner_seats)
            if hand.finish_reason == "fold":
                result_text = f"{winner_text} wins {money(hand.pot)} · everyone else folded."
            else:
                result_text = f"Showdown: {winner_text} wins or splits {money(hand.pot)}."
            self.status_label.setText("HAND COMPLETE  ·  " + result_text)
            self.action_prompt.setText("Hand complete. Start the next hand or restart stacks if the session ended.")
            self.footer_label.setText(result_text)
            self._set_action_buttons(False, False, False)
            self.raise_amount.setEnabled(False)
            self.min_raise_button.setEnabled(False)
            self.pot_raise_button.setEnabled(False)
            self.all_in_button.setEnabled(False)
            self.new_hand_button.setEnabled(True)
            solvent = sum(1 for value in hand.stacks if value >= ANTE)
            if solvent < 2 or hand.stacks[0] < ANTE:
                self.new_hand_button.setText("Restart stacks  ↻")
            else:
                self.new_hand_button.setText("New hand  ↻")
            self._save_hand_once()
            return

        actor = hand.actor_index
        if actor is None:
            self.status_label.setText("Resolving hand…")
            self.action_prompt.setText("")
            self._set_action_buttons(False, False, False)
            return

        if actor == 0:
            due = hand.to_call
            if due:
                self.status_label.setText(f"YOUR TURN  ·  Call {money(due)} to continue.")
                self.action_prompt.setText(f"Call {money(due)} or fold. Raise-to amounts are selectable below; 3-bets and 4-bets are allowed.")
            else:
                self.status_label.setText("YOUR TURN  ·  You may check or bet.")
                self.action_prompt.setText(f"Check for free or choose any bet-to amount from {money(min(hand.bet_size, hand.max_raise_to()))} to your remaining stack.")
            legal = set(hand.legal_actions(0))
            self._set_action_buttons("fold" in legal, "check_call" in legal, "raise" in legal)
            self.fold_button.setText("Fold")
            self.call_button.setText("Check" if due == 0 else f"Call  {money(due)}")
            minimum = min(hand.min_raise_to(0), hand.max_raise_to(0))
            maximum = max(1, hand.max_raise_to(0))
            self.raise_amount.setRange(max(1, minimum), maximum)
            self.raise_amount.setValue(max(1, minimum))
            self.raise_amount.setEnabled("raise" in legal)
            self.min_raise_button.setEnabled("raise" in legal)
            self.pot_raise_button.setEnabled("raise" in legal)
            self.all_in_button.setEnabled("raise" in legal)
            self.raise_button.setText(("Bet to " if due == 0 else "Raise to ") + money(self.raise_amount.value()))
            self.footer_label.setText("Your turn — choose an action.")
        else:
            self.status_label.setText(f"{self.names[actor]} is thinking…")
            self.action_prompt.setText("Bot action will be applied automatically. Opponent private cards remain hidden.")
            self._set_action_buttons(False, False, False)
            self.raise_amount.setEnabled(False)
            self.min_raise_button.setEnabled(False)
            self.pot_raise_button.setEnabled(False)
            self.all_in_button.setEnabled(False)

    def _update_stack_summary(self) -> None:
        source = self.hand.stacks if self.hand is not None else self.stacks
        self.stack_summary.setText("\n".join(f"{self.names[i]}: {money(source[i])}" for i in range(len(source))))

    def _set_action_buttons(self, fold: bool, call: bool, raise_: bool) -> None:
        self.fold_button.setEnabled(fold)
        self.call_button.setEnabled(call)
        self.raise_button.setEnabled(raise_)

    def _human_action(self, action: str) -> None:
        hand = self.hand
        if hand is None or hand.finished or hand.actor_index != 0:
            return
        try:
            record = hand.act(0, action)
        except ValueError as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))
            return
        self._write_action_line(0, record)
        self._update_live_ranges("player action")
        self._refresh()
        self._drive_game()

    def _human_raise(self) -> None:
        hand = self.hand
        if hand is None or hand.finished or hand.actor_index != 0:
            return
        try:
            record = hand.act(0, "raise", target=self.raise_amount.value())
        except ValueError as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))
            return
        self._write_action_line(0, record)
        self._update_live_ranges("player action")
        self._refresh()
        self._drive_game()

    def _update_raise_button_label(self, _value: int = 0) -> None:
        if not hasattr(self, "raise_button"):
            return
        hand = self.hand
        due = hand.to_call if hand is not None and not hand.finished and hand.actor_index == 0 else 0
        verb = "Bet to " if due == 0 else "Raise to "
        self.raise_button.setText(verb + money(self.raise_amount.value()))

    def _set_min_raise(self) -> None:
        if self.hand is not None:
            self.raise_amount.setValue(min(self.hand.min_raise_to(0), self.hand.max_raise_to(0)))

    def _set_pot_raise(self) -> None:
        hand = self.hand
        if hand is None:
            return
        current = hand.current_bet
        # Pot-sized raise-to is current bet plus the pot after calling the current price.
        target = current + hand.pot + hand.to_call
        target = max(min(hand.min_raise_to(0), hand.max_raise_to(0)), min(target, hand.max_raise_to(0)))
        self.raise_amount.setValue(target)

    def _set_all_in(self) -> None:
        if self.hand is not None:
            self.raise_amount.setValue(self.hand.max_raise_to(0))

    def _drive_game(self) -> None:
        hand = self.hand
        if hand is None or hand.finished or hand.actor_index is None:
            return
        actor = hand.actor_index
        if actor == 0:
            return
        if self.bot_timer_pending:
            return
        self.bot_timer_pending = True
        QTimer.singleShot(self.bot_action_delay_ms, self._bot_action)

    def _bot_action(self) -> None:
        self.bot_timer_pending = False
        hand = self.hand
        if hand is None or hand.finished or hand.actor_index is None or hand.actor_index == 0:
            return
        actor = hand.actor_index
        bot = self.bots.get(actor, RandomBot(self.names[actor]))
        observation = hand.observation_for(actor)
        chosen = bot.choose_action(observation)
        target = None
        if isinstance(chosen, dict):
            action = chosen.get("action", "check_call")
            target = chosen.get("target")
        else:
            action = chosen
        # Custom strategies must choose a legal action.
        if action not in observation["legal_actions"]:
            self.activity.append(f"<span style='color:#e58d91'>Invalid bot action by {bot.name}; falling back to check/call.</span>")
            action = "check_call" if "check_call" in observation["legal_actions"] else observation["legal_actions"][0]
        try:
            record = hand.act(actor, action, target=target)
        except (TypeError, ValueError):
            # Keep the game robust if an external/custom bot returns a bad sizing.
            fallback = "check_call" if "check_call" in observation["legal_actions"] else observation["legal_actions"][0]
            record = hand.act(actor, fallback)
        self._update_live_ranges("opponent action")
        self._write_action_line(actor, record)
        self._refresh()
        self._drive_game()

    def _update_live_ranges(self, reason: str = "action") -> None:
        hand = self.hand
        if (self.population_range_model is None or self.player_count != 2 or hand is None):
            return
        board = card_code(hand.board)
        player_results = []
        lines = [f"Predicted ranges · {reason}"]
        for seat in range(2):
            event_index = next((i for i in range(len(hand.events) - 1, -1, -1)
                                if hand.events[i].get("type") == "action"
                                and int(hand.events[i].get("player", -1)) == seat), None)
            name = self.names[seat]
            if event_index is None:
                lines.append(f"{name}: waiting for first action")
                continue
            event = hand.events[event_index]
            model = self.personalized_range_models.get(name, self.population_range_model)
            # Seat 0's card is known to the viewer. Use it only as a blocker
            # when scoring the bot; never pass a target's own hidden card in.
            known_card = card_code(hand.hole_cards[0]) if seat != 0 else None
            try:
                result = predict_live_action(
                    model, hand.events, event_index, hand.dealer_button,
                    hand.participants, known_card, board,
                )
            except (ValueError, KeyError, TypeError) as exc:
                lines.append(f"{name}: could not score this action ({exc})")
                continue
            action = str(event.get("action", "")).lower()
            paid = int(event.get("paid", 0) or 0)
            size_fraction = (paid / max(1, int(event.get("pot_before", 1) or 1)))
            amount_text = (f"{action} ({size_bucket_detail(size_bucket(size_fraction))})"
                           if action in ("bet", "raise", "all_in") else
                           f"call {money(paid)}" if action in ("call", "check_call") and paid else
                           "check" if action == "check_call" else action)
            scores = "  ".join(f"{rank}: {result[rank]['score']:.0%}"
                               for rank in ("J", "Q", "K"))
            available = "  ".join(f"{rank} {result[rank]['remaining_combos']}/2 cards"
                                  for rank in ("J", "Q", "K"))
            lines.append(f"{name} · after {amount_text} — {scores}")
            lines.append(f"  Available: {available}")
            player_results.append((name, amount_text, result))

        lines.append("Full action history:")
        for prior in hand.events:
            if prior.get("type") != "action":
                continue
            prior_action = str(prior.get("action", "")).lower()
            actor_seat = int(prior.get("player", 0))
            if prior_action in ("bet", "raise"):
                shown = f"{prior_action} to {money(prior.get('to', 0))}"
            elif prior_action in ("call", "check_call") and int(prior.get("paid", 0)):
                shown = f"call {money(prior.get('paid', 0))}"
            elif prior_action == "check_call":
                shown = "check"
            else:
                shown = prior_action
            round_name = str(prior.get("round", "Preflop"))
            lines.append(f"{round_name}: {self.names[actor_seat]} {shown}")
        self.range_summary.setText("\n".join(lines))
        self._last_range_board_card = board
        for name, action_text, result in player_results:
            self._print_range_explanation(reason, name, action_text, result)

    def _refresh_range_after_board(self) -> None:
        hand = self.hand
        if hand is None or hand.board is None:
            return
        board = card_code(hand.board)
        if board != self._last_range_board_card:
            self._update_live_ranges(f"public card {board} revealed")

    @staticmethod
    def _print_range_explanation(reason: str, opponent: str, action_text: str,
                                 result: dict) -> None:
        print(f"\n[RANGE EXPLANATION · {reason}] {opponent}: {action_text}", flush=True)
        for rank in ("J", "Q", "K"):
            item = result[rank]
            print(f"  {rank}: score {item['score']:.1%}", flush=True)
            for factor in item.get("factors", []):
                print(f"    • {factor}", flush=True)

    def _write_action_line(self, seat: int, record: dict) -> None:
        color = "#83cba9" if seat == 0 else "#c1d0e7"
        action = record["action"].upper()
        if action in ("BET", "RAISE"):
            detail = f" to {money(record.get('to', 0))}"
        elif record.get("paid", 0):
            detail = f" {money(record['paid'])}"
        else:
            detail = ""
        self.activity.append(
            f"<span style='color:{color}'><b>{self.names[seat]}</b></span>  {action}{detail}"
            f" <span style='color:#80938c'>· pot {money(self.hand.pot if self.hand else 0)}</span>"
        )

    def _save_hand_once(self) -> None:
        hand = self.hand
        if hand is None or self._last_logged_hand_id == hand.hand_id:
            return
        try:
            append_jsonl(self.args.log, hand.log_record())
            self._last_logged_hand_id = hand.hand_id
            self.activity.append(f"<span style='color:#d9c58e'>Hand record appended to {self.args.log}</span>")
        except OSError as exc:
            self.status_label.setText("HAND COMPLETE · JSONL WRITE FAILED")
            self.activity.append(f"<span style='color:#e58d91'>Could not write JSONL log: {exc}</span>")
        if self.player_count == 2:
            self._refresh_range_models()
        self.stacks = list(hand.stacks)
        self.dealer_button = (hand.dealer_button + 1) % self.player_count

    def _open_history(self) -> None:
        dialog = HistoryReplayDialog(self.args.log, self, self.args.batch_log)
        dialog.exec()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self.hand is not None and not self.hand.finished:
            choice = QMessageBox.question(
                self, APP_NAME,
                "This hand is unfinished. It will not be written to the JSONL log. Close anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if choice != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        event.accept()


def _batch_worker(config):
    worker_id, hand_count, players, stacks, names, bot_types, log_path, seed = config
    random.seed(seed)
    results=[]
    dealer=worker_id % players
    # Load trained models once per worker, not once per hand. Repeated joblib
    # disk loads made large batch runs needlessly slow.
    bots={i:(HeuristicBot(names[i]) if bot_types[i]=="heuristic" else
               TrainedTreeBot(names[i],bot_types[i][5:],players) if bot_types[i].startswith("tree:") else RandomBot(names[i]))
          for i in range(players)}
    for hand_no in range(hand_count):
        hand=LeducHand(stacks,names,dealer,seed=None,bot_types=bot_types)
        for b in bots.values():
            if isinstance(b,HeuristicBot): b.new_hand_style()
        safety=0
        while not hand.finished and safety<500:
            safety+=1
            seat=hand.actor_index
            obs=hand.observation_for(seat)
            action=bots[seat].choose_action(obs)
            if isinstance(action,dict):
                kind=action.get("action"); target=action.get("target")
            else: kind=action; target=None
            if kind not in obs["legal_actions"]:
                kind="check_call" if "check_call" in obs["legal_actions"] else obs["legal_actions"][0]
                target=None
            hand.act(seat,kind,target)
        if hand.finished:
            record=hand.log_record(); record["simulation_worker"]=worker_id
            append_jsonl(log_path,record)
            results.append({"players":record["players"],"winner_names":record["result"].get("winner_names",[]),
                           "pot":record["result"].get("pot",0)})
        dealer=(dealer+1)%players
    return results


def run_batch(args):
    players=args.players
    if args.stacks:
        stacks=[int(x.strip()) for x in args.stacks.split(",")]
        if len(stacks)!=players: raise SystemExit("--stacks must have one value per seat")
    else: stacks=[args.stack]*players
    choices=[normalize_bot_type(x) for x in args.bots.split(",") if x.strip()]
    if len(choices)==1: choices*=players
    if len(choices)!=players: raise SystemExit("Batch --bots requires one bot type per seat, or one repeated type")
    if any(not (x in ("random","heuristic") or (x.startswith("tree:") and len(x) > 5)) for x in choices):
        raise SystemExit("--bots accepts random, heuristic, tree:NAME")
    names=build_player_names(args.nickname, {i: choices[i] for i in range(1, players)}, args.bot_names)
    out=Path(args.batch_log).expanduser(); out.parent.mkdir(parents=True,exist_ok=True)
    chunks=[args.simulate_hands//args.threads+(i<args.simulate_hands%args.threads) for i in range(args.threads)]
    configs=[]
    for i,n in enumerate(chunks):
        if n: configs.append((i,n,players,stacks,names,{j:choices[j] for j in range(players)},str(out),args.seed+i if args.seed is not None else random.randrange(2**31)))
    print(f"Running {args.simulate_hands:,} hands · {players} seats · {len(configs)} workers")
    with mp.Pool(processes=max(1,len(configs))) as pool:
        parts=pool.map(_batch_worker,configs)
    totals={name:{"hands":0,"net":0,"wins":0} for name in names}
    for part in parts:
        for rec in part:
            winners=set(rec["winner_names"])
            for p in rec["players"]:
                if not p.get("participated",True): continue
                t=totals.setdefault(p["name"],{"hands":0,"net":0,"wins":0})
                t["hands"]+=1; t["net"]+=int(p.get("net",0))
                if p["name"] in winners: t["wins"]+=1
    print("\nBATCH RESULTS")
    print(f"Log: {out}")
    print(f"{'PLAYER':<30} {'HANDS':>8} {'WINS':>8} {'NET CHIPS':>14}")
    print("-"*64)
    for name,t in sorted(totals.items(),key=lambda x:-x[1]["net"]):
        print(f"{name:<30} {t['hands']:>8,} {t['wins']:>8,} {t['net']:>+14,}")
    return 0


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Graphical 2- or 3-player no-limit Leduc Hold'em.")
    parser.add_argument("--players", type=int, choices=(2, 3), default=2,
                        help="total seats including you (default: 2)")
    parser.add_argument("--stack", type=int, default=13,
                        help="starting stack for every seat (default: 13)")
    parser.add_argument("--stacks", type=str,
                        help="optional comma-separated per-seat stacks, e.g. 150,120,180")
    parser.add_argument("--nickname", default="human", help="your displayed name (default: human)")
    parser.add_argument("--bot-names", default="",
                        help="optional comma-separated names for bots, in seat order (e.g. Luna)")
    parser.add_argument("--bots", default="random",
                        help="bot types: random, heuristic, or tree:NAME; list one per bot (e.g. tree:Dominik,heuristic)")
    parser.add_argument("--log", default="games.jsonl", help="append completed hands here (default: games.jsonl)")
    parser.add_argument("--seed", type=int, help="optional seed for reproducible first-hand shuffle and bot choices")
    parser.add_argument("--simulate-hands", type=int, default=0, help="run headless batch simulation instead of opening GUI")
    parser.add_argument("--threads", type=int, default=1, help="worker processes for batch simulation")
    parser.add_argument("--batch-log", default="bot_games_logs.jsonl", help="separate JSONL output for batch games")
    args = parser.parse_args(argv)
    if args.stack < ANTE:
        parser.error(f"--stack must be at least {ANTE}")
    if args.threads < 1: parser.error("--threads must be at least 1")
    if args.simulate_hands < 0: parser.error("--simulate-hands cannot be negative")
    if args.seed is not None:
        random.seed(args.seed)
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.simulate_hands:
        return run_batch(args)
    app = QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("Local Leduc Tools")
    if apply_stylesheet is not None:
        try:
            apply_stylesheet(app, theme="dark_teal.xml")
        except Exception:
            pass
    window = LeducWindow(args)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
