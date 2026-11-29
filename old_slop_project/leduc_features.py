#!/usr/bin/env python3
"""Shared feature schema for player-imitation Leduc trees.

Version 5 deliberately preserves every legacy feature column and appends
normalized and bucketed representations.  Training and inference must import
this module; do not duplicate the schema in train_tree.py or leduc_gui.py.
"""
from __future__ import annotations

FEATURE_SCHEMA_VERSION = 5

# Original columns: do not remove or rename these.  The model retains every one.
BASE_CATEGORICAL = [
    "street", "private_rank", "board_rank", "position", "bet_level",
    "last_aggressor", "preflop_aggressor", "preflop_closer", "num_active",
    "made_pair", "opp1_position", "opp2_position",
]
BASE_NUMERIC = [
    "pot", "hero_stack", "opp1_stack", "opp2_stack", "spr",
    "bet_to_pot", "call_price", "preflop_pot", "equity", "opponent_raises",
]

# Appended categorical abstractions.  They complement (never replace) raw
# values and ratios, allowing a small tree to use robust coarse thresholds.
EXTRA_CATEGORICAL = [
    "spr_bucket", "equity_bucket", "call_price_bucket", "bet_to_pot_bucket",
    "hero_stack_to_pot_bucket", "opp1_stack_to_pot_bucket",
    "opp2_stack_to_pot_bucket", "pot_bucket", "min_raise_to_pot_bucket",
    "max_raise_to_pot_bucket", "opponent_raises_bucket",
    "raise_count_street_bucket", "preflop_actions_bucket",
    "num_opponents_bucket", "can_fold", "can_raise",
    "dealer_distance_bucket", "last_raise_to_pot_bucket",
]

# Appended numeric values preserve the information carried by the old raw
# columns while making stack/pot and legal-sizing relationships explicit.
EXTRA_NUMERIC = [
    "num_opponents", "effective_stack", "effective_stack_to_pot",
    "hero_stack_to_pot", "opp1_stack_to_pot", "opp2_stack_to_pot",
    "opponent_bet_fraction", "pot_odds", "min_raise_increment",
    "max_raise_increment", "min_raise_increment_to_pot",
    "max_raise_increment_to_pot", "raise_count_this_street",
    "preflop_action_count", "dealer_distance", "last_raise_size",
    "last_raise_size_to_pot", "ante",
]

CATEGORICAL = BASE_CATEGORICAL + EXTRA_CATEGORICAL
NUMERIC = BASE_NUMERIC + EXTRA_NUMERIC
FEATURE_COLUMNS = CATEGORICAL + NUMERIC


def _number(value, default=0.0) -> float:
    try:
        out = float(value)
        return out if out == out else float(default)
    except (TypeError, ValueError, OverflowError):
        return float(default)


def _integer(value, default=0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return int(default)


def _bucket(value: float, edges: tuple[float, ...], labels: tuple[str, ...]) -> str:
    for edge, label in zip(edges, labels):
        if value <= edge:
            return label
    return labels[-1]


def extend_features(base: dict, context: dict | None = None) -> dict:
    """Return a complete, ordered-schema-compatible feature row.

    ``base`` contains the original 22 columns. ``context`` contains fields
    available in both a historical event and a live GUI observation.
    Missing context is made explicit with neutral defaults, never by dropping
    a column.
    """
    context = context or {}
    row = dict(base)

    # Preserve the exact original feature names and ensure complete rows.
    defaults = {
        "street": "preflop", "private_rank": "unknown", "board_rank": "none",
        "position": "middle", "bet_level": "not_facing_bet",
        "last_aggressor": "none", "preflop_aggressor": "none",
        "preflop_closer": "none", "num_active": "2", "made_pair": "False",
        "opp1_position": "none", "opp2_position": "none", "pot": 1,
        "hero_stack": 0, "opp1_stack": 0, "opp2_stack": 0, "spr": 0.0,
        "bet_to_pot": 0.0, "call_price": 0.0, "preflop_pot": 1,
        "equity": 0.5, "opponent_raises": 0,
    }
    for key, value in defaults.items():
        row.setdefault(key, value)

    pot = max(1.0, _number(row["pot"], 1))
    hero_stack = max(0.0, _number(row["hero_stack"]))
    opp1_stack = max(0.0, _number(row["opp1_stack"]))
    opp2_stack = max(0.0, _number(row["opp2_stack"]))
    n_active = max(1, _integer(row["num_active"], 2))
    n_opponents = max(0, n_active - 1)
    opponent_stacks = [opp1_stack]
    if n_opponents >= 2:
        opponent_stacks.append(opp2_stack)
    effective_stack = min([hero_stack] + opponent_stacks) if opponent_stacks else hero_stack

    spr = max(0.0, _number(row["spr"], effective_stack / pot))
    equity = min(1.0, max(0.0, _number(row["equity"], 0.5)))
    call_price = min(1.0, max(0.0, _number(row["call_price"])))
    bet_fraction = max(0.0, _number(row["bet_to_pot"]))
    opponent_raises = max(0, _integer(row["opponent_raises"]))

    min_raise = max(0.0, _number(context.get("min_raise_increment")))
    max_raise = max(0.0, _number(context.get("max_raise_increment")))
    raise_count = max(0, _integer(context.get("raise_count_this_street")))
    preflop_actions = max(0, _integer(context.get("preflop_action_count")))
    dealer_distance = max(0, _integer(context.get("dealer_distance")))
    last_raise = max(0.0, _number(context.get("last_raise_size")))
    ante = max(0, _integer(context.get("ante"), 1))
    can_fold = bool(context.get("can_fold", bet_fraction > 0))
    can_raise = bool(context.get("can_raise", False))

    hero_ratio = hero_stack / pot
    opp1_ratio = opp1_stack / pot
    opp2_ratio = opp2_stack / pot
    min_ratio = min_raise / pot
    max_ratio = max_raise / pot
    last_ratio = last_raise / pot

    row.update({
        "num_opponents": n_opponents,
        "effective_stack": effective_stack,
        "effective_stack_to_pot": effective_stack / pot,
        "hero_stack_to_pot": hero_ratio,
        "opp1_stack_to_pot": opp1_ratio,
        "opp2_stack_to_pot": opp2_ratio,
        "opponent_bet_fraction": bet_fraction,
        "pot_odds": call_price,
        "min_raise_increment": min_raise,
        "max_raise_increment": max_raise,
        "min_raise_increment_to_pot": min_ratio,
        "max_raise_increment_to_pot": max_ratio,
        "raise_count_this_street": raise_count,
        "preflop_action_count": preflop_actions,
        "dealer_distance": dealer_distance,
        "last_raise_size": last_raise,
        "last_raise_size_to_pot": last_ratio,
        "ante": ante,
        "spr_bucket": _bucket(spr, (1, 2, 4, 8, 16), ("0-1", "1-2", "2-4", "4-8", "8-16", "16+")),
        "equity_bucket": _bucket(equity, (.2, .4, .6, .8), ("0-.2", ".2-.4", ".4-.6", ".6-.8", ".8-1")),
        "call_price_bucket": _bucket(call_price, (.1, .2, .33, .5, .67), ("0-.1", ".1-.2", ".2-.33", ".33-.5", ".5-.67", ".67+")),
        "bet_to_pot_bucket": _bucket(bet_fraction, (.01, .25, .5, 1, 1.5, 2), ("zero", "0-.25", ".25-.5", ".5-1", "1-1.5", "1.5-2", "2+")),
        "hero_stack_to_pot_bucket": _bucket(hero_ratio, (1, 2, 4, 8, 16), ("0-1", "1-2", "2-4", "4-8", "8-16", "16+")),
        "opp1_stack_to_pot_bucket": _bucket(opp1_ratio, (1, 2, 4, 8, 16), ("0-1", "1-2", "2-4", "4-8", "8-16", "16+")),
        "opp2_stack_to_pot_bucket": _bucket(opp2_ratio, (1, 2, 4, 8, 16), ("0-1", "1-2", "2-4", "4-8", "8-16", "16+")),
        "pot_bucket": _bucket(pot, (4, 8, 16, 32, 64, 128), ("0-4", "4-8", "8-16", "16-32", "32-64", "64-128", "128+")),
        "min_raise_to_pot_bucket": _bucket(min_ratio, (.25, .5, 1, 1.5, 2), ("0-.25", ".25-.5", ".5-1", "1-1.5", "1.5-2", "2+")),
        "max_raise_to_pot_bucket": _bucket(max_ratio, (.25, .5, 1, 1.5, 2), ("0-.25", ".25-.5", ".5-1", "1-1.5", "1.5-2", "2+")),
        "opponent_raises_bucket": "0" if opponent_raises == 0 else ("1" if opponent_raises == 1 else "2+"),
        "raise_count_street_bucket": "0" if raise_count == 0 else ("1" if raise_count == 1 else ("2" if raise_count == 2 else "3+")),
        "preflop_actions_bucket": "0-1" if preflop_actions <= 1 else ("2-3" if preflop_actions <= 3 else ("4-5" if preflop_actions <= 5 else "6+")),
        "num_opponents_bucket": str(n_opponents),
        "can_fold": str(can_fold),
        "can_raise": str(can_raise),
        "dealer_distance_bucket": str(dealer_distance) if dealer_distance < 3 else "3+",
        "last_raise_to_pot_bucket": _bucket(last_ratio, (.25, .5, 1, 1.5, 2), ("0-.25", ".25-.5", ".5-1", "1-1.5", "1.5-2", "2+")),
    })

    # Keep a deterministic full schema even if new training logs omit a field.
    # Canonicalize categorical values to strings in BOTH training and live
    # inference. In particular, made_pair used to be "True"/"False" in the
    # log extractor but bool in GUI observations. OneHotEncoder silently
    # treated those live bools as unknown categories (handle_unknown=ignore),
    # effectively dropping that feature at prediction time.
    for col in CATEGORICAL:
        value = row.get(col, "unknown")
        if value is None:
            value = "unknown"
        row[col] = str(value)

    # Numeric values are likewise normalized to finite floats so the
    # training and inference matrices have identical dtypes and semantics.
    for col in NUMERIC:
        value = _number(row.get(col, 0.0), 0.0)
        if value == float("inf") or value == float("-inf"):
            value = 0.0
        row[col] = float(value)

    return {col: row[col] for col in FEATURE_COLUMNS}


def size_bucket_from_ratio(ratio: float, is_all_in: bool = False) -> str:
    """Compact raise-size abstraction used identically for training/inference.

    The thresholds intentionally use few categories: current logs have only a
    few hundred raises per player, so seven separate sizing classes would be
    too sparse for faithful imitation.
    """
    if is_all_in:
        return "all_in"
    r = max(0.0, _number(ratio))
    if r <= 0.50:
        return "small"
    if r <= 1.00:
        return "medium"
    if r <= 1.50:
        return "large"
    return "overbet"


ACTION_LABELS = ("fold", "continue", "raise")
SIZE_LABELS = ("small", "medium", "large", "overbet", "all_in")

# ---------------------------------------------------------------------------
# Shared inference helpers.  Keep these here so training and the GUI use the
# exact same calculations instead of slowly drifting copies.
# ---------------------------------------------------------------------------

def _parse_leduc_card(code):
    if not code or len(str(code)) < 2:
        return None
    text = str(code)
    rank, suit = text[0].upper(), text[1].lower()
    if rank not in ("J", "Q", "K") or suit not in ("s", "h"):
        return None
    return rank, suit


def _leduc_hand_strength(hole, board):
    rank_value = {"J": 11, "Q": 12, "K": 13}
    return (2 if hole[0] == board[0] else 1, rank_value[hole[0]])


def _opponent_range_weights(raise_count: int):
    # This is only an input feature representing a simple range prior. It is
    # NOT an action override and never changes the player's learned choice.
    if raise_count >= 2:
        return {"J": 0.40, "Q": 1.00, "K": 2.00}
    if raise_count == 1:
        return {"J": 0.70, "Q": 1.00, "K": 1.50}
    return {"J": 1.00, "Q": 1.00, "K": 1.00}


def estimate_leduc_equity(private_card, board_card, opponent_raise_counts):
    """Exact six-card showdown share against a simple raise-conditioned range.

    It enumerates all legal hidden opponent-card assignments and (preflop)
    public cards. The hidden opponent cards in the log are never consulted.
    Returns showdown share in [0, 1]. This is a feature only.
    """
    import itertools

    hero = _parse_leduc_card(private_card)
    board = _parse_leduc_card(board_card)
    if hero is None:
        return 0.5
    known = {hero}
    if board is not None:
        if board in known:
            return 0.5
        known.add(board)

    deck = tuple((rank, suit) for rank in ("J", "Q", "K") for suit in ("s", "h"))
    remaining = [card for card in deck if card not in known]
    raise_counts = list(opponent_raise_counts or [])
    n_opponents = len(raise_counts)
    if n_opponents < 1 or len(remaining) < n_opponents + (1 if board is None else 0):
        return 0.5

    ranges = [_opponent_range_weights(int(count)) for count in raise_counts]
    weighted_share = 0.0
    total_weight = 0.0
    for opponent_cards in itertools.permutations(remaining, n_opponents):
        weight = 1.0
        for card, rank_weights in zip(opponent_cards, ranges):
            weight *= rank_weights[card[0]]
        public_cards = (
            [card for card in remaining if card not in opponent_cards]
            if board is None else [board]
        )
        for public in public_cards:
            hero_score = _leduc_hand_strength(hero, public)
            opponent_scores = [_leduc_hand_strength(card, public) for card in opponent_cards]
            best_score = max([hero_score] + opponent_scores)
            if hero_score == best_score:
                share = 1.0 / (1 + sum(score == best_score for score in opponent_scores))
            else:
                share = 0.0
            weighted_share += weight * share
            total_weight += weight

    return weighted_share / total_weight if total_weight else 0.5


def smoothed_tree_predict_proba(pipeline, frame, alpha: float = 2.0):
    """Return Dirichlet-smoothed probabilities from a fitted tree pipeline.

    DecisionTreeClassifier leaf probabilities based on only 1-2 recorded
    examples are brittle. We shrink each leaf toward the full training-set
    class distribution by ``alpha`` pseudo-observations. The fitted tree and
    its feature schema are unchanged. Compatible with sklearn versions where
    tree_.value stores either counts or normalized class proportions.
    """
    import numpy as np

    if not hasattr(pipeline, "named_steps"):
        return pipeline.predict_proba(frame)
    transformer = pipeline.named_steps.get("features")
    estimator = pipeline.named_steps.get("tree")
    if transformer is None or estimator is None or not hasattr(estimator, "tree_"):
        return pipeline.predict_proba(frame)

    transformed = transformer.transform(frame)
    leaves = estimator.apply(transformed)
    tree = estimator.tree_
    node_values = np.asarray(tree.value[:, 0, :], dtype=float)
    node_totals = np.asarray(tree.weighted_n_node_samples, dtype=float)

    # sklearn <=1.3 stores class counts; newer releases store proportions.
    root_sum = float(node_values[0].sum())
    if np.isclose(root_sum, 1.0, atol=1e-8):
        class_counts = node_values * node_totals[:, None]
    else:
        class_counts = node_values

    root_counts = class_counts[0]
    prior_total = float(root_counts.sum())
    if prior_total <= 0:
        return pipeline.predict_proba(frame)
    prior = root_counts / prior_total

    leaf_counts = class_counts[leaves]
    leaf_totals = leaf_counts.sum(axis=1)
    smoothing = max(0.0, float(alpha))
    denominator = leaf_totals + smoothing
    probabilities = np.empty_like(leaf_counts, dtype=float)
    nonzero = denominator > 0
    probabilities[nonzero] = (
        leaf_counts[nonzero] + smoothing * prior[None, :]
    ) / denominator[nonzero, None]
    probabilities[~nonzero] = prior

    # Protect downstream random.choices from tiny floating point drift.
    probabilities = np.clip(probabilities, 0.0, 1.0)
    probabilities /= np.maximum(probabilities.sum(axis=1, keepdims=True), 1e-15)
    return probabilities
