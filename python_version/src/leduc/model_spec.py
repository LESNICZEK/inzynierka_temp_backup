FEATURE_SPEC_VERSION = "tree-features/2"
MODEL_FORMAT_VERSION = "leduc-tree/1"
RANGE_MODEL_VERSION = "leduc-range/4"

# Range predictor settings
RANGE_ALPHA = 8
POSTFLOP_UNIFORM_WEIGHT = 0.02
RECENCY_HALF_LIFE = 150
NON_SHOWDOWN_WEIGHT = 0.4
BLEND_OWN_START = 15
BLEND_ARCHETYPE_SCALE = 10
BLEND_OWN_SCALE = 45

ORIGINAL_CATEGORICAL = [
    "street", "private_rank", "board_rank", "position", "bet_level",
    "last_aggressor", "preflop_aggressor", "preflop_closer", "num_active",
    "made_pair", "hand_strength", "opp1_position", "opp2_position", "spr_bucket",
    "equity_bucket", "call_price_bucket", "bet_to_pot_bucket",
    "hero_stack_to_pot_bucket", "opp1_stack_to_pot_bucket",
    "opp2_stack_to_pot_bucket", "pot_bucket", "min_raise_to_pot_bucket",
    "max_raise_to_pot_bucket", "opponent_raises_bucket",
    "raise_count_street_bucket", "preflop_actions_bucket",
    "num_opponents_bucket", "can_fold", "can_raise",
    "dealer_distance_bucket", "last_raise_to_pot_bucket",
]
ORIGINAL_NUMERIC = [
    "pot", "hero_stack", "opp1_stack", "opp2_stack", "spr", "bet_to_pot",
    "call_price", "preflop_pot", "equity", "opponent_raises",
    "num_opponents", "effective_stack", "effective_stack_to_pot",
    "hero_stack_to_pot", "opp1_stack_to_pot", "opp2_stack_to_pot",
    "opponent_bet_fraction", "pot_odds", "min_raise_increment",
    "max_raise_increment", "min_raise_increment_to_pot",
    "max_raise_increment_to_pot", "raise_count_this_street",
    "preflop_action_count", "dealer_distance", "last_raise_size",
    "last_raise_size_to_pot", "ante",
]
COMPACT_REMOVALS = ["spr", "opponent_bet_fraction", "pot_odds",
                    "num_opponents_bucket"]
HISTORY_FEATURES = ["history_full", "preflop_line", "street_line",
                    "history_last_2"]
COMPACT_CATEGORICAL = [name for name in ORIGINAL_CATEGORICAL
                       if name not in COMPACT_REMOVALS] + HISTORY_FEATURES
COMPACT_NUMERIC = [name for name in ORIGINAL_NUMERIC
                   if name not in COMPACT_REMOVALS]
ORIGINAL_FEATURES = ORIGINAL_CATEGORICAL + ORIGINAL_NUMERIC
COMPACT_FEATURES = COMPACT_CATEGORICAL + COMPACT_NUMERIC

SIZE_BUCKETS = ["very_small", "small", "medium", "big", "very_big"]
BOT_MAX_POT_RATIO = 2
PREVIEW_RATIOS = [0.1, 0.3, 0.5, 0.75, 1, 1.5, 2, 2.5]
SIZE_EDGES = [0.2, 0.4, 0.7, 1.1]
# Preserve the encoder and labels of existing imitation trees.
RANGE_SIZE_EDGES = SIZE_EDGES + [2.0]
RANGE_SIZE_BUCKETS = SIZE_BUCKETS + ["extreme"]
ACTION_TARGETS = ["fold", "continue", "raise"]
RANGE_ACTIONS = ["fold", "check", "call", "bet", "raise"]
SMOOTHING_GRID = [0, 0.5, 1, 2, 4, 8]
ACTION_SEED = 44
SIZING_SEED = 144
SEARCH_CONFIGURATIONS = 160
QUICK_CONFIGURATIONS = 8
CV_FOLDS = 5
CV_REPEATS = 4

TREE_SEARCH_SPACE = {
    "max_depth": [2, 3, 4, 5, 6, 7, 8, 10, None],
    "min_samples_split": [4, 6, 8, 10, 12, 16, 20, 24, 32],
    "min_samples_leaf": [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 30],
    "ccp_alpha": [0, 0.00005, 0.0001, 0.0003, 0.0007, 0.0015,
                  0.003, 0.006, 0.01],
    "criterion": ["gini", "entropy", "log_loss"],
    "splitter": ["best", "random"],
    "max_leaf_nodes": [4, 6, 8, 10, 12, 16, 20, 24, 32, None],
    "max_features": [None, "sqrt", "log2", 0.75],
}

STACK_EDGES = [1, 2, 4, 8, 16]
EQUITY_EDGES = [0.2, 0.4, 0.6, 0.8]
CALL_PRICE_EDGES = [0.1, 0.2, 0.33, 0.5, 0.67]
BET_TO_POT_EDGES = [0.01, 0.25, 0.5, 1, 1.5, 2]
POT_EDGES = [4, 8, 16, 32, 64, 128]
RAISE_TO_POT_EDGES = [0.25, 0.5, 1, 1.5, 2]
RANGE_CALL_EDGES = [0.25, 0.5, 1]
RANGE_SPR_EDGES = [1, 2, 4, 8]

METRIC_NAMES = [
    "accuracy", "balanced_accuracy", "log_loss", "mean_true_probability",
    "per_class_precision_recall_f1", "confusion_matrix",
    "majority_class_accuracy", "uniform_probability_log_loss",
    "joint_action_size_accuracy", "pot_relative_raise_mae",
    "pot_relative_raise_median_ae", "tree_depth", "leaf_count",
    "public_action_log_loss", "public_sizing_log_loss", "full_hand_nll",
    "showdown_rank_log_loss", "showdown_brier", "showdown_top_rank_accuracy",
    "reliability_table", "expected_calibration_error",
]


def hand_strength(rank, board_rank):
    if not board_rank or board_rank == "none":
        return "preflop"
    if rank == board_rank:
        return "nuts"
    if rank == "K" or (rank == "Q" and board_rank == "K"):
        return "strong"
    return "weak"


def size_bucket(ratio):
    if ratio <= 0:
        raise ValueError("Aggressive size ratio must be positive")
    for name, edge in zip(SIZE_BUCKETS, SIZE_EDGES):
        if ratio < edge:
            return name
    return SIZE_BUCKETS[-1]


def range_bucket_name(ratio):
    return "extreme" if ratio >= RANGE_SIZE_EDGES[-1] else size_bucket(ratio)


def range_size(ratio, all_in):
    return f"{range_bucket_name(ratio)}|{str(bool(all_in)).lower()}"


def bot_raise_to(view, ratio, prefer_all_in=False):
    pot = view["pot"]
    current = view["current_bet"]
    maximum = view["max_raise_to"]
    fraction = min(ratio, BOT_MAX_POT_RATIO)
    shove = (maximum - current) / pot
    if prefer_all_in and shove <= BOT_MAX_POT_RATIO and size_bucket(shove) == size_bucket(ratio):
        return maximum
    target = current + round(pot * fraction)
    return max(view["min_raise_to"], min(maximum, target))


def size_outcome(ratio, all_in):
    return f"{size_bucket(ratio)}|{str(bool(all_in)).lower()}"


def range_impact(before, after):
    return 0.5 * sum(abs(after[rank] - before[rank]) for rank in "JQK")


def recency_weight(age):
    return 0.5 ** (age / RECENCY_HALF_LIFE)


def blend_weights(hand_count):
    own_base = max(0, hand_count - BLEND_OWN_START)
    own = own_base / (own_base + BLEND_OWN_SCALE)
    archetype = (1 - own) * hand_count / (hand_count + BLEND_ARCHETYPE_SCALE)
    return {"population": 1 - own - archetype,
            "archetype": archetype, "personal": own}
