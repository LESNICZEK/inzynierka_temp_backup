#!/usr/bin/env python3
"""Train compact, player-specific Leduc imitation decision trees.

This is supervised imitation only. It does NOT calculate GTO or CFR policies,
apply equity overrides, or invent actions: it learns the player's logged
fold/continue/raise choice and a compact category for the player's raise size.
All 58 existing feature columns are retained. Categorical types and numeric
representations are normalized identically for training and live prediction.

Examples:
  python train_tree.py --name Dominik --log games.jsonl
  python train_tree.py --name Dominik --log games.jsonl --search-iterations 200 --cv-folds 5 --cv-repeats 3 --jobs 12
  python train_tree.py --name Dominik --prediction-mode sample

Output (always lower-case filename key):
  trained_strategies/dominik_2p.joblib
  trained_strategies/dominik_3p.joblib
"""
from __future__ import annotations

import argparse
import json
import os
import re
import unicodedata
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from leduc_features import (
    FEATURE_COLUMNS, CATEGORICAL, NUMERIC,
    extend_features, size_bucket_from_ratio, estimate_leduc_equity,
    smoothed_tree_predict_proba, FEATURE_SCHEMA_VERSION,
)

ANTE = 1
PREFLOP_OPEN = 2
POSTFLOP_OPEN = 4


def strategy_key(name: str) -> str:
    normalized = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    key = re.sub(r"[^a-z0-9_-]+", "_", normalized.casefold()).strip("_-")
    if not key:
        raise ValueError("Player name does not contain any usable filename characters")
    return key


def parse_card(code):
    if not code or len(str(code)) < 2:
        return None
    text = str(code)
    rank, suit = text[0].upper(), text[1].lower()
    if rank not in ("J", "Q", "K") or suit not in ("s", "h"):
        return None
    return rank, suit


def position_label(seat, order):
    if not order or seat not in order or len(order) <= 1:
        return "middle"
    index = order.index(seat)
    if index == 0:
        return "first"
    if index == len(order) - 1:
        return "last"
    return "middle"


def process_record(record, target_name):
    """Extract one pre-action feature row for each logged decision by target."""
    players = record.get("players", [])
    byseat = {int(p.get("seat", i)): p for i, p in enumerate(players)}
    target_key = str(target_name).strip().casefold()
    hero_seats = {
        seat for seat, player in byseat.items()
        if str(player.get("name", "")).strip().casefold() == target_key
        and player.get("participated", True)
    }
    if not hero_seats:
        return []

    participants = sorted(
        seat for seat, player in byseat.items()
        if player.get("participated", True)
    )
    dealer = int(record.get("dealer_button", 0))
    # A heads-up hand can use seats 0 and 2 in a 3-seat table.
    # Position must therefore use the physical seat array size.
    seat_count = max(1, max(byseat, default=-1) + 1, len(players))
    dealt_order = [
        (dealer + step) % seat_count
        for step in range(1, seat_count + 1)
        if (dealer + step) % seat_count in participants
    ]

    events = record.get("events", [])
    rows = []
    folded: set[int] = set()
    last_aggressor = {"Preflop": None, "Public card": None}
    preflop_aggressor = None
    preflop_closer = None
    preflop_pot = None
    aggression_by_seat = Counter()
    raise_count_by_street = Counter()
    action_count_preflop = 0
    last_raise_size_by_street = {
        "Preflop": PREFLOP_OPEN,
        "Public card": POSTFLOP_OPEN,
    }
    raise_rights = None

    for idx, event in enumerate(events):
        event_type = event.get("type")

        if event_type == "board_revealed":
            prior_preflop = [
                e for e in events[:idx]
                if e.get("type") == "action" and e.get("round") == "Preflop"
            ]
            if prior_preflop:
                preflop_pot = int(
                    prior_preflop[-1].get("pot_after", preflop_pot or 0)
                )

            # The public-card betting round starts with fresh raise rights.
            prior_stacks = None
            if idx > 0:
                for prior in reversed(events[:idx]):
                    if prior.get("type") == "action" and "stacks_after" in prior:
                        prior_stacks = prior["stacks_after"]
                        break

            if prior_stacks is not None:
                raise_rights = {
                    s for s in participants
                    if s not in folded
                    and s < len(prior_stacks)
                    and int(prior_stacks[s]) > 0
                }
            else:
                raise_rights = None
            continue

        if event_type != "action":
            continue

        seat = int(event.get("player", -1))
        street = str(event.get("round", "Preflop"))
        action = str(event.get("action", "")).lower()
        active = [s for s in participants if s not in folded]
        stacks_before = event.get("stacks_before", [])
        bets_before = event.get("bets_before", [])

        if raise_rights is None:
            raise_rights = {
                s for s in active
                if s < len(stacks_before) and int(stacks_before[s]) > 0
            }

        if seat in hero_seats:
            pot = max(1, int(event.get("pot_before", 1)))
            opponents = [s for s in active if s != seat]

            hero_stack = (
                int(stacks_before[seat])
                if 0 <= seat < len(stacks_before) else 0
            )
            opp_stacks = [
                int(stacks_before[s])
                for s in opponents
                if 0 <= s < len(stacks_before)
            ]
            opp_stacks += [0] * max(0, 2 - len(opp_stacks))

            effective_stack = (
                min([hero_stack] + opp_stacks[:len(opponents)])
                if opponents else hero_stack
            )
            spr = effective_stack / pot

            hero_bet = (
                int(bets_before[seat])
                if 0 <= seat < len(bets_before) else 0
            )
            current_bet = max([int(x) for x in bets_before], default=0)
            to_call = max(0, current_bet - hero_bet)
            bet_to_pot = to_call / pot
            call_price = to_call / max(1, pot + to_call)

            raise_count = int(raise_count_by_street[street])
            if to_call == 0:
                bet_level = "not_facing_bet"
            else:
                bet_level = {
                    1: "opening_bet",
                    2: "2-bet",
                    3: "3-bet",
                }.get(raise_count, "4-bet_plus")

            position = position_label(seat, dealt_order)
            private = byseat.get(seat, {}).get("hole_cards")
            board = record.get("board") if street != "Preflop" else None
            board_parsed = parse_card(board)
            private_parsed = parse_card(private)

            opponent_raise_counts = [
                aggression_by_seat.get(s, 0) for s in opponents
            ]
            equity = estimate_leduc_equity(
                private, board, opponent_raise_counts
            )

            opening_size = (
                PREFLOP_OPEN if street == "Preflop" else POSTFLOP_OPEN
            )
            last_raise_size = int(
                last_raise_size_by_street.get(street, opening_size)
            )
            min_raise_increment = last_raise_size
            max_raise_to = hero_bet + hero_stack
            max_raise_increment = max(0, max_raise_to - current_bet)

            can_raise = (
                seat in raise_rights
                and sum(
                    1 for s in active
                    if s < len(stacks_before)
                    and int(stacks_before[s]) > 0
                ) >= 2
                and max_raise_to > current_bet
            )
            can_fold = to_call > 0
            dealer_distance = (
                dealt_order.index(seat) if seat in dealt_order else 0
            )

            # The target describes the action taken. It is never used
            # to construct features for this same decision.
            target_action = None
            target_size = "none"
            target_size_ratio = None

            if action in ("bet", "raise"):
                target_action = "raise"
                actual_to = int(
                    event.get("to", hero_bet + int(event.get("paid", 0)))
                )
                max_target = hero_bet + hero_stack
                ratio = max(0, actual_to - current_bet) / pot
                is_all_in = actual_to >= max_target
                target_size = size_bucket_from_ratio(
                    ratio, is_all_in=is_all_in
                )
                target_size_ratio = float(ratio)

            elif action == "fold":
                target_action = "fold"

            elif action in ("check", "call", "check_call"):
                target_action = "continue"

            if target_action is not None:
                opp_pos = [
                    position_label(s, dealt_order) for s in opponents
                ]
                base = {
                    "street": (
                        "preflop" if street == "Preflop" else "postflop"
                    ),
                    "private_rank": (
                        private_parsed[0] if private_parsed else "unknown"
                    ),
                    "board_rank": (
                        board_parsed[0] if board_parsed else "none"
                    ),
                    "position": position,
                    "bet_level": bet_level,
                    "last_aggressor": (
                        "none" if last_aggressor[street] is None
                        else (
                            "hero"
                            if last_aggressor[street] == seat
                            else "opponent"
                        )
                    ),
                    "preflop_aggressor": (
                        "none" if preflop_aggressor is None
                        else (
                            "hero"
                            if preflop_aggressor == seat
                            else "opponent"
                        )
                    ),
                    "preflop_closer": (
                        "none" if preflop_closer is None
                        else (
                            "hero"
                            if preflop_closer == seat
                            else "opponent"
                        )
                    ),
                    "num_active": str(len(active)),
                    "made_pair": str(
                        bool(
                            private_parsed
                            and board_parsed
                            and private_parsed[0] == board_parsed[0]
                        )
                    ),
                    "opp1_position": (
                        opp_pos[0] if len(opp_pos) > 0 else "none"
                    ),
                    "opp2_position": (
                        opp_pos[1] if len(opp_pos) > 1 else "none"
                    ),
                    "pot": pot,
                    "hero_stack": hero_stack,
                    "opp1_stack": opp_stacks[0],
                    "opp2_stack": opp_stacks[1],
                    "spr": spr,
                    "bet_to_pot": bet_to_pot,
                    "call_price": call_price,
                    "preflop_pot": int(preflop_pot or pot),
                    "equity": equity,
                    "opponent_raises": sum(opponent_raise_counts),
                }

                context = {
                    "min_raise_increment": min_raise_increment,
                    "max_raise_increment": max_raise_increment,
                    "raise_count_this_street": raise_count,
                    "preflop_action_count": action_count_preflop,
                    "dealer_distance": dealer_distance,
                    "last_raise_size": last_raise_size,
                    "can_fold": can_fold,
                    "can_raise": can_raise,
                    "ante": ANTE,
                }

                feature_row = extend_features(base, context)
                feature_row.update({
                    "action": target_action,
                    "size": target_size,
                    "_size_ratio": target_size_ratio,
                    "_game_id": str(
                        record.get("game_id")
                        or record.get("_trainer_game_id")
                        or "missing-game-id"
                    ),
                })
                rows.append(feature_row)

        # Apply the event only after creating its pre-action feature row.
        stacks_after = event.get("stacks_after", stacks_before)

        if action in ("bet", "raise"):
            raise_count_by_street[street] += 1
            aggression_by_seat[seat] += 1
            last_aggressor[street] = seat

            if street == "Preflop":
                preflop_aggressor = seat

            actual_to = int(event.get("to", 0))
            prior_current_bet = max(
                [int(x) for x in bets_before], default=0
            )

            if bool(event.get("full_raise", True)):
                last_raise_size_by_street[street] = max(
                    1, actual_to - prior_current_bet
                )
                raise_rights = {
                    s for s in participants
                    if s not in folded
                    and s != seat
                    and s < len(stacks_after)
                    and int(stacks_after[s]) > 0
                }
            else:
                raise_rights.discard(seat)

        elif action == "fold":
            folded.add(seat)
            raise_rights.discard(seat)

        else:  # check/call
            raise_rights.discard(seat)

        if street == "Preflop":
            preflop_closer = seat
            action_count_preflop += 1

    return rows


def make_group_splits(y, groups, requested_folds, seed, repeats=2):
    """Build repeated, stratified, hand-disjoint CV folds without split warnings."""
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    y = y.reset_index(drop=True)
    groups = groups.reset_index(drop=True)
    counts = y.value_counts()

    if len(counts) < 2 or int(counts.min()) < 2:
        return None, 0

    group_counts = [
        int(groups[y == label].nunique()) for label in counts.index
    ]
    max_folds = min(
        int(requested_folds), int(counts.min()), min(group_counts)
    )
    if max_folds < 2:
        return None, 0

    labels = set(y.astype(str).unique())
    n_repeats = max(1, int(repeats))

    # Use one common fold count for all repeats.
    for n_splits in range(max_folds, 1, -1):
        combined = []
        all_repeats_valid = True

        for repeat in range(n_repeats):
            splitter = StratifiedGroupKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=int(seed + repeat * 7919),
            )

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                candidate = list(
                    splitter.split(np.zeros((len(y), 1)), y, groups)
                )

            rare_warning = any(
                "least populated class" in str(item.message).lower()
                for item in caught
            )
            if rare_warning or len(candidate) != n_splits:
                all_repeats_valid = False
                break

            validation_groups_seen = set()

            for train_idx, valid_idx in candidate:
                train_labels = set(
                    y.iloc[train_idx].astype(str).unique()
                )
                valid_labels = set(
                    y.iloc[valid_idx].astype(str).unique()
                )

                if train_labels != labels or valid_labels != labels:
                    all_repeats_valid = False
                    break

                train_groups = set(groups.iloc[train_idx])
                valid_groups = set(groups.iloc[valid_idx])

                if train_groups.intersection(valid_groups):
                    all_repeats_valid = False
                    break

                if validation_groups_seen.intersection(valid_groups):
                    all_repeats_valid = False
                    break

                validation_groups_seen.update(valid_groups)

            if not all_repeats_valid:
                break

            combined.extend(candidate)

        if all_repeats_valid:
            return combined, n_splits

    return None, 0


def compact_size_labels(y_size, minimum_examples=5):
    """Merge rare adjacent non-all-in size buckets.

    All-in remains a distinct behavioural action and is never merged into
    an ordinary overbet bucket.
    """
    original = [str(x) for x in y_size]
    mapping = {label: label for label in set(original)}
    order = ["small", "medium", "large", "overbet"]

    def current_counts():
        counts = Counter()
        for value in original:
            counts[mapping[value]] += 1
        return counts

    while True:
        counts = current_counts()
        rare = [
            label for label in order
            if counts.get(label, 0) and counts[label] < minimum_examples
        ]
        if not rare:
            break

        label = rare[0]
        index = order.index(label)
        neighbours = []

        if index > 0 and counts.get(order[index - 1], 0) > 0:
            neighbours.append(order[index - 1])

        if index + 1 < len(order) and counts.get(order[index + 1], 0) > 0:
            neighbours.append(order[index + 1])

        if not neighbours:
            break

        # Merge into the adjacent bucket with the most examples.
        destination = max(
            neighbours,
            key=lambda name: (counts[name], -order.index(name)),
        )

        for original_label in list(mapping):
            if mapping[original_label] == label:
                mapping[original_label] = destination

    mapped = [mapping.get(value, value) for value in original]
    return mapped, mapping, Counter(mapped)


def size_representatives(raw_labels, raw_ratios, mapping):
    """Median observed pot-fraction for each merged sizing class."""
    values = defaultdict(list)

    for label, ratio in zip(raw_labels, raw_ratios):
        mapped = mapping.get(str(label), str(label))

        if mapped != "all_in" and ratio is not None:
            try:
                value = float(ratio)
            except (TypeError, ValueError):
                continue

            if value > 0 and value < 1000:
                values[mapped].append(value)

    defaults = {
        "small": 0.25,
        "medium": 0.75,
        "large": 1.25,
        "overbet": 2.0,
    }

    return {
        label: (
            float(median(values[label]))
            if values.get(label)
            else defaults.get(label, 1.0)
        )
        for label in set(mapping.values())
        if label != "all_in"
    }


def _evaluate_tree_candidate(
    params, base, X, y, y_array, splits,
    folds_per_repeat, smoothing_grid
):
    """Evaluate one tree configuration across all grouped CV folds."""
    import numpy as np
    from sklearn.base import clone

    n_repeats = max(
        1, len(splits) // max(1, folds_per_repeat)
    )

    alpha_fold_metrics = {
        alpha: {
            metric: [[] for _ in range(n_repeats)]
            for metric in ("accuracy", "sampled_match", "log_loss")
        }
        for alpha in smoothing_grid
    }

    leaf_counts = []
    depths = []

    for split_index, (train_idx, valid_idx) in enumerate(splits):
        repeat_index = min(
            n_repeats - 1,
            split_index // folds_per_repeat,
        )

        estimator = clone(base).set_params(**params)
        estimator.fit(X.iloc[train_idx], y.iloc[train_idx])

        classes = np.asarray(
            [str(v) for v in estimator.classes_],
            dtype=object,
        )
        class_index = {
            label: i for i, label in enumerate(classes)
        }

        truth = y_array[valid_idx]
        truth_index = np.asarray(
            [class_index[v] for v in truth],
            dtype=int,
        )

        tree = estimator.named_steps["tree"]
        leaf_counts.append(int(tree.get_n_leaves()))
        depths.append(int(tree.get_depth()))

        for alpha in smoothing_grid:
            probabilities = smoothed_tree_predict_proba(
                estimator,
                X.iloc[valid_idx],
                alpha=float(alpha),
            )

            true_probability = np.clip(
                probabilities[
                    np.arange(len(valid_idx)),
                    truth_index,
                ],
                1e-12,
                1.0,
            )

            predicted = classes[np.argmax(probabilities, axis=1)]

            alpha_fold_metrics[alpha]["accuracy"][repeat_index].append(
                float(np.mean(predicted == truth))
            )
            alpha_fold_metrics[alpha]["sampled_match"][repeat_index].append(
                float(np.mean(true_probability))
            )
            alpha_fold_metrics[alpha]["log_loss"][repeat_index].append(
                float(np.mean(-np.log(true_probability)))
            )

    summaries = {}

    for alpha, metric_groups in alpha_fold_metrics.items():
        summaries[alpha] = {
            metric: [
                float(np.mean(fold_values))
                for fold_values in groups
                if fold_values
            ]
            for metric, groups in metric_groups.items()
        }

    return (
        params,
        summaries,
        float(np.mean(leaf_counts)),
        float(np.mean(depths)),
    )


def fit_tree_search(X, y, groups, args, seed):
    """Tune one interpretable tree using repeated hand-grouped validation."""
    import numpy as np
    from sklearn.base import clone
    from sklearn.compose import ColumnTransformer
    from sklearn.model_selection import ParameterSampler
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.tree import DecisionTreeClassifier

    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    groups = groups.reset_index(drop=True)

    # Every feature column in the shared schema is passed to the model.
    cat = [c for c in CATEGORICAL if c in X.columns]
    num = [c for c in NUMERIC if c in X.columns]

    if (
        set(cat + num) != set(FEATURE_COLUMNS)
        or len(cat) + len(num) != len(FEATURE_COLUMNS)
    ):
        raise RuntimeError(
            "Feature schema mismatch: not all 58 feature columns reached the model"
        )

    preprocess = ColumnTransformer([
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            cat,
        ),
        (
            "num",
            "passthrough",
            num,
        ),
    ])

    base = Pipeline([
        ("features", preprocess),
        ("tree", DecisionTreeClassifier(random_state=seed)),
    ])

    splits, folds = make_group_splits(
        y, groups, args.cv_folds, seed, args.cv_repeats
    )

    if splits is None:
        fallback = base.set_params(
            tree__max_depth=4,
            tree__min_samples_leaf=max(3, min(8, len(X) // 20)),
            tree__min_samples_split=8,
            tree__ccp_alpha=0.001,
            tree__class_weight=None,
        )
        fallback.fit(X, y)
        return (
            fallback,
            None,
            0,
            None,
            float(args.fallback_smoothing),
        )

    distributions = {
        "tree__max_depth": [
            2, 3, 4, 5, 6, 7, 8, 10, None
        ],
        "tree__min_samples_split": [
            4, 6, 8, 10, 12, 16, 20, 24, 32
        ],
        "tree__min_samples_leaf": [
            2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 30
        ],
        "tree__ccp_alpha": [
            0.0, 0.00005, 0.0001, 0.0003, 0.0007,
            0.0015, 0.003, 0.006, 0.01
        ],
        "tree__criterion": [
            "gini", "entropy", "log_loss"
        ],
        "tree__splitter": [
            "best", "random"
        ],
        "tree__max_leaf_nodes": [
            4, 6, 8, 10, 12, 16, 20, 24, 32, None
        ],
        "tree__max_features": [
            None, "sqrt", "log2", 0.75
        ],
    }

    candidates = list(ParameterSampler(
        distributions,
        n_iter=max(1, int(args.search_iterations)),
        random_state=seed,
    ))

    smoothing_grid = list(args.smoothing_grid)
    if not smoothing_grid:
        smoothing_grid = [float(args.fallback_smoothing)]

    # Parallelize independent tree configurations. Each worker evaluates
    # every validation fold for one configuration sequentially. This avoids
    # nested parallelism and keeps shared data in memory.
    #
    # sklearn.utils.parallel propagates scikit-learn runtime configuration
    # into Joblib workers, avoiding the wrapper warning from direct Joblib use.
    from sklearn.utils.parallel import Parallel, delayed
    from threadpoolctl import threadpool_limits

    y_array = y.astype(str).to_numpy()
    worker_count = (
        min(int(args.jobs), len(candidates))
        if args.jobs > 0
        else -1
    )

    candidate_results = []

    parallel = Parallel(
        n_jobs=worker_count,
        prefer="threads",
        verbose=args.parallel_verbose,
        batch_size=1,
        pre_dispatch="2*n_jobs",
        return_as="generator_unordered",
    )

    # Decision trees are not internally parallel. Limit any linked
    # BLAS/OpenMP pools to one thread to avoid oversubscription.
    with threadpool_limits(limits=1):
        for result in parallel(
            delayed(_evaluate_tree_candidate)(
                params,
                base,
                X,
                y,
                y_array,
                splits,
                folds,
                smoothing_grid,
            )
            for params in candidates
        ):
            candidate_results.append(result)

    evaluated = []
    objective = (
        "accuracy"
        if args.prediction_mode == "mode"
        else "sampled_match"
    )

    for params, alpha_metrics, mean_leaves, mean_depth in candidate_results:
        for alpha in smoothing_grid:
            metric_lists = alpha_metrics[alpha]

            # Entries are repeat-level means, not individual folds.
            # Repeated folds overlap in training data, so treating every
            # fold as independent would understate the standard error.
            values = metric_lists[objective]
            mean_score = float(np.mean(values))

            score_se = (
                float(
                    np.std(values, ddof=1) / np.sqrt(len(values))
                )
                if len(values) > 1
                else 0.0
            )

            evaluated.append({
                "params": params,
                "alpha": float(alpha),
                "objective": objective,
                "mean_score": mean_score,
                "score_se": score_se,
                "accuracy": float(np.mean(metric_lists["accuracy"])),
                "sampled_match": float(np.mean(metric_lists["sampled_match"])),
                "log_loss": float(np.mean(metric_lists["log_loss"])),
                "mean_leaves": mean_leaves,
                "mean_depth": mean_depth,
                "n_folds": len(values),
            })

    if not evaluated:
        raise RuntimeError(
            "Tree hyperparameter search produced no validation candidates"
        )

    best = max(
        evaluated,
        key=lambda item: item["mean_score"],
    )

    threshold = best["mean_score"] - best["score_se"]
    eligible = [
        item for item in evaluated
        if item["mean_score"] >= threshold
    ]

    # One-standard-error rule: prefer the smallest tree whose score
    # is statistically close to the best observed candidate.
    selected = min(
        eligible,
        key=lambda item: (
            item["mean_leaves"],
            item["mean_depth"],
            -item["mean_score"],
            item["log_loss"],
        ),
    )

    fitted = clone(base).set_params(**selected["params"])
    fitted.fit(X, y)

    score = {
        "accuracy": selected["accuracy"],
        "sampled_match": selected["sampled_match"],
        "log_loss": selected["log_loss"],
        "objective": selected["objective"],
        "cv_score": selected["mean_score"],
        "cv_score_se": selected["score_se"],
        "mean_cv_leaves": selected["mean_leaves"],
        "mean_cv_depth": selected["mean_depth"],
    }

    selected_params = dict(selected["params"])
    selected_params["one_se_candidates"] = len(eligible)
    selected_params["searched_candidates"] = len(candidates)
    selected_params["selected_smoothing"] = selected["alpha"]

    return (
        fitted,
        score,
        folds,
        selected_params,
        selected["alpha"],
    )


def write_tree_diagnostics(model_path, payload):
    """Write readable tree rules and aggregate feature importance by column."""
    import csv
    from sklearn.tree import export_text

    output_dir = model_path.parent
    stem = model_path.stem

    for model_key, suffix, title in (
        ("pipeline", "action", "Action tree"),
        ("size_model", "sizing", "Sizing tree"),
    ):
        pipeline = payload.get(model_key)
        if pipeline is None:
            continue

        transformer = pipeline.named_steps["features"]
        estimator = pipeline.named_steps["tree"]

        transformed_names = list(
            transformer.get_feature_names_out()
        )

        tree_text = export_text(
            estimator,
            feature_names=transformed_names,
            max_depth=12,
            decimals=3,
        )

        text_path = output_dir / f"{stem}_{suffix}_tree.txt"

        with text_path.open("w", encoding="utf-8") as handle:
            handle.write(
                f"{title} for {payload['name']} "
                f"({payload['players']} active players)\n"
            )
            handle.write(
                "Imitation model; rules are learned from the player's logged decisions.\n\n"
            )
            handle.write(tree_text)

        grouped = defaultdict(float)
        importances = estimator.feature_importances_

        for transformed_name, importance in zip(
            transformed_names, importances
        ):
            raw_name = transformed_name.split("__", 1)[-1]
            original = raw_name

            if transformed_name.startswith("cat__"):
                candidates = [
                    col for col in payload["categorical"]
                    if raw_name == col or raw_name.startswith(col + "_")
                ]
                if candidates:
                    original = max(candidates, key=len)

            elif transformed_name.startswith("num__"):
                original = raw_name

            grouped[original] += float(importance)

        csv_path = output_dir / f"{stem}_{suffix}_feature_importance.csv"

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(["feature_column", "importance"])
            writer.writerows(
                sorted(
                    grouped.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )
            )


def main():
    parser = argparse.ArgumentParser(
        description="Train player-specific Leduc imitation decision trees (no CFR/GTO)."
    )

    parser.add_argument(
        "--name",
        required=True,
        help="Exact player name in the JSONL log; case-insensitive",
    )
    parser.add_argument("--log", default="games.jsonl")
    parser.add_argument("--out", default="trained_strategies")

    parser.add_argument(
        "--search-iterations",
        type=int,
        default=160,
        help="Randomized tree configurations per model (default: 160)",
    )
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument(
        "--cv-repeats",
        type=int,
        default=4,
        help="Repeat hand-grouped CV with different partitions (default: 4)",
    )

    default_jobs = min(12, os.cpu_count() or 1)

    parser.add_argument(
        "--jobs",
        type=int,
        default=default_jobs,
        help=(
            f"Parallel candidate workers (default: {default_jobs}; "
            "use 6 or 8 if the laptop gets hot)"
        ),
    )

    parser.add_argument(
        "--parallel-verbose",
        type=int,
        default=10,
        help="Joblib progress output level; 0 disables progress (default: 10)",
    )

    parser.add_argument(
        "--prediction-mode",
        choices=("mode", "sample"),
        default="mode",
        help=(
            "mode=most likely action for closest exact imitation; "
            "sample=preserve mixed action frequencies"
        ),
    )

    parser.add_argument(
        "--smoothing-grid",
        default="0,0.5,1,2,4,8",
        help="Comma-separated leaf probability smoothing values searched inside grouped CV",
    )

    parser.add_argument(
        "--fallback-smoothing",
        type=float,
        default=1.0,
        help="Smoothing used only when grouped CV is impossible",
    )

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use 8 search configurations and one CV repeat",
    )

    args = parser.parse_args()

    try:
        import joblib
        import pandas as pd
    except ImportError as exc:
        raise SystemExit(
            "Install dependencies: "
            "python -m pip install scikit-learn pandas joblib threadpoolctl"
        ) from exc

    if (
        args.search_iterations < 1
        or args.cv_folds < 2
        or args.cv_repeats < 1
        or args.fallback_smoothing < 0
    ):
        parser.error(
            "search-iterations must be >= 1, cv-folds >= 2, "
            "cv-repeats >= 1, and fallback-smoothing >= 0"
        )

    if args.jobs == 0 or args.jobs < -1:
        parser.error("--jobs must be -1 (all CPUs) or a positive integer")

    try:
        args.smoothing_grid = sorted({
            float(x.strip())
            for x in args.smoothing_grid.split(",")
            if x.strip()
        })
    except ValueError:
        parser.error(
            "--smoothing-grid must be comma-separated non-negative numbers"
        )

    if (
        not args.smoothing_grid
        or any(x < 0 for x in args.smoothing_grid)
    ):
        parser.error(
            "--smoothing-grid must contain at least one non-negative value"
        )

    log_path = Path(args.log).expanduser()
    if not log_path.exists():
        raise SystemExit(f"Log file not found: {log_path}")

    rows = []
    malformed = 0

    with log_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue

            # Stable unique fallback if the record lacks game_id.
            record["_trainer_game_id"] = str(
                record.get("game_id") or f"line-{line_no}"
            )

            extracted = process_record(record, args.name)
            rows.extend(extracted)

    if malformed:
        print(f"Ignored {malformed} malformed JSONL lines")

    if not rows:
        raise SystemExit(
            f"No decisions for player {args.name!r} found in {log_path}"
        )

    name_key = strategy_key(args.name)
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.quick:
        args.search_iterations = 8
        args.cv_repeats = 1

    print(
        f"Training search: {args.search_iterations} tree configurations × "
        f"{args.cv_repeats} CV repeat(s), {args.jobs} worker(s), "
        f"prediction mode={args.prediction_mode}",
        flush=True,
    )

    for player_count in (2, 3):
        examples = [
            r for r in rows
            if int(r["num_active"]) == player_count
        ]

        print(
            f"\n{player_count}-player model: "
            f"{len(examples)} decisions for {args.name!r}",
            flush=True,
        )

        if len(examples) < 30:
            print(
                "  Skipped: at least 30 decisions are required; "
                "more is strongly recommended."
            )
            continue

        frame = pd.DataFrame(
            [
                {c: r.get(c) for c in FEATURE_COLUMNS}
                for r in examples
            ],
            columns=FEATURE_COLUMNS,
        )

        y_action = pd.Series(
            [r["action"] for r in examples],
            name="action",
        )

        groups = pd.Series(
            [r["_game_id"] for r in examples],
            name="game_id",
        )

        unique_hands = int(groups.nunique())

        action_counts = {
            str(k): int(v)
            for k, v in y_action.value_counts().items()
        }

        print(f"  Unique hands: {unique_hands}")
        print(
            f"  Preserved feature columns: {len(FEATURE_COLUMNS)} "
            f"(legacy 22 + appended {len(FEATURE_COLUMNS) - 22})"
        )
        print(f"  Action counts: {action_counts}", flush=True)

        action_model, action_score, action_folds, action_params, action_smoothing = (
            fit_tree_search(
                frame,
                y_action,
                groups,
                args,
                seed=42 + player_count,
            )
        )

        if action_score is not None:
            print(
                f"  Grouped-CV top-action accuracy: "
                f"{action_score['accuracy']:.3f}"
            )
            print(
                f"  Grouped-CV sampled imitation match: "
                f"{action_score['sampled_match']:.3f}"
            )
            print(
                f"  Grouped-CV action log loss: "
                f"{action_score['log_loss']:.3f} "
                f"({action_folds} folds per repeat; "
                f"{args.cv_repeats} repeats)"
            )
            print(
                f"  CV objective ({args.prediction_mode} mode): "
                f"{action_score['cv_score']:.3f} "
                f"± {action_score['cv_score_se']:.3f}"
            )
            print(
                f"  Selected leaf smoothing: {action_smoothing:g}"
            )
            print(
                f"  Selected action-tree parameters: {action_params}"
            )
        else:
            print(
                "  Action CV unavailable: not enough independent "
                "examples in every action class; fitted a conservative "
                "tree without a CV score."
            )

        # Conditional sizing policy: learn sizing only from recorded raises.
        raise_mask = y_action == "raise"

        raw_sizes = [
            r["size"]
            for r, keep in zip(examples, raise_mask)
            if keep
        ]

        raw_size_ratios = [
            r.get("_size_ratio")
            for r, keep in zip(examples, raise_mask)
            if keep
        ]

        size_labels, size_mapping, size_counts = compact_size_labels(
            raw_sizes,
            minimum_examples=5,
        )

        size_medians = size_representatives(
            raw_sizes,
            raw_size_ratios,
            size_mapping,
        )

        size_model = None
        size_score = None
        size_folds = 0
        size_params = None
        size_smoothing = float(args.fallback_smoothing)

        default_size = (
            Counter(size_labels).most_common(1)[0][0]
            if size_labels else "medium"
        )

        if len(raw_sizes) >= 20 and len(set(size_labels)) >= 2:
            size_X = frame.loc[raise_mask].reset_index(drop=True)
            size_y = pd.Series(size_labels, name="size")
            size_groups = groups.loc[raise_mask].reset_index(drop=True)

            (
                size_model,
                size_score,
                size_folds,
                size_params,
                size_smoothing,
            ) = fit_tree_search(
                size_X,
                size_y,
                size_groups,
                args,
                seed=142 + player_count,
            )

            if size_score is not None:
                print(
                    f"  Grouped-CV sizing top-category accuracy: "
                    f"{size_score['accuracy']:.3f}"
                )
                print(
                    f"  Grouped-CV sizing sampled imitation match: "
                    f"{size_score['sampled_match']:.3f}"
                )
                print(
                    f"  Grouped-CV sizing log loss: "
                    f"{size_score['log_loss']:.3f} "
                    f"({size_folds} folds per repeat; "
                    f"{args.cv_repeats} repeats)"
                )
                print(
                    f"  Selected sizing smoothing: {size_smoothing:g}"
                )
                print(
                    f"  Selected sizing-tree parameters: {size_params}"
                )
            else:
                print(
                    "  Sizing CV unavailable: too few independent "
                    "examples per size class; fitted a conservative "
                    "tree without a CV score."
                )
        else:
            print(
                f"  Sizing model skipped: {len(raw_sizes)} raise examples "
                f"or too few size categories; default size is {default_size}."
            )

        size_counts_dict = {
            str(k): int(v)
            for k, v in Counter(size_labels).items()
        }

        if any(k != v for k, v in size_mapping.items()):
            print(f"  Rare size-category merges: {size_mapping}")

        print(f"  Size class counts after compacting: {size_counts_dict}")

        # Training accuracy is only a diagnostic, never evidence
        # of generalization. Selection uses hand-grouped CV.
        train_accuracy = float(
            action_model.score(frame, y_action)
        )

        model_path = out_dir / f"{name_key}_{player_count}p.joblib"

        payload = {
            "version": 5,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "trainer": "grouped-tree-imitation-v5",
            "prediction_mode": args.prediction_mode,
            "pipeline": action_model,
            "size_model": size_model,
            "size_default": default_size,
            "size_representatives": size_medians,

            # Separate smoothing values for action and sizing.
            "probability_smoothing": float(action_smoothing),
            "action_probability_smoothing": float(action_smoothing),
            "size_probability_smoothing": float(size_smoothing),

            "features": list(FEATURE_COLUMNS),
            "categorical": list(CATEGORICAL),
            "numeric": list(NUMERIC),

            "name": args.name,
            "name_key": name_key,
            "players": player_count,
            "examples": len(frame),
            "unique_hands": unique_hands,

            "action_class_counts": action_counts,
            "size_class_counts": size_counts_dict,
            "size_label_mapping": size_mapping,

            "action_grouped_cv_accuracy": (
                action_score["accuracy"] if action_score else None
            ),
            "action_grouped_cv_sampled_match": (
                action_score["sampled_match"] if action_score else None
            ),
            "action_grouped_cv_log_loss": (
                action_score["log_loss"] if action_score else None
            ),

            "size_grouped_cv_accuracy": (
                size_score["accuracy"] if size_score else None
            ),
            "size_grouped_cv_sampled_match": (
                size_score["sampled_match"] if size_score else None
            ),
            "size_grouped_cv_log_loss": (
                size_score["log_loss"] if size_score else None
            ),

            "action_best_params": action_params,
            "size_best_params": size_params,
            "training_accuracy_diagnostic_only": train_accuracy,
        }

        joblib.dump(payload, model_path)

        print(
            f"  Training accuracy (diagnostic only): "
            f"{train_accuracy:.3f}"
        )
        print(f"  Size representatives (pot fractions): {size_medians}")
        print(f"  Saved: {model_path}")

        write_tree_diagnostics(model_path, payload)

    print(
        "\nTraining complete. This is supervised player imitation; "
        "no CFR/GTO policy is used."
    )
    print(
        "All 58 feature columns are preserved "
        "(22 legacy + 36 normalized/bucketed)."
    )
    print(
        f"Prediction mode: {args.prediction_mode} "
        f"({'deterministic most-likely action' if args.prediction_mode == 'mode' else 'sample from learned action probabilities'})."
    )


if __name__ == "__main__":
    main()