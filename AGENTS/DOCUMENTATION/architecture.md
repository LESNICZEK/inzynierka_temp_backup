# Leduc research architecture

This file is the project memory. Keep it aligned with the implementation.
See `TUTORIAL.md` for runnable workflows and `cheatsheet.txt` for 5–10
frequent commands in at most 20 lines. Keep Python simple and untyped.
Leave Git operations to the user. Never edit `rules.txt` or `prompt.txt`.

## Runtime and data flow

All source paths below are relative to `src/leduc/`. `cli.py` dispatches
commands, `paths.py` resolves project data and checks artifact names, and
`model_spec.py` defines the shared feature lists, model versions, size
boundaries, smoothing and adaptation settings.

- `game.py` owns the deck, turns, legal moves, payouts and event snapshots.
  `session.play_hand` drives humans, heuristic bots and tree players through
  the same start, decision and end hooks. It publishes the decision before
  applying the action and the resulting state afterwards.
- `observations.py` separates public state, the actor's decision view,
  completed server records and redacted observer records. Decisions include
  the actor's own card, current board and legal limits. They exclude other
  cards and future events. Only a genuine showdown reveals the target card
  to an observer. Spectators have no private blocker.
- `records.py` validates completed `leduc-gui/2` hands, reports invalid
  JSONL lines and locks appends. Keep existing `games.jsonl` data intact.
  GUI history can replay every dealt card from completed server records.
  Predictor memory and live forecasts use restricted information.
- Engine, heuristic, GUI and simulation support two or three seats.
  Tree players, range learning and action forecasts require heads-up play
  from the start. A fold does not turn a three-player record into training data.

## Game and simulation

Six cards (J/Q/K in two suits), one private card per participant, one public
card after preflop. Antes cost one chip and do not count as street bets.
Action starts clockwise after the dealer on both streets. Pairs beat high
cards, suits never break ties. Settlement handles side pots, refunds and
clockwise odd chips. Hand payoffs sum to zero.

Players submit fold, check_call or raise with an integer street target.
The opening minimum is 2 preflop and 4 postflop. A full raise increases the
price by at least the previous full increment and reopens betting. Only
an all-in may be short. It does not restore spent raising rights. Calls
are capped by stack. A fold ending the hand reveals no future board.

`players.py` uses a queue for the human and seeded per-hand styles for
the heuristic. `simulation.py` derives deals and policy RNGs from the seed,
spot and rotation. Each spot fixes cards, dealer and distinct stacks in
20–100. Rotating policies through all seats gives N hands per N-player
spot. Worker scheduling does not control deals. Simulation output belongs
in `SIMULATIONS/`. `analysis.py` measures observed human chip results.

## Tree imitation

`DominikOctober` is the current 59-feature tree. Use predictor `strength500`
with bot nickname `DominikTree`.

`tree/features.py` replays eligible hands and builds pre-action features
through the same function used in `tree_player.py`. Features include own
rank, board, betting history, position, legal bounds and heuristic
range-weighted equity. History tokens encode street, relative actor,
action and, for aggression, all-in status and size. Both 59-feature
layouts include `made_pair` and `hand_strength`. Before reveal strength
is preflop. On the board, a pair is nuts, the higher remaining rank is
strong and the lower is weak. Only the public board and candidate rank
enter this shared function.

`tree/train.py` filters by nickname, kind and optional UTC interval
(inclusive after, exclusive before), excluding generated tree targets.
It compares original and compact history features using grouped hands,
preferring compact within one standard error of the original. It fits
fold/continue/raise and conditional sizing separately. Each action row
gets weight sqrt(N / strength frequency count), computed inside each fit.
This helps rare hands influence the learned splits. Labels stay unchanged,
including folds with nuts. Search encodes each training fold once for all
configurations. Sizing uses unweighted rows. Rare size classes
merge within all-in status. Evaluation uses held-out hands when available.
Deployment refits on eligible rows. `TREE_MODELS/<strategy>/heads_up/`
stores the model, reports, metrics and provenance.

`tree/artifacts.py` validates v1 (58 features) and v2 (59) layouts.
`tree/fast.py` compiles feature encoding and smoothed leaf probabilities.
The player takes the action argmax and continues on illegal folds or raises.
It sums the all-in and ordinary probabilities within each size bucket,
chooses the most probable bucket, then uses its ordinary median if available.
A preferred shove can replace that size only inside the same bucket and
within two pots. Both bot policies cap the increment at two pots before
clamping to legal bounds. A short stack can still force an all-in. A
heads-up shove removes the reply raise. Humans retain the full legal range.
Tree report sizing metrics score the learned joint labels before runtime
sizing. The predictor observes play without access to the opponent tree.

## Shared Bayesian model

`range/contexts.py` builds public pre-action contexts. Server and observer
replay use the engine with placeholder cards and the public board, so
minimum raises, short all-ins and legal actions agree with live play.
Only server training attaches private rank labels. The board enters a
decision context only after reveal. A v1 foundation keeps the original
rank-based backoff. V2 preflop counts use private rank. Postflop levels
0–5 retain board and candidate rank. Levels 6–10 pool actions and sizes
by strength across boards. They successively drop position and raise count,
call price, raising rights and facing status. Personal hard and soft labels
use the same mapping. The broadest cell keeps ranks and strengths separate.

`range/model.py` estimates action probabilities by rank and context.
Each level smooths counts toward the broader distribution with alpha 8,
starting from a uniform prior. When a v2 postflop player can only call or
fold, raises in broader counts contribute to continuing. V2 postflop
distributions mix in 2% uniform mass across allowed outcomes to temper
overconfidence from repeated sparse evidence. Illegal actions are removed and the remaining
mass normalized. Bets and raises have a conditional distribution over
(size, all-in). The size ratio is (target − previous price) / pot before
the action. The five lower-inclusive buckets start at 0, 20%, 40%, 70%
and 110%. Calls remain calls even when all-in.

`range/foundation.py` trains immutable population, human Dominik and
heuristic count tables from server labels, excluding tree targets.
`PREDICTORS_MEMORY/_foundations/<version>/` contains compressed counts,
diagnostics and provenance. Foundation diagnostics are in-sample.
New versions default to `foundation-v2-<12 hash characters>`. Use
`replay-range` with a fresh ID to rebuild personal counts for a new
foundation. Never reuse v1 cache cells as v2 training data.

`RangeInference` starts with equally likely physical cards after blockers.
Each target action multiplies their mass by its likelihood and, when
aggressive, its size likelihood. Board reveal removes one physical card.
A target fold freezes the range. `range/live.py` keeps separate unnormalized
card likelihoods per expert, mixes them with the approved weights and
normalizes across cards before summing by rank. A fresh target uses only
population. `range/explain.py` ranks evidence by half the sum of absolute
rank probability changes. This measures movement, not accuracy.

## Personal learning and storage

`range/adapt.py` updates once per approved target hand. The recency factor
is 0.5 raised to (age / 150). Showdowns contribute weight 1 to the revealed
rank. Hidden hands distribute weight 0.4 over posterior ranks using the
whole observed sequence. Earlier soft assignments decay without refitting.
The lower recency-weighted public hand negative log likelihood selects
Dominik or heuristic. The personal model adds decayed evidence to that
expert's counts without changing the foundation.

For n approved hands, x = max(0, n − 20). Personal weight is x / (x + 50).
Archetype weight is (1 − personal) × n / (n + 10). Population gets the
remainder. Personal influence starts after 21 imports and reaches 50%
after 70. Raw hand count controls the mix. Changing parameters does not
recompute saved counts. Use `replay-range` into a fresh ID for comparisons.

`range/memory.py` binds a predictor ID to a foundation and keys targets by
nickname. `observer_games.jsonl` stores approved views. `online.sqlite3`
caches cells, statistics, seen (game ID, target seat) pairs and the log
offset. Synchronization replays missing log tails under a write lock.
`stats.json` summarizes target evidence. Explicit imports are idempotent.
`observe-range` imports both spectator views. GUI imports run in a worker,
and each active hand retains its initial snapshot until the next hand.

## Action forecasts and GUI

`range/actions.py` reads the same inference object, counts, archetype and
weights as the range panel. There is no separate training or storage.
For each expert and rank, multiply its legal action distribution by the
conditional size distribution for aggression. Mask sizes to attainable
integer targets, then combine all-in and ordinary bets in the same bucket.
Weight each expert's forecast by its mixture weight times its remaining
card mass for that rank. Normalizing within a rank gives the J/Q/K forecast.
Summing joint mass across ranks before normalization gives the full range.
Blocked ranks have no forecast.

`gui/controller.py` runs the session in a Qt worker. `gui/main_window.py`
displays legal controls, live table, action feed, expert weights, range bars
and up to three evidence rows. On entering a rank label, bar or Full range,
`gui/forecast.py` builds a bordered Qt grid during the human turn. Leaving the
widget or submitting hides it. Rows are human moves, columns are attainable
opponent replies and green cells mark row maxima. A closing check gets a
no-reply note. Fold and call have no reply rows.
Each forecast branches from a replay of the public prefix. Try an opening
check, the legal minimum, rounded increases of 10%, 30%, 50%, 75%, 100%,
150%, 200% and 250% of the pot, and the spin box value when in range.
The final target is the smaller of the maximum and the current price plus
2.5 pots rounded down. Deduplicate chip targets. The cap only affects rows,
never legal opponent predictions or manual controls.
Only immediate same-street replies are predicted. No branch changes the live hand.
`gui/history.py` replays server hands. `gui/predictor.py` shows observer data.

## Evaluation and checks

- `evaluate-range` in `range/evaluation.py` scores the final pre-reveal
  range against server truth, with a blocker-only baseline, CSV, SVG and
  summary. It learns after scoring unless frozen with `--no-learn`.
- `evaluate-actions` in `range/action_evaluation.py` runs one CLI-only
  target per command. DominikTree (default artifact DominikOctober) plays
  HeuristicBot. Training uses fresh in-memory observer learning at seed + 1.
  Testing uses the supplied seed and frozen counts for both variants.
  Score every target decision before updating the current hand. Select the
  actual-rank forecast only for offline scoring and also score the estimated
  range. Each bet or raise must match its size bucket. Report top-choice
  accuracy, mean negative log probability and mean true probability.
  The report also scores the final pre-reveal rank distribution and
  breaks actual-rank forecasts down by strength and facing an all-in.
  Fold probabilities and counts include only decisions facing a wager.
  Uniform guessing gives expected accuracy 1/k and loss ln(k) for k legal
  outcomes per decision. Always check/call gives a passive accuracy baseline.
- Preserve all tests. Run `QT_QPA_PLATFORM=offscreen .venv/bin/python -B -m pytest -q`
  from the repository root before handover. Tests cover engine invariants,
  replay, tree equivalence, redaction, learning, frozen evaluation,
  legal forecasts and invisible Qt interactions. Use temporary outputs for
  tests. Keep benchmark commands in the tutorial.
