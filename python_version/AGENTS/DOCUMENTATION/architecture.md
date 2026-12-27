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
  `session.play_hand` drives humans, heuristic, tree and ALMM players through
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
  ALMM, tree players, range learning and action forecasts require heads-up play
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

`DominikOctober` is the current 59-feature tree. Use predictor `tree_memory_v4`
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
within two pots. Heuristic and tree policies cap the increment at two pots before
clamping to legal bounds. A short stack can still force an all-in. A
heads-up shove removes the reply raise. Humans retain the full legal range.
Tree report sizing metrics score the learned joint labels before runtime
sizing. The predictor observes play without access to the opponent tree.

## Heads-up ALMM

`almm_player.py` implements `ALMMPlayer` through the same Player hooks.
Its proper state is a public replay of Game, own card and joint mass over
(expert, opponent rank). Each search starts at time zero. Each action or board
advances time by one. The deterministic transition for a fixed decision or
observed outcome extends the scheduling example with probabilistic outcomes.
Legal actions come from Game. Invalid states raise, and every valid completed
hand is a goal, including losses. SearchGame defers unseen boards and
showdowns. Search scores heads-up showdowns using game.hand_value for each rank.
Only the smaller contribution is at risk. Ties leave both stacks unchanged.
For board rank r given opponent rank k, probability is
(2 − [own rank = r] − [k = r]) / 4. Every feasible rank stays in the belief.

Maximize expected final stack, once per observable state. Opponent moves and
boards take probability-weighted means. Condition the joint belief separately
on each observed branch. Models are frozen per hand. Cache only conditional
reply distributions within the frozen model. No imagined hand is imported.
Ranges use the same attainable size mask for forecasting and likelihoods.
Live observations preserve all-in labels. Search merges near-shove representatives.

Exact mode enumerates integer sizes uniformly within each predicted label.
Normal play caps ordinary root increments at 250% of the current pot,
including the low integer targets and short-stack enumeration. A shove
is a separate choice only below 350%. Ratios measure target minus current
price over pot before acting. Depth 2–3 uses pot, depth 4+ uses two thirds
of the pot, rounded and clamped to legal bounds including short all-ins. Ordinary opponent sizes use
representatives and merge deeper. ALMM caps its own normal-play targets
at the opponent's street bet plus remaining stack, or the legal minimum
if higher. Exact mode keeps all sizes. Discard the least probable replies
within a combined budget of 0.05% at step one, quadrupling per step up
to 1%, then renormalize. Boards and exact mode never use this filter.
This approximation is separate from safe pruning using the initial stack
plus the smaller initial stack as the upper bound on final chips.
`exact=True, prune=False` is the small-stack reference.

GUI requires `--bots almm --foundation PATH`. Human --predictor memory
imports only on request from seat 0. Optional --almm-predictor requires
a distinct ID and automatically imports each completed hand from seat 1
before the next snapshot for the human nickname. Without it ALMM uses
population only. Hide opponent predictions defaults on against ALMM and
only toggles visibility, retaining space for the panel.
After completion, History → ALMM decisions opens `gui/almm_tree.py` with lazy expansion,
EV relative to root and parent stacks, probability, range and matched path.
One tree per decision. Each node stores its computed descendant count
excluding itself. The root includes the actual prior range updates from the
bot’s perspective. GUI hands persist compressed trees by game ID in
`<log>.trees/` before predictor import. History loads only the selected hand,
without running inference again. Reconstructed archives are labeled.
Simulations omit trees and share frozen forecasts per worker process.
Each executed ALMM event stores search_ns (monotonic elapsed nanoseconds)
and search_seconds (four-decimal string). Time evaluate only, including tree
construction when enabled. Exclude state replay, UI and persistence.
Tree roots copy the event time after play. Old records have no timing.
Compare seeded runs excluding both timing fields.

`simulate` accepts one almm against heuristic or tree:STRATEGY. Default is
population. Optional `--train-hands N` uses the evaluate-actions observer
protocol. Alternatively `--probe-hands N` calibrates a stationary CountModel
in memory against that bot on separate deals at seed + 1. In `range/probes.py`
a card-independent sampler checks, calls or raises across legal sizes.
Only observer records enter calibration. Showdowns have weight 1, hidden
ranks use foundation posterior labels at weight 0.4. No recency decay in
this batch. Freeze before testing at seed with both rotations of each spot.
Report net chips per hand and a bootstrap interval clustered by base spot.

### October 2026 foundation and reproducible calibration

The active directory is `PREDICTORS_MEMORY/_foundations/foundation-v4-october-calibrated`.
`ALMM` and `Dominik` use this path. Migration replayed all 17 approved ALMM
observer records unchanged, including game 8fc741bb. Dominik had no imports.
The GUI does not import synthetic games. The personal expert's weight is
zero through hand 15, while archetype selection and mixing start earlier.

The older v3 snapshot (SHA prefix 2e0d403bf97c) used 303 eligible heads-up
hands from 843 lines across October, November and December. The imitation
tree DominikOctober used a pre-November cutoff. The new foundation selects
UTC finish times in [2026-10-01, 2026-11-01) from `games.jsonl`. Its
`model.json.gz` holds 180 real hands' counts, 688 population decisions,
321 human Dominik decisions and 355 heuristic decisions. Tree and ALMM
targets are excluded. Compare the eligible game_manifest_hash in
`provenance.json` after rebuilding, since later hands change the full log hash.

Keep these four raw JSONL files for retraining. Each line is a complete
server hand with cards, actions, contributions and payouts. These are
offline simulation labels, never live inputs to the search.

| Relative path | Hands | Source |
|---|---:|---|
| `SIMULATIONS/october-cal-DominikOctober-91262/games.jsonl` | 1000 | ALMM vs DominikOctober |
| `SIMULATIONS/october-cal-HeuristicBot-91262/games.jsonl` | 1000 | ALMM vs HeuristicBot |
| `SIMULATIONS/october-short-stack.jsonl` | 1200 | Scripted probe vs both bots |
| `SIMULATIONS/october-open-bets.jsonl` | 3840 | Ordinary bets with raising available |

Both ALMM runs used the uncalibrated `foundation-v3-october-2026`,
500 spots with both seat rotations, seed 91262 and no personal training.
Each run's config.json records the deals, names and model hashes. The
two runs reuse spot IDs, so distinguish games by opponent and game ID.
The short-stack probe tries to reserve 1, 5, 12, 24 or 32 chips from
91, then shoves when checked to or first to act. It covers all 120
ordered deals per reserve per bot. To regenerate it use
`.venv/bin/python -B -m leduc.range.short_stack_probe NEW.jsonl`.
The open-bet probe varies the preflop opening (5, 10, 20, 40) and postflop
bet (4, 6, 9, 14) over the same deals against both policies. Regenerate
with `.venv/bin/python -B -m leduc.range.short_stack_probe --deep NEW.jsonl`.
Never overwrite the original logs. Timing, IDs and timestamps can vary.

`range/calibration.py` extracts only opponent responses to ALMM or the
probe, never ALMM's own choices. The separate `calibration.json` stores
source paths keyed by file SHA-256 and 10,328 observations from 7,040 hands as
[hits, observations]. A raise can contribute to both fold and size data. Only the population expert reads this file.
The other decisions remain available for future experiments. Keep the
sidecar with the foundation. Without it the loader uses the base model
alone. Simulation configs hash both artifacts when present.

Rebuild from the leduc2or3player root into an unused directory. No
simulation rerun or old personal database is required for this step.

```bash
.venv/bin/python -B -m leduc train-foundation \
  --log games.jsonl --month 2026-10 --version october-rebuild-01 \
  --calibration-log SIMULATIONS/october-cal-DominikOctober-91262/games.jsonl \
  --calibration-log SIMULATIONS/october-cal-HeuristicBot-91262/games.jsonl \
  --calibration-log SIMULATIONS/october-short-stack.jsonl \
  --calibration-log SIMULATIONS/october-open-bets.jsonl
```

For personal models, keep the original observer logs in
`PREDICTORS_MEMORY/<id>/observer_games.jsonl`. Never reconstruct them
from full server labels. Rebuild under a fresh ID, for example

```bash
.venv/bin/python -B -m leduc replay-range --source ALMM --predictor ALMM_rebuild_01 --foundation PREDICTORS_MEMORY/_foundations/october-rebuild-01
```

For an empty memory just use a new ID at GUI startup. Existing IDs
are bound to their foundation. Retain the old IDs until verification.

### Queen hand regression in v3 and remaining uncertainty

In game `8fc741bb-a9db-433f-8f41-3508d284f576` ALMM held Q♥. After
bet 2, raise to 4, raise to 10 the old model valued raise to 42 at
+14.046. It searched raise to 85 out of 90 and predicted 65.16% folds
on a J after bet 4, raise to 8, with just one chip left to call. The
old population had zero strong-hand examples in that low-price final
call bucket. The model also predicted the literal shove at only 0.036%.

In normal search, both players' representative targets at or above 90%
of the effective street total round to the effective all-in at every depth.
Respect the legal minimum. Merge opponent probability and joint rank/expert
mass before filtering. The 350% cap applies to ALMM only. Real observed
bets remain literal, including 85, and exact diagnostics retain all sizes.
A rounded branch probability includes multiple labels and is different
from the likelihood of an observed literal shove.

The v3 likelihood correction applies consistently to forecasts, replay
and search. For final calls use payable chips / contested final pot after
refunds. Below 20% equity required, reduce unsupported fold estimates,
using synthetic price bands below 5%, 5–10% and 10–20%. For a legal
minimum above half the actor's maximum, partially pool ordinary and
all-in probabilities within the same attainable size bucket. Both
corrections fade with local support using 8 / (8 + support) and both
factors enter the search cache key. These are modelling assumptions,
not guarantees of how a human will play.

Replaying the original decision prefix with the preceding ten observations
and the calibrated October model gives call +8.684 vs raise to 42 −8.380
with bound pruning disabled. Forcing the historical raise and shove gives
fold 0 vs call −1.600. Forcing the old 85 line yields 1.86% final folds.
Historical compressed trees remain unchanged. A new playthrough may
choose different moves earlier. With no additional personal training,
seed 73129 and 500 test hands per bot, mean net chips/hand changed from
−1.156 to +1.064 vs DominikOctober and +1.304 to +1.848 vs HeuristicBot.
The comparison includes code, training dates and calibration changes.
Training and evaluation use the same bot policies on separate deals.
It does not establish a general advantage against humans.

### V4 pot odds and the Q♠ on J♥ regression

Game `dbfbceda` exposed the gap between a final call and a cheap bet that
can be raised. On J♥ after betting 4 into 22, v3 estimated P(fold | K)
at 47.77%. The explorer's 52.55% was P(fold), and 77.3% was P(K | fold).
Always distinguish these quantities.

V4 computes payable / (pot − nominal call + 2 × payable) to exclude
refunds. Zero has its own category. Other bins have inclusive upper bounds
5%, 10%, …, 50%. The 13.33% case belongs to 15%, then 20% when pooled.
Postflop facing a wager, levels 0–5 retain board/rank and fine price,
6–7 pool by strength at the same price, 8–9 pool adjacent bands with
then without raising rights. Only 10–12 omit price. Preflop adds the
fine price to full-history and pooled rank contexts while retaining
the older broad history keys. Unopened contexts retain the old hierarchy.
V3 loaders use the old keys. Never reuse v3 SQLite cells as v4 cells.

With raising available, the population fallback estimates P(fold)
from the simulated street, rank or strength and 5-point price cell,
smoothed with 16 pseudo-observations. Other experts use no simulation
counts. For sparse postflop contexts the prior discounts folds below
one-third required equity in proportion to price. Local evidence reduces
the adjustment by 8 / (8 + support). Preserve the relative call/raise
split. These are statistical assumptions, not forced actions. The
search cache includes exact call price, both bands and shove factor.

On the same prefix with 11 observations, v4 estimates 17.9% folds with
K against 4. The open 10–15% strong-hand cell contains 43 simulated
folds out of 352. Hand `fc943586` still rates checking a pair highly,
although betting 12 narrowly wins the replay. No slow-play rule is encoded.

### V4 verification, December 26

Two passes over the same 44 historical decisions in 17 hands per version,
reversing version order in pass two. Each model saw only the preceding
observer records. Search-only mean times with trees were 248.28 ms (v3)
and 239.40 ms (v4). Without trees they were 226.74 and 238.58 ms.
The tree runs visited 102,480 and 98,011 descendants per pass.
In a fixed 1,409-descendant exact search with pruning off and stacks
9/9, 48 decisions per version averaged 101.84 vs 106.06 ms.
These local timings vary with system load and actual search paths.

Replaying post-October Dominik hands chronologically with separate
in-memory learning, fold Brier score over 166 decisions fell from
0.1339 to 0.1273 (lower is better). Postflop improved from 0.2231
to 0.2058, preflop slipped from 0.0735 to 0.0742. Population alone
worsened from 0.1786 to 0.1922 using the known target rank for diagnosis.
These historical checks include cases used in development.
Without personal memory, seed 73129, 250 spots per opponent in both
rotations, v3 → v4 net chips/hand were 1.064 → 0.494 vs DominikOctober
and 1.848 → 1.402 vs HeuristicBot. Paired 95% bootstrap intervals for
the changes both included zero. This does not demonstrate a win-rate gain.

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
the action. Bayesian v3 buckets start at 0, 20%, 40%, 70%, 110% and
200%. Both history and sizing labels distinguish very_big [110%, 200%)
and extreme [200%, infinity). Tree encoders retain their five labels. Calls remain calls even when all-in.

`range/foundation.py` trains immutable population, human Dominik and
heuristic count tables from server labels, excluding tree and ALMM targets.
`PREDICTORS_MEMORY/_foundations/<version>/` contains compressed counts,
diagnostics and provenance. Foundation diagnostics are in-sample.
New versions default to `foundation-v4-<12 hash characters>`. Use
`replay-range` with a fresh ID to rebuild personal counts for a new
foundation. Rebuild v2 instead of splitting pooled observations by guesswork.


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

For n approved hands, x = max(0, n − 15). Personal weight is x / (x + 45).
Archetype weight is (1 − personal) × n / (n + 10). Population gets the
remainder. Personal influence starts after 16 imports and reaches 50%
after 60. Raw hand count controls the mix. Changing parameters does not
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
