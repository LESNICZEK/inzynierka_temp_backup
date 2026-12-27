# Leduc research workflow tutorial

This tutorial starts with a fresh checkout and walks through playing, human-results
analysis, tree training, range-foundation training, and explicit predictor imports. Run
every command from the project root, `leduc2or3player/`.

## 1. Scope and terminology

The game engine, GUI, and simulations support two or three initial players. **Tree
imitation and range prediction are heads-up-only**: the source hand must have exactly
two initial participants. A three-player hand that becomes heads-up after a fold does
not qualify.

- **Tree player:** deterministic supervised imitation of a named human or heuristic
  bot. It is not GTO, range inference, or an action predictor.
- **Foundation:** immutable population, Dominik, and heuristic range experts trained
  from server-complete heads-up records.
- **Predictor:** a separate, explicitly populated observer-memory directory used for
  personal adaptation. It never receives an unrevealed opponent card.

## 2. Install and check the project

```bash
.venv/bin/python -m pip install -e '.[test]'
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q
```

The original root `games.jsonl` is the default human/server-history dataset. Training
reads it but does not rewrite it. Simulations write separate run directories rather
than appending their generated games to this dataset.

## 3. Record or inspect suitable training hands

A quick heads-up session against a heuristic opponent is:

```bash
.venv/bin/python -m leduc gui --players 2 --nickname Dominik \
  --bots heuristic --bot-names "Bot 2 (Heuristic)" --log games.jsonl
```

Completed hands are appended to `games.jsonl`. For Dominik tree training, records must
contain a participating human named `Dominik` (nickname matching ignores case and
surrounding whitespace). For the heuristic example below, the logged bot must be named exactly
`Bot 2 (Heuristic)`, which is also the most common heuristic name in the supplied
heads-up dataset. Use this collection command when that artifact is the goal:

```bash
.venv/bin/python -m leduc gui --players 2 --nickname Dominik \
  --bots heuristic --bot-names 'Bot 2 (Heuristic)' --log games.jsonl
```

The trainer reports excluded records and decisions. It needs enough eligible decisions
and at least two action classes; a nickname that does not match the logged participant
cannot be repaired by choosing a different output directory.

## 4. Train heads-up tree players

### 4.1 Dominik: quick search, then full search

Quick search is useful for checking the complete workflow:

```bash
.venv/bin/python -m leduc train-tree --name Dominik --log games.jsonl --quick
```

For the slower, full hyperparameter search, omit `--quick`. Date filters select a
snapshot: `--before 2026-11-01` excludes hands finished on or after that date, while
`--after` excludes earlier hands. For example, train pre-November Dominik artifacts in
a separate directory:

```bash
.venv/bin/python -m leduc train-tree --name Dominik --log games.jsonl \
  --before 2026-11-01 --output TREE_MODELS/DominikOctober/heads_up
```

Add `--after 2026-10-01` as well to exclude September and earlier hands. These are the
only two tree-search modes. Quick search tries fewer configurations and
uses reduced repetition; full search explores the declared search space more
thoroughly. Full search costs more time and does not guarantee better generalization.
Both modes use hand-grouped validation and write a fresh deployment model fitted on all
eligible decisions after evaluation. Full search uses five shuffled stratified
hand-grouped folds with four repeats when data supports them; quick mode uses one
three-fold pass. Leaf smoothing is selected from the declared grid inside validation.
Training prints the eligible dataset size, original/compact action and sizing search
phases, configuration progress, and deployment fitting so long searches are observable.

Both commands write:

```text
TREE_MODELS/Dominik/heads_up/
├── model.joblib
├── metrics.json
├── report.txt
├── provenance.json
├── action_tree.txt
├── sizing_tree.txt
├── action_feature_importance.csv
└── sizing_feature_importance.csv
```

`report.txt` is the short summary. `metrics.json` contains dataset exclusions, feature
selection, evaluation labels, and available action metrics. Action and conditional
sizing searches both use hand-grouped validation; sizing is trained only on actual
raises and has its own joint size/all-in metrics. The exported trees and importance
CSVs use readable encoded feature names. `provenance.json` records the source hash and
configuration. Load only trusted project-local joblib artifacts.

A trained tree directory is self-contained for GUI/simulation inference; the original
root `games.jsonl` is needed to retrain it, not to load and play it.

### 4.2 Heuristic bot tree

Train a full-search tree from eligible decisions made by `Bot 2 (Heuristic)`:

```bash
.venv/bin/python -m leduc train-tree --name 'Bot 2 (Heuristic)' --kind heuristic \
  --log games.jsonl --output TREE_MODELS/Heuristic/heads_up
```

The explicit output keeps the playable strategy ID short and avoids spaces in the
artifact directory. The output is exactly:

```text
TREE_MODELS/Heuristic/heads_up/
```

It contains the same artifact files as the Dominik directory. Add `--quick` for the
quick workflow check. `--kind heuristic` requires the matching participant to have
`bot_type == heuristic`; generated tree decisions are not accepted as heuristic ground
truth.

To choose a different destination explicitly, add for example
`--output TREE_MODELS/Heuristic/heads_up`. Normally the default is simpler.

### 4.3 Use a tree in the GUI

Use `tree:STRATEGY_NAME`; the strategy name selects the directory below `TREE_MODELS`:

```bash
.venv/bin/python -m leduc gui --players 2 --nickname Dominik \
  --bots tree:Dominik --bot-names TreeDominik --log games.jsonl
```

For the heuristic tree, use `--bots tree:Heuristic`. The tree always chooses its most
likely learned action and legal raise size. A missing/incompatible model or an attempt
to use it with `--players 3` is an error, not a silent fallback to heuristic play.

### 4.4 Compare policies in simulation

```bash
.venv/bin/python -m leduc simulate --spots 100 --players 2 \
  --bots heuristic,tree:Dominik --names Heuristic,TreeDominik \
  --threads 10 --seed 42
```

`--spots 100` means 100 fixed base spots and two rotations, hence 200 hands. The
command prints a path like:

```text
SIMULATIONS/<run_id>/
├── config.json
├── games.jsonl
├── results.json
└── summary.txt
```

The CLI reports simulation progress every 100 completed base spots and at the end.
Tree inference uses the fitted tree and encoder directly through the fast inference
path; this avoids rebuilding a pandas/scikit-learn prediction frame for every decision,
but is not a claim of a particular benchmark speedup.

`summary.txt` is the convenient result overview. Chips per hand and the paired,
base-spot-clustered confidence interval are more informative than raw win count. The
interval accounts for rotations sharing cards, stacks, and positions. A positive point
estimate does **not** establish a reliable edge while its 95% interval includes zero;
increase the number of base spots and inspect the paired interval. Tree policies remain
invalid in three-player simulations.

## 5. Train and locate a range foundation

Train all three immutable experts (`population`, `Dominik`, and `heuristic`) from valid
initially heads-up records:

```bash
.venv/bin/python -m leduc train-foundation --log games.jsonl
```

The command prints the actual generated destination. By default its version is
`foundation-v4-` plus the first 12 characters of the source log's SHA-256 hash:

```text
PREDICTORS_MEMORY/_foundations/foundation-v4-<source-hash-prefix>/
├── model.json.gz
├── metrics.json
└── provenance.json
```

Copy that printed path for later commands. To discover the newest generated version in
a shell and save it in a variable:

```bash
FOUNDATION="$(ls -dt PREDICTORS_MEMORY/_foundations/foundation-* | head -n 1)"
printf '%s\n' "$FOUNDATION"
```

Check that the printed directory is the intended run, especially when several versions
exist. The GUI and evaluator do not automatically choose the newest foundation. An
explicit stable version can instead be requested with `--version my-foundation-v1`, or
an explicit destination with `--output PATH`.

Foundations are immutable: writing another model over an existing version is rejected.
Changed source data produces a new hash-based version. Foundation metrics include
in-sample public-hand NLL diagnostics, useful for sanity checks but not proof of
held-out predictive quality. NLL (negative log likelihood) measures how unlikely the
observed public behavior is under a model: lower is better, but it is neither chip-win
rate nor hidden-card accuracy.

A saved foundation directory is self-contained for range inference; root `games.jsonl`
is required to train a new foundation, not to load this artifact.

## 6. Play with ranges and explicit predictor memory

Pass both the selected foundation directory and a predictor ID:

```bash
.venv/bin/python -m leduc gui --players 2 --nickname Dominik \
  --bots heuristic --bot-names "Bot 2 (Heuristic)" \
  --foundation "$FOUNDATION" --predictor predictor1 --log games.jsonl
```

A tree opponent can be used in the same workflow:

```bash
.venv/bin/python -m leduc gui --players 2 --nickname Dominik \
  --bots tree:DominikOctober --bot-names TreeDominikOctober \
  --foundation "$FOUNDATION" --predictor predictor1 --log games.jsonl
```

`--predictor` defaults to `predictor1`, but specifying it makes experiments clearer.
Without `--foundation`, play still works but the J/Q/K range bars are unavailable and
should be hidden rather than displaying invented defaults. With a foundation, the bars
are normalized J/Q/K probabilities and sum to 100% (apart from display rounding).
Range UI and personal imports remain heads-up-only. With approved target memory,
live prediction blends population, the selected archetype, and personal candidate
weights before normalization. A minimalist table above the final bars shows each
expert's mixture weight and J/Q/K percentages. Range statistics, support, expert NLL,
and uncertainty are available in **Predictor memory**; there is no live Concentration
display.

During live play only the human's card, public information, and genuine showdown cards
are visible. **No hand is imported automatically** at startup, at hand completion, or
when History is opened. To adapt a predictor:

1. Finish an eligible heads-up hand and click **Add to predictor** in the live window;
   or open **History**, select a completed heads-up record, and click **Add to current
   predictor**.
2. The import runs in the background and shows **Adding...**; New hand/Restart wait until
   it finishes. **Added** means the upgraded model will be used by the next hand. A repeated
   import reports **Already in predictor** and does not change hand counts or model weights.
3. Inspect **Predictor memory** to see the approved observer records and statistics.

The current live hand does not train the model that is predicting it. Failed imports
remain retryable. Three-handed and ambiguous-observer history records are not eligible
for automatic guessing.

### 6.1 Predictor files

For `--predictor predictor1`, memory is stored at:

```text
PREDICTORS_MEMORY/predictor1/
├── config.json
├── observer_games.jsonl
├── online.sqlite3
└── stats.json
```

`observer_games.jsonl` is the source of truth: it contains only explicitly approved
observer-view records. The other model/statistics files are derived caches. A folded or
uncontested target card stays unknown; a target card appears only after a genuine
showdown reveal. Different predictor IDs have separate memories, and changing the
foundation path creates a different experimental configuration rather than silently
relabeling old observations. Personal rebuilds and subsequent imports require this
observer log (plus the selected foundation and any new server hand being imported);
root `games.jsonl` is not a substitute for approved observer memory.

## 7. Analyze human results and inspect predictor learning

Measure Dominik's observed heads-up results against heuristic opponents with:

```bash
.venv/bin/python -m leduc analyze-human --name Dominik --log games.jsonl
```

Optional `--before` and `--after` ISO date filters have the same inclusive/exclusive
meaning as tree training. The JSON report summarizes hands, net chips, mean and median
net chips, and a bootstrap interval overall, by opponent, and by month. These observed
results are not proof of a reliable edge.

Range information is inspected in the GUI's **Predictor memory**, not by an evaluation
CLI. Every successful Add updates the affected player’s counts and statistics; no
evaluation or retraining command is needed after adding hands. `evaluate-predictor`
has been removed. `analyze-human` analyzes dataset chip results and does not fit or
evaluate a personal predictor.

In Predictor memory, raw approved-hand counts drive the population/archetype/personal
blend, while effective hands reflect recency weighting. Expert NLL is recency-weighted
public-hand negative log likelihood: lower means the expert assigned greater likelihood
to the observed action sequence. For example, an observed action with probability 0.8
has NLL `-ln(0.8) = 0.223`; probability 0.2 has NLL `1.609`. It is not a percentage or
accuracy score. It does not measure chips won or directly reveal
hidden-card accuracy. Lower entropy means less uncertainty. It does not prove a hidden card was inferred correctly. Any rank
accuracy, log loss, Brier score, or calibration metric applies only to genuine
showdowns using the pre-reveal range; never interpret it as accuracy on folded cards.
In-sample replay, sparse support/backoff, and behavioral drift still limit confidence.

## 8. Live table and full-history presentation

The UI presents a green visual table with the human at the bottom and
bots across the top. A readable live action feed states actions in chronological order
with street and amount context, supplementing the compact table and legal controls.

Range explanations are evidence traces, not generic player stereotypes. Up to three
highest-impact rows appear in a scrollable table with **Situation**, **Impact %**, and
**What Happened** columns. Situation identifies the target opponent's street, position,
board, prior line, and call or aggressive size/all-in details. What Happened always gives
exact before/after percentages for all of J, Q, and K, including small changes. **Range
impact** is `0.5 * sum(abs(after[rank] - before[rank]))` over J/Q/K: the probability mass
moved by the evidence, not an accuracy score.

**History** is the objective full-server replay. Filter by game ID/nickname or minimum
final pot, select a completed record, and use Previous/Next or Autoplay to reconstruct
it action by action. Unlike live play and
Predictor memory, this explicitly privileged browser shows **all dealt cards**,
including folded and uncontested cards. Replay still reconstructs the action timeline
from its event prefix; seeing server cards in this browser does not make them legal
inputs to live inference or personal training.

This distinction is intentional:

- live table: legitimate current information only;
- full server History: all cards and action-by-action replay;
- Predictor memory: only explicitly imported observer-legitimate information.

## 9. Train as a spectator

An audience observer has no private-card blocker. It sees public actions, the revealed board,
and genuine showdown cards only. Import 100 completed heads-up hands from a server log:

```bash
.venv/bin/python -m leduc observe-range --hands 100 \
  --log SIMULATIONS/run-99/games.jsonl --predictor audienceA \
  --foundation PREDICTORS_MEMORY/_foundations/foundation-v4-SOURCE_HASH
```

Every watched hand creates two target-specific records: one for each player. Thus 100 games
of X versus Y provide 100 examples for X and 100 for Y, stored as 200 target-hand records.
Repeated imports are idempotent per game and target. Folded cards remain null, observer cards
are null, and showdown reveals are the only target labels. Three-handed records are rejected.

To compare audience training with a fresh predictor, evaluate both on the same new seed.
Predictor A uses its persistent spectator memory:

```bash
.venv/bin/python -m leduc evaluate-range --hands 60 --seed 101 --log-every 10 \
  --target-bot heuristic --observer-bot tree:DominikOctober \
  --target-name Heuristic --observer-name TreeDominik \
  --foundation PREDICTORS_MEMORY/_foundations/foundation-v4-SOURCE_HASH \
  --predictor audienceA --output-dir SIMULATIONS/audienceA-eval-101
```

Predictor B omits `--predictor` and therefore starts fresh:

```bash
.venv/bin/python -m leduc evaluate-range --hands 60 --seed 101 --log-every 10 \
  --target-bot heuristic --observer-bot tree:DominikOctober \
  --target-name Heuristic --observer-name TreeDominik \
  --foundation PREDICTORS_MEMORY/_foundations/foundation-v4-SOURCE_HASH \
  --output-dir SIMULATIONS/freshB-eval-101
```

Compare `mean_error`, `baseline_mean_error`, and early/late mean gains in their summaries.
The same seed gives the same deals and policy randomization. Spectator training can select
different models and therefore does not promise improvement on every finite sample.

Add `--no-learn` to any evaluation for a paused, read-only model. It writes reports and audit
hands but never imports them, so archetype and mixture weights stay fixed. With a new
`--predictor populationB --no-learn`, the named predictor remains empty and population-only.
Evaluating two targets against both predictors requires four runs; at 200 hands each, that
is 800 scored hands in total.

## 10. Measure prediction error as memory grows

Run a fresh sequential experiment where TreeDominik observes 200 hands against Heuristic:

```bash
.venv/bin/python -m leduc evaluate-range --hands 200 --seed 42 --log-every 10 \
  --target-bot heuristic --observer-bot tree:DominikOctober \
  --target-name Heuristic --observer-name TreeDominik \
  --foundation PREDICTORS_MEMORY/_foundations/foundation-v4-SOURCE_HASH
```

All four target/observer strategy and nickname arguments are required. `--target-bot` and
`--observer-bot` accept `heuristic` or `tree:STRATEGY`. `--output-dir PATH` chooses an explicit
new destination. Otherwise the command creates `SIMULATIONS/range-eval-SEED` and refuses
to overwrite an existing run.

Every hand is predicted **before** that hand is imported. The model sees only the observer
card and public actions. After the final observed action, the server card scores the saved
range offline and the redacted hand is then added to fresh experiment memory. Folded cards
are scored only as an explicitly privileged simulation diagnostic; they are never inserted
into predictor memory. Both seat rotations are used, and recency follows experiment order.

The error is probability mass away from the actual rank:

```text
0.5 × (|ΔJ| + |ΔQ| + |ΔK|) between prediction and the actual one-hot rank
```

It ranges from 0 to 1. Exact prediction scores 0; assigning no probability to the actual
rank scores 1. For example, `J=50%, Q=25%, K=25%` with an actual J scores 0.5.

`prediction_error.svg` contains three lines:

- **Blue cumulative mean:** average error through each hand; downward is improvement.
- **Orange 20-hand rolling mean:** recent behavior; more responsive but noisier.
- **Gray no-learning baseline:** the same measurement using card availability without
  behavioral evidence. A lower blue/orange line than gray indicates learning is helping.

Compare error reduction against the gray baseline, not just early versus late blue values:
some groups of deals are intrinsically easier. `summary.json` includes first/last-20
baseline errors and mean gains to make this distinction explicit.

Console logs show the archetype and population/archetype/personal weights actually used
for that hand. Archetype selection can begin with the first imported hand; it does not wait
for five hands. At 20 approved hands the weights are 30% population, 60% archetype,
and 10% personal. The personal weight reaches 50% at 60 hands. Selection compares public-action NLL, not revealed-card accuracy.

The output also contains `predictions.csv`, `summary.json`, `config.json`, audit
`games.jsonl`, and isolated observer memory under `PREDICTORS_MEMORY/evaluation/`.

To build upon an existing on-disk predictor instead, provide its ID and a new seed/output:

```bash
.venv/bin/python -m leduc evaluate-range --hands 60 --seed 43 --log-every 10 \
  --target-bot heuristic --observer-bot tree:DominikOctober \
  --target-name 'Bot 2 (Heuristic)' --observer-name TreeDominik \
  --foundation PREDICTORS_MEMORY/_foundations/foundation-v4-SOURCE_HASH \
  --predictor predictor1 --output-dir SIMULATIONS/range-eval-predictor1-43
```

New hands are appended to that persistent predictor; report files still go to the new output
directory. Replaying game IDs already in
memory is rejected because they would contaminate prediction-before-learning evaluation.
`summary.json` reports the starting and final target-hand counts.

Progress messages use local `YYYY-MM-DD hh:mm:ss` timestamps. Evaluation lines distinguish
`selected=heuristic` from `archetype_weight=...`. Every import also logs its approved-hand
count and elapsed update time. An import updates only the new observations.
The personal model gives a revealed hand weight 1 and a hidden hand weight 0.4.
Both decay by half every 150 imports for that target. See `src/leduc/model_spec.py`.

To compare with an older run, create a fresh predictor using its exact approved
observations in log order. This preserves observer roles and skips server-only data.

```bash
.venv/bin/python -m leduc replay-range --source predictor1 \
  --predictor predictor1_online --foundation "$FOUNDATION"
```

The destination must be new. For a frozen comparison, rerun the previous
`evaluate-range` command with `--predictor predictor1_online --no-learn`,
the same seed, player names and bots, and a fresh output directory.

## 11. Predict the next action

During a heads-up game with a foundation, hover over a rank label or its bar
to assume the opponent holds that rank. Hover over **Full range** to average
over the current J/Q/K probabilities. The table appears only on your turn.

Each row shows one possible move by you. Read across for the opponent's
response probabilities. Green marks the most likely response. A dash means
the response is unavailable. Only columns with a legal response appear.
The size columns apply to bets after a check
and raises facing a wager. Sizes use the increase above the current bet divided by
the pot before that move. An all-in goes into its size column. A short call stays a call.

The rows run from the minimum legal raise to an increase of 2.5 pots,
capped by the stack. Presets cover 10%, 30%, 50%, 75%, 100%, 150%, 200%
and 250% of the pot, rounded to chips. Duplicate and illegal targets are
skipped. Change the spin box and hover again to include a custom in-range
amount. With 14 in the pot and a minimum bet of 4, the default bet rows
are 4, 7, 10, 14, 21, 28 and 35. A check that ends the round has no reply.
You can still use the all-in button with a deep stack.

The bots choose a pot fraction first. A preferred all-in has to fit that
bucket and the two-pot bot limit. Short stacks can still go all-in. A
heads-up all-in allows only fold and call. The actual all-in flag remains
in history and in the statistical model even when the GUI groups sizes.

### Play ALMM with separate v4 memories

Run from the project root. ALMM learns from completed hands. Dominik’s
memory only changes on explicit imports. Look under History for saved trees.
Search time in the feed, History and ALMM decisions measures one actual
search in seconds, excluding replay, GUI updates and disk writes. Older
hands without timing still open. Simulations also save each measurement
in the action event as search_ns and search_seconds.

```bash
F=PREDICTORS_MEMORY/_foundations/foundation-v4-october-calibrated
.venv/bin/python -B -m leduc gui --foundation "$F" --nickname Dominik --predictor Dominik --bots almm --bot-names ALMM --almm-predictor ALMM
```

### Rebuild the October population model

Keep the four simulation logs listed below and the original games.jsonl.
The October counts and synthetic calibration are stored separately.
Use a fresh version name each time. The complete procedure, data sources
and queen-hand regression are in [architecture.md](AGENTS/DOCUMENTATION/architecture.md#october-2026-foundation-and-reproducible-calibration).

```bash
.venv/bin/python -B -m leduc train-foundation --log games.jsonl --month 2026-10 --version october-rebuild-01 --calibration-log SIMULATIONS/october-cal-DominikOctober-91262/games.jsonl --calibration-log SIMULATIONS/october-cal-HeuristicBot-91262/games.jsonl --calibration-log SIMULATIONS/october-short-stack.jsonl --calibration-log SIMULATIONS/october-open-bets.jsonl
```

### Rebuild in fresh directories

The following example uses new names so it leaves the supplied artifacts
alone. Choose unused names for another run. Training the tree uses the same
pre-November hands as DominikOctober. Replay keeps only the observations
that the original predictor was entitled to see. The last command builds
fresh training memory for the new bot instead of reusing the old bot's hands.

```bash
F=PREDICTORS_MEMORY/_foundations/strength-rebuild
.venv/bin/python -B -m leduc train-foundation --log games.jsonl --output "$F"
.venv/bin/python -B -m leduc train-tree --name Dominik --log games.jsonl --before 2026-11-01 --output TREE_MODELS/DominikRebuild/heads_up
.venv/bin/python -B -m leduc replay-range --source dominik500 --predictor dominik500_rebuild --foundation "$F"
.venv/bin/python -B -m leduc replay-range --source predictor1_online --predictor online_rebuild --foundation "$F"
.venv/bin/python -B -m leduc evaluate-range --foundation "$F" --target-bot tree:DominikRebuild --target-name DominikTree --observer-bot heuristic --observer-name HeuristicBot --hands 500 --seed 43 --predictor rebuilt500 --output-dir SIMULATIONS/rebuilt500
```

### Run one frozen benchmark

Run each command separately from the project root. These examples use the
current foundation and `DominikOctober` tree. Use `--tree NAME`
for another heads-up tree. Each command starts with fresh in-memory statistics
and leaves saved predictors and game logs untouched.

**1. DominikTree, population only**

```bash
.venv/bin/python -B -m leduc evaluate-actions --tree DominikOctober --foundation PREDICTORS_MEMORY/_foundations/foundation-v4-october-calibrated --target DominikTree --train-hands 0 --hands 500 --seed 42
```

**2. HeuristicBot, population only**

```bash
.venv/bin/python -B -m leduc evaluate-actions --tree DominikOctober --foundation PREDICTORS_MEMORY/_foundations/foundation-v4-october-calibrated --target HeuristicBot --train-hands 0 --hands 500 --seed 42
```

**3. DominikTree, after 500 training hands**

```bash
.venv/bin/python -B -m leduc evaluate-actions --tree DominikOctober --foundation PREDICTORS_MEMORY/_foundations/foundation-v4-october-calibrated --target DominikTree --train-hands 500 --hands 500 --seed 42
```

**4. HeuristicBot, after 500 training hands**

```bash
.venv/bin/python -B -m leduc evaluate-actions --tree DominikOctober --foundation PREDICTORS_MEMORY/_foundations/foundation-v4-october-calibrated --target HeuristicBot --train-hands 500 --hands 500 --seed 42
```

Keep the seed fixed to compare identical test hands. Training uses seed + 1.
The tree and heuristic play each other with seat rotations. Training sees the
other player's observer view of the target. During testing only the current
hand's range updates. Each target decision counts once, including opening moves.

- **Actual rank (offline)** scores the forecast for the actual J, Q or K.
- **Estimated range** scores the forecast available in play before that action.
- **Accuracy** measures how often the top choice matches the action and size bucket.
- **Log loss** averages the negative natural log of the probability of the observed
  outcome. Smaller values indicate fewer costly prediction errors.
- **Mean true probability** averages the probability assigned to the observed outcome.
- **Uniform legal guess** is the expected score if you draw uniformly from
  legal outcomes, counting each attainable size bucket once. With four
  choices the expected accuracy is 25%. The report averages across decisions.
- **Always check/call** reports accuracy for checking whenever possible and
  calling otherwise. This helps judge a model when passive moves are common.

The final range line scores the last prediction before a showdown reveal.
The breakdown uses the true rank for offline scoring. Nuts means a pair.
Strong and weak are the higher and lower unpaired ranks on that board.
Facing all-in overlaps these groups. The fold denominator includes only
decisions with a legal fold. No facing sample means no fold estimate.

### Compare ALMM versions on identical deals

See the two ALMM commands in `cheatsheet.txt`. Existing runs in
`SIMULATIONS/almm-<name>-73129` and `SIMULATIONS/almm-v3-<name>-73129`
use 6,000 calibration hands per opponent and 1,000 paired test spots.
Compare `policies.ALMM.mean_net_chips` in results.json. Old v2 counts
cannot resolve the 200% split. Use a new v4 foundation and replay approved
observations under a fresh predictor ID when migrating.

## 12. Practical checklist

1. Collect valid heads-up records with the exact target nickname.
2. Train Dominik and/or Heuristic trees; use `--quick` only for the shorter search.
3. Check `TREE_MODELS/<strategy>/heads_up/report.txt` and `metrics.json`.
4. Train a foundation and preserve the actual printed version path.
5. Start the GUI with explicit `--foundation` and `--predictor` values.
6. Add completed hands only through the explicit Add buttons; each Add retrains
   personal models automatically.
7. Inspect range information in Predictor memory and interpret NLL, uncertainty,
   showdown-only metrics, and in-sample limitations together.
8. Use `analyze-human` for observed chip baselines and fair-rotation simulations for
   policy performance; tree imitation accuracy and range NLL do not measure chips won.
