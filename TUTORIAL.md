# Leduc research workflow tutorial

This tutorial starts with a fresh checkout and walks through playing, tree training,
range-foundation training, explicit predictor imports, and CLI evaluation. Run every
command from the project root, `leduc2or3player/`.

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

For the slower, full hyperparameter search, omit `--quick`:

```bash
.venv/bin/python -m leduc train-tree --name Dominik --log games.jsonl
```

These are the only two tree-search modes. Quick search tries fewer configurations and
uses reduced repetition; full search explores the declared search space more
thoroughly. Full search costs more time and does not guarantee better generalization.
Both modes use hand-grouped validation and write a fresh deployment model fitted on all
eligible decisions after evaluation.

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
selection, evaluation labels, and available action metrics. `provenance.json` records
the source hash and configuration. Load only trusted project-local joblib artifacts.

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

`summary.txt` is the convenient result overview. Chips per hand and the paired,
base-spot-clustered confidence interval are more informative than raw win count. The
interval accounts for rotations sharing cards, stacks, and positions. Tree policies
remain invalid in three-player simulations.

## 5. Train and locate a range foundation

Train all three immutable experts (`population`, `Dominik`, and `heuristic`) from valid
initially heads-up records:

```bash
.venv/bin/python -m leduc train-foundation --log games.jsonl
```

The command prints the actual generated destination. By default its version is
`foundation-` plus the first 12 characters of the source log's SHA-256 hash:

```text
PREDICTORS_MEMORY/_foundations/foundation-<source-hash-prefix>/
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
held-out predictive quality.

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
  --bots tree:Dominik --bot-names TreeDominik \
  --foundation "$FOUNDATION" --predictor predictor1 --log games.jsonl
```

`--predictor` defaults to `predictor1`, but specifying it makes experiments clearer.
Without `--foundation`, play still works but the J/Q/K range bars are unavailable and
should be hidden rather than displaying invented defaults. With a foundation, the bars
are normalized J/Q/K probabilities and sum to 100% (apart from display rounding).
Range UI and personal imports remain heads-up-only.

During live play only the human's card, public information, and genuine showdown cards
are visible. **No hand is imported automatically** at startup, at hand completion, or
when History is opened. To adapt a predictor:

1. Finish an eligible heads-up hand and click **Add to predictor** in the live window;
   or open **History**, select a completed heads-up record, and click **Add to current
   predictor**.
2. Wait for **Added**. A repeated import reports **Already in predictor** and does not
   change hand counts or model weights.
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
├── personal_models.json.gz
└── stats.json
```

`observer_games.jsonl` is the source of truth: it contains only explicitly approved
observer-view records. The other model/statistics files are derived caches. A folded or
uncontested target card stays unknown; a target card appears only after a genuine
showdown reveal. Different predictor IDs have separate memories, and changing the
foundation path creates a different experimental configuration rather than silently
relabeling old observations.

## 7. Evaluate a predictor from the CLI

Predictor evaluation is deliberately a **CLI workflow**, not a GUI training action:

```bash
.venv/bin/python -m leduc evaluate-predictor --predictor predictor1 \
  --foundation "$FOUNDATION"
```

Both options are required. Use the same foundation directory recorded for the
predictor. The command prints the predictor's `stats.json`; no games are imported and
no foundation is retrained by this command.

Interpret the report as follows:

- `approved_hands` and `unique_game_ids`: explicit memory size and duplicate check.
- Per-target `hand_count`: raw approved hands, which drive the population/archetype/
  personal blend. `effective_hands`: recency-weighted sample size; it is not the raw
  count and does not drive the blend thresholds.
- `weights`: the current population, archetype, and personal mixture weights. Personal
  weight starts only after the first 10 approved hands.
- `expert_nll`: recency-weighted mean public-hand negative log likelihood for each
  foundation expert. **Lower is better** for explaining observed public actions; it is
  not a chip-win rate or direct hidden-card accuracy score.
- `archetype`: the lower-NLL choice between Dominik and heuristic. Population remains
  a separate blend component.
- `em.iterations`, `improvement`, `tolerance`, and `weighted_log_likelihood`: fitting
  diagnostics. Convergence means the optimizer stopped according to its criterion, not
  that the inferred hidden cards are certainly correct.
- `mean_unrevealed_entropy`: uncertainty over latent J/Q/K responsibilities. Lower
  means more concentrated estimates, not necessarily more accurate estimates.

Public-behavior NLL can be computed without knowing hidden cards. Rank log loss, Brier
score, top-rank accuracy, and calibration are meaningful only for genuine showdowns
using the pre-reveal range; showdown samples are selected and must not be presented as
performance on every hand. Never assign rank accuracy to folded or otherwise hidden
cards. In-sample replay, EM confidence, and a high bar percentage are not independent
held-out evidence. Small memories, sparse contexts, backoff, and behavioral drift can
all leave substantial uncertainty.

## 8. Live table and full-history presentation

The UI presents a green visual table with the human at the bottom and
bots across the top. A readable live action feed states actions in chronological order
with street and amount context, supplementing the compact table and legal controls.

**History** is the objective full-server replay. Select a completed record and use
Previous/Next or Autoplay to reconstruct it action by action. Unlike live play and
Predictor memory, this explicitly privileged browser shows **all dealt cards**,
including folded and uncontested cards. Replay still reconstructs the action timeline
from its event prefix; seeing server cards in this browser does not make them legal
inputs to live inference or personal training.

This distinction is intentional:

- live table: legitimate current information only;
- full server History: all cards and action-by-action replay;
- Predictor memory: only explicitly imported observer-legitimate information.

## 9. Practical checklist

1. Collect valid heads-up records with the exact target nickname.
2. Train Dominik and/or Heuristic trees; use `--quick` only for the shorter search.
3. Check `TREE_MODELS/<strategy>/heads_up/report.txt` and `metrics.json`.
4. Train a foundation and preserve the actual printed version path.
5. Start the GUI with explicit `--foundation` and `--predictor` values.
6. Add completed hands only through the explicit Add buttons.
7. Evaluate with `evaluate-predictor` and interpret NLL, uncertainty, sample selection,
   and in-sample limitations together.
8. Use fair-rotation simulations for policy performance; tree imitation accuracy and
   range NLL do not measure chips won.
