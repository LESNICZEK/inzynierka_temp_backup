# Fresh Implementation Instructions

This is an ordered implementation specification for a coding agent. Follow it literally. Do not substitute the old prototype's architecture or simplify away the statistical information boundaries.

**Canonical architecture:** `AGENTS/DOCUMENTATION/architecture.md`  
**Project rules:** `AGENTS/rules.txt`  
**Project root:** `/home/lesnik/coding/URZ/inzynierka_research/leduc2or3player`

Read all three files before writing code. The architecture explains the formulas and reasons; this file defines execution order and acceptance gates.

---

## 1. Absolute instructions

1. Build a fresh implementation. Do not import old prototype modules or load old model artifacts.
2. Preserve root `games.jsonl` byte-for-byte throughout development and testing.
3. Never edit `AGENTS/rules.txt` or `AGENTS/prompt.txt`.
4. Use simple, untyped Python. No `typing`, annotations, annotated dataclasses, generics, or elaborate abstractions.
5. Keep code short enough for a first-year computer-science student to understand.
6. Use one engine, one session loop, one feature specification, and one shared training/inference implementation per model.
7. Do not silently catch errors and continue with plausible-looking fallback predictions.
8. Do not allow hidden-card leakage into personal predictor memory.
9. Do not put simulation records into root `games.jsonl`.
10. Maintain every test you add. Never delete or weaken a test merely to make the suite pass.
11. After **every phase**, run the complete suite:

    ```bash
    QT_QPA_PLATFORM=offscreen python -m pytest -q
    ```

12. Do not hand over a phase with failing tests, zero collected tests, unexpected skips, or unrun GUI tests.
13. Maintain root `cheatsheet.txt`: 5–10 commands, maximum 20 lines.
14. Do not perform git mutations unless the user separately requests them.

Initial root dataset verification:

```text
SHA-256: 69f7ff080bc33416f1ab1c039eb8244ab00ed6353585e552a08ad23d0e033de3
759 physical lines
757 valid JSON records
Malformed physical lines 100 and 512
```

Do not “fix” the malformed lines. New readers must report and skip them.

---

## 2. Old-prototype findings that must not be reproduced

The audit found these concrete problems:

- GUI, engine, bots, training, persistence, and simulation are coupled in one large module.
- Batch processes append concurrently and the source dataset already contains interleaved malformed lines.
- Batch seeds do not control decks, and worker count changes the experimental design.
- There are no fair policy rotations or random distinct stacks.
- Uncalled refunds can make a losing player appear in `winner_seats`.
- The nominal tree 2p model contains initially three-handed decisions after folds.
- Tree CV is reused for selection and reported as though it were final performance.
- Range training reads every hidden card from the server log.
- Personal memory is implicitly the entire root log, not explicit approved hands.
- Range scores are not normalized posteriors and do not carry sequential Bayesian updates.
- Empty range support can produce probability 1 for every action.
- Personalization is a hard switch rather than gradual population/archetype/personal blending.
- Non-showdown learning and public marginal evaluation are not implemented soundly.
- GUI range explanations confuse raw action frequency with evidence for a rank.

Use old code only to understand rules and broad heuristic behavior. Do not port these defects.

---

## 3. Implementation sequence

Complete phases in order:

| Phase | Deliverable |
|---|---|
| 0 | Fresh package, dependencies, paths, test harness |
| 1 | Exact engine, observations, compatible records |
| 2 | Player abstraction and one session loop |
| 3 | Fair deterministic multithreaded simulations |
| 4 | Canonical model specification and heads-up tree pipeline |
| 5 | Range foundations and sequential range inference |
| 6 | Explicit predictor memory, EM, recency, personalization |
| 7 | Minimal GUI, history, predictor browser, explanations |
| 8 | Full validation, prototype deletion, final documentation |

Do not start GUI work before the underlying services can be tested without Qt. Do not start personal adaptation before foundation likelihoods and normalized sequential updates are tested.

---

## Phase 0 — Fresh package and test harness

### Files

Create:

```text
pyproject.toml
src/leduc/__init__.py
src/leduc/__main__.py
src/leduc/paths.py
tests/test_smoke.py
```

Create empty artifact roots only when needed:

```text
TREE_MODELS/
PREDICTORS_MEMORY/
SIMULATIONS/
```

### Implementation

- Use a `src`-layout package named `leduc`.
- Declare PyQt6, numpy, pandas, scikit-learn, joblib, and threadpoolctl dependencies as actually needed.
- Declare pytest and pytest-qt in the development/test dependency group.
- Make `python -m leduc --help` enter one CLI dispatcher with eventual subcommands `gui`, `simulate`, `train-tree`, `train-foundation`, and `evaluate-predictor`.
- `paths.py` derives project root from `__file__`, not current working directory.
- Provide functions for root log, tree models, predictor memory, foundations, and simulation runs.
- Validate safe artifact IDs so nicknames/predictor IDs cannot escape their directories.

### Tests

- Package imports without PyQt display initialization.
- Project paths resolve correctly after changing current working directory.
- Unsafe IDs such as `../other` are rejected.
- CLI help exits successfully and lists the planned commands.
- pytest collects tests with Qt offscreen.

### Gate

Run the full suite. Verify root dataset hash is unchanged.

---

## Phase 1 — Engine, views, and compatible records

### Files

```text
src/leduc/game.py
src/leduc/observations.py
src/leduc/records.py
tests/test_game.py
tests/test_records.py
```

### Engine implementation

Implement the exact rules in architecture chapter 3:

- six unique cards;
- ante 1;
- dealer-last action order on both streets;
- opening minimum 2/4;
- no-limit raises;
- previous-full-increment minimum raise;
- short all-in exception without reopening;
- early showdown when betting is meaningless;
- pair/rank showdown;
- main/side pots, ties, odd chips;
- explicit refunds.

Keep engine state independent of players and Qt. It exposes current actor, legal actions, legal bounds, acting-player observations, action application, completion, and server record generation.

Use small dictionaries or plain classes. Do not create a general poker-rules framework.

Allow construction from a fixed deal specification for simulation/tests. Normal construction shuffles from an injected local RNG. The fixed specification includes initial stacks, dealer, private cards, and future board.

### Observation implementation

An acting-player view includes own card and public state only. Deep-copy event dictionaries/arrays or return read-only equivalents. Do not expose the deck or opponent cards.

An observer-redaction function accepts only completed server records and produces the heads-up observer schema described in architecture chapter 5. Genuine showdown reveals are explicit; all other target cards are absent/`None`, not merely labelled “hidden” while retaining the value elsewhere.

### Record implementation

- Preserve every established `leduc-gui/2` field.
- Add `result.settlements` with pot/refund details.
- `winner_seats` excludes refund-only recipients.
- Serialize only completed hands.
- Implement safe compact JSONL append with Linux file locking and one-writer coordination.
- Reader reports malformed line numbers and exclusion reasons without modifying source.
- Validate enough record semantics to reject incomplete or wrong-rule training inputs.

### Required tests

Cover every engine/record test listed in architecture section 14.2, especially:

- cumulative short all-ins;
- uncalled refund not counted as a win;
- main/side/odd pots;
- chip conservation across many seeded random games;
- no opponent card in acting observations;
- no folded target card anywhere in redacted observer JSON;
- valid old records still load;
- original malformed source remains untouched.

### Gate

Run all tests. Run additional seeded chip-conservation smoke checks during development, then keep representative cases as permanent tests.

---

## Phase 2 — Players and one session loop

### Files

```text
src/leduc/players.py
src/leduc/session.py
src/leduc/tree_player.py          # loader shell; functional after Phase 4
tests/test_players.py
```

### Player base

Implement exactly the simple lifecycle from architecture chapter 6:

```text
nickname
start_hand(view)
choose_action(view)
end_hand(view)
```

Accepted action dictionaries are only fold, check/call, and raise-to. Do not expose engine objects to players.

### HumanPlayer

Use a thread-safe queue and hand-generation token:

- GUI submits legal button actions;
- stale submissions cannot enter a new hand;
- duplicate submissions cannot apply twice;
- close/cancel wakes blocked calls;
- no Qt object is required by the class itself.

### HeuristicPlayer

Preserve broad old behavior with injected RNG:

- per-hand hidden calliness/aggression from four quadrants;
- strong pair strategy;
- preflop K never folds;
- J/Q pot-price thresholds and controlled bluffs;
- legal variable raise sizes.

Reset style in `start_hand`. Do not use global `random`.

### Session

Implement the only production hand loop. It handles engine/player lifecycle, current observations, actions, public update callbacks, player completion callbacks, and a complete server record result.

Errors are loud. Do not silently turn player exceptions into checks or discard unfinished hands.

A scripted test player must be able to run a whole hand without Qt, proving the abstraction is interface-independent.

### Tests

- Same scripted sequence works through direct session and queue-driven human.
- Heuristic is deterministic under fixed injected seed and legal across many hands.
- Observation mutation cannot affect engine records.
- Player exception becomes a failed session, not a missing log line.
- Queue close wakes the worker.
- Tree three-player selection fails clearly even before its loader is complete.

### Gate

Run the complete suite.

---

## Phase 3 — Fair simulations

### Files

```text
src/leduc/simulation.py
tests/test_simulation.py
```

### Spot generation

For each global spot index:

1. Derive deck/position randomness solely from run seed and spot index.
2. Sample `N` distinct stacks from 20–100 without replacement.
3. Sample dealer.
4. Fix all private cards and future board.
5. Save this immutable spot specification.

For rotation `r = 0 ... N-1`, assign policy `i` to base seat `(i+r) % N`. Keep cards/stacks attached to base seats; move names/policies only.

Use independent per-hand policy RNG derived from run/spot/rotation/policy stable keys. Python's process-global random state and thread scheduling must not affect outcomes.

### Execution

- Use a thread pool, default 10 workers.
- Do not share mutable players between hands.
- Load tree artifacts once per worker or use read-only shared artifacts without repeatedly reading disk per hand.
- Return records/results to the coordinator.
- Coordinator sorts by `(spot_index, rotation)` and performs the only JSONL write.
- Never write root `games.jsonl` by default.
- Create `SIMULATIONS/<run_id>/config.json`, `games.jsonl`, `results.json`, and `summary.txt`.

### Results

Implement the metrics in architecture section 8.4. Base-spot-clustered confidence intervals must resample whole spots. Refund-only outcomes are not wins. Failed hands make the run failed and visible.

### Tests

Use tiny deterministic scripted/heuristic runs:

- 2 spots × 2 players = 4 hands; 2 spots × 3 players = 6.
- Every policy sees every exact base-seat card/stack/position once per spot.
- Distinct stacks are within 20–100.
- Results and ordered logs are identical at 1, 2, and 10 workers for the same seed.
- Different seeds change generated spots.
- Human and unsupported three-player tree configurations are rejected.
- Root dataset hash remains unchanged.
- Failures cannot produce a falsely successful partial run.

### Gate

Run all tests and one temporary-directory CLI smoke simulation at both table sizes.

---

## Phase 4 — Model specification and tree player

### Files

```text
src/leduc/model_spec.py
src/leduc/tree/features.py
src/leduc/tree/train.py
src/leduc/tree/artifacts.py
src/leduc/tree_player.py
tests/test_tree_features.py
tests/test_tree_training.py
TREE_MODELS/                       # generated artifacts, not handwritten models
```

### Canonical specification first

Before model code, declare in `model_spec.py`:

- original 30 categorical + 28 numeric features;
- compact-history removals/additions;
- every formula and old bucket boundary;
- history token grammar;
- five new aggressive ratio buckets and separate all-in flag;
- tree targets, seeds, search defaults, smoothing grid;
- all metric/report names.

Do not bury alternative constants in trainer or GUI files.

### Feature extractor

Build one pre-action extractor used by training and runtime:

- process events chronologically;
- create target row before updating aggression/history/raise rights;
- suppress future board preflop;
- select only initial heads-up records;
- use actual target own card but no opponent hole cards;
- construct original and compact feature sets from the same base state;
- normalize categorical values to strings and numeric values to finite floats;
- implement the exact declared heuristic equity enumeration.

Add full/preflop/current-street/last-two histories using relative actor, action, street, all-in flag, and ratio bucket.

### Training

Implement fresh action and conditional sizing pipelines as specified in architecture chapter 10:

- nickname/kind/provenance filtering;
- hand-disjoint 80/20 holdout when valid;
- repeated grouped CV on training hands;
- original versus compact comparison;
- randomized tree search and leaf smoothing;
- fold-local preprocessing, rare-size merging, and representatives;
- one-standard-error simplicity rule;
- untouched-test evaluation;
- final all-data deployment fit;
- complete metrics, readable rules, feature importance, and provenance.

Do not load or convert old joblib files. Do not call CV selection metrics “test accuracy.”

Sizing uses five buckets plus a separate all-in Boolean. All-in for 20% and 120% are different joint classes. Merging never crosses all-in state.

### Runtime and artifacts

Write the fresh `TREE_MODELS/<strategy_key>/heads_up/` layout. Record package versions, source hash, feature version, configuration, game manifest/hash, and model hash.

`TreePlayer` loads a compatible artifact once, builds a one-row frame with the same extractor, chooses highest-probability action/size, and returns a legal action. No sampling and no cross-table fallback.

### Tests

Cover architecture section 14.4 plus these concrete cases:

- same logged state produces equal training and runtime feature dictionaries;
- a three-handed hand that folds to two players is still excluded;
- current target action does not appear in its own history/features;
- future public card is absent preflop;
- `.2`, `.4`, `.7`, and `1.1` bucket boundaries are exact;
- all-in Boolean is independent of bucket at every boundary;
- fold-local game IDs never overlap;
- deployment mode is deterministic across repeated calls;
- all required metric/provenance keys exist;
- model artifacts load only from trusted validated paths.

Run a small fast training fixture in tests; do not run 160-configuration searches in routine unit tests. Test the search helpers separately and reserve full training for a CLI smoke run.

### Gate

Run all tests. Then train Dominik from a **temporary copy** of root `games.jsonl`, inspect `report.txt` and `metrics.json`, and verify that a temporary tree player can complete legal heads-up sessions. Do not overwrite the source log or import generated games back into human training.

---

## Phase 5 — Range foundations and sequential inference

### Files

```text
src/leduc/range/contexts.py
src/leduc/range/model.py
src/leduc/range/foundation.py
tests/test_range_model.py
PREDICTORS_MEMORY/_foundations/    # generated artifacts
```

This phase uses foundation server labels only. Do not implement personal memory yet.

### Shared context builder

Implement the exact fields and 11 backoff levels in architecture section 11.2–11.4.

Use the same builder for:

- foundation extraction;
- live prefix inference;
- historical prefix inference;
- later personal EM.

For every target action, construct context before applying that action. Preserve exact amounts in observer/training records but use declared buckets in model keys.

Correct heads-up position comes from the actual engine order: non-button first and dealer last on both streets. Do not copy the old range predictor's inconsistent preflop position helper.

### Count model

Store sufficient counts keyed by rank, backoff level, context key, and outcome. Implement:

- normalized action distribution over fold/check/call/bet/raise;
- normalized joint all-in/ratio-bucket distribution conditional on aggression;
- legal-action masking and renormalization;
- alpha=4 coarse-to-fine Dirichlet backoff;
- explicit broad prior for empty support;
- effective support and matched-level trace for explanations.

Do not implement one action probability at a time with unrelated smoothing. Obtain the whole distribution and normalize it.

### Foundation training

Read valid initially heads-up server records from root `games.jsonl`:

- population: all participants;
- Dominik: human nickname Dominik only;
- heuristic: every `bot_type == heuristic` participant.

Use the actual actor rank as a hard label, including folded hands. This is permitted only here. Do not include simulation files, generated tree policies, or three-handed records.

Write an immutable versioned foundation with `model.json.gz`, `metrics.json`, and `provenance.json`. Include source hash, eligible game manifest/hash, schema version, counts, and evaluation configuration.

### Sequential physical-card inference

Implement exact suit-level candidate weights:

1. Initialize from legal cards after observer/current-board blockers.
2. For each target action, multiply by rank-conditional action and joint-size likelihood.
3. Apply board/showdown card constraints when actually revealed.
4. Normalize after every update.
5. Aggregate suit weights to J/Q/K for output.

Observer actions affect later context only. Do not reset to blockers after each action. Freeze range at fold and collapse on genuine showdown reveal.

Implement full public-hand marginal likelihood exactly as architecture section 11.7 specifies: sum over ranks after multiplying the whole target sequence.

### Foundation evaluation

Implement:

- public next-action log loss on all hands;
- public joint-size log loss;
- full-hand NLL per hand/decision;
- pre-reveal showdown rank log loss, Brier, top-rank accuracy, availability baseline, and calibration table;
- hand-disjoint/chronological evaluation without target-hand self-training.

Never use hidden target rank for public-action evaluation. Never report rank accuracy on non-showdowns.

### Tests

Use tiny manually calculated examples:

- distributions sum to 1 and impossible actions are masked;
- empty support produces a symmetric legal prior, not 1 for every action;
- sparse contexts shrink toward broader contexts;
- a target open then 3-bet changes later range and remains influential postflop;
- an observer action changes context but does not independently multiply target-rank likelihood;
- board blockers remove exact suits without resetting earlier behavioral evidence;
- showdown collapses to shown rank;
- future board cannot affect preflop output;
- full-hand likelihood preserves one shared rank across all target actions;
- all-in 20% and all-in 120% produce different sizing outcomes;
- every displayed range sums to 1.

### Gate

Run the full suite. Train a temporary foundation from a temporary copy of `games.jsonl`; inspect all three experts, source counts, normalization checks, and report files.

---

## Phase 6 — Personal predictor memory and adaptation

### Files

```text
src/leduc/range/memory.py
src/leduc/range/adapt.py
src/leduc/range/explain.py
tests/test_range_memory.py
tests/test_range_adaptation.py
tests/test_range_explanations.py
```

### Explicit memory service

Implement the `PREDICTORS_MEMORY/<predictor_id>/` layout exactly.

`import_hand` must:

1. Require a completed valid server record.
2. Require exactly two initial participants.
3. Determine/validate observer and target.
4. Redact before passing data to any predictor model.
5. Reject duplicate `game_id` without changing files.
6. Append observer record safely.
7. Rebuild/update personal caches from observer memory plus selected immutable foundation.
8. Atomically replace model/stats files only after success.

No other application path may call personal learning automatically.

The observer record stores observer's own card and genuine public reveals only. Tests should recursively inspect serialized JSON for hidden server card values, not merely check that a top-level field was renamed.

### Recency-weighted personal EM

Order each target's hands by `finished_at`, then `game_id`. Apply:

```text
recency_weight = 0.5 ** (age_in_target_hands / 30)
```

Implement EM using full public-hand likelihood:

- E-step computes rank responsibilities per hand;
- shown ranks are hard 0/1;
- non-showdown ranks remain soft;
- M-step adds recency-weighted fractional action/size counts at all backoff levels;
- weighted likelihood is tracked until tolerance/iteration cap;
- nonzero smoothing prevents premature certainty.

Personal model construction must be deterministic and independent of import order.

### Expert selection and blending

Compute recency-weighted public marginal NLL for population, Dominik, and heuristic. Select the lower-NLL archetype between Dominik and heuristic; retain population NLL for reporting.

Implement exactly:

```text
w_own = max(0,H-10) / (max(0,H-10)+25)
w_archetype = (1-w_own) * H/(H+5)
w_population = 1-w_own-w_archetype
```

`H` is raw unique approved target hands. Recency changes model contents/expert choice, not these stage weights.

Combine population/archetype/personal candidate hand weights before normalizing rank. Current unapproved hands never affect weights or counts.

### Explanation service

Store an evidence trace during sequential updates:

- before/after candidate ranges;
- action, all-in, and ratio-size contributions;
- blockers;
- matched backoff/support;
- expert weights.

Rank items by total absolute percentage-point movement. Generate 2–3 short visible reasons and 4–5 collapsed minor/technical items. Visible sentences use ordinary poker language and no statistical jargon.

All-in wording includes both all-in and pot ratio. Never make certainty claims unsupported by zero card mass.

### Personal evaluation and stats

Implement architecture section 11.15, including:

- raw/effective hands;
- expert NLL and weights;
- EM convergence and entropy;
- public all-hand metrics;
- showdown-only pre-reveal rank metrics;
- prequential prediction-before-learning where feasible;
- dataset/action/showdown/duplicate/foundation statistics.

### Required synthetic bias tests

Create a fixture where:

- many hidden Jacks fold;
- only a few failed Jack bluffs reach showdown;
- genuine shown examples anchor all ranks.

Assert hidden folds contribute soft evidence and the model does not learn that J only bluffs at showdown. Do not assert arbitrary exact EM probabilities; assert the information and directional/statistical invariants.

Add tests for:

- soft responsibilities sum to 1 per hand;
- soft counts per action sum to 1 before recency;
- hard shown count is exactly 1;
- EM likelihood does not decrease;
- low-identifiability cases retain uncertainty;
- 10/5/25 weights match the architecture table;
- personal starts on hand 11;
- 30-hand recency exact values;
- recent contradictory behavior outweighs old behavior;
- import order yields identical artifacts/predictions;
- duplicate imports and separate predictor directories cannot contaminate each other.

### Gate

Run the complete suite. Build two temporary predictor directories, import different explicit hands, and prove their personal models and stats remain isolated. Inspect one observer JSON file manually before proceeding.

---

## Phase 7 — Minimal GUI and browsers

### Files

```text
src/leduc/gui/app.py
src/leduc/gui/controller.py
src/leduc/gui/main_window.py
src/leduc/gui/history.py
src/leduc/gui/predictor.py
tests/gui/
```

### Implement

- Compact table at 35–40% width; useful right panel at 60–65%.
- Two/three-player human-versus-heuristic play; heads-up tree support.
- Range bars, final percentages, 2–3 short reasons, collapsed technical evidence.
- Fold, actual payable Call/Check, Raise-to, Min/Pot/All-in controls.
- Carried stacks, dealer rotation, restart, optional CLI seed; no board setup.
- Background session work and clean queue cancellation on close.
- Full server-history replay with explicit Add-to-predictor.
- Separate observer-only predictor dataset/stats browser.
- No automatic learning or hidden live reveal after folds.

Three-player range UI stays disabled/headsup-only. Three-player tree selection errors clearly.

### GUI tests

Run all architecture section 14.7 tests through pytest-qt/offscreen. Verify button legality, duplicate-click protection, short-call text, stack carry/reset, explicit/idempotent imports, information separation, range explanation updates, and clean shutdown.

### Gate

Run the complete suite and manually smoke both GUI variants using temporary logs/predictors.

---

## Phase 8 — Cleanup and release

1. Update root `cheatsheet.txt` with 5–10 real commands, maximum 20 lines.
2. Confirm this architecture and `model_spec.py` agree on every feature, bucket, metric, and path.
3. Run complete tree/foundation training and simulation smoke commands against temporary data.
4. Run all tests offscreen and inspect for unexpected skips/zero collection.
5. Verify root `games.jsonl` still has the original SHA-256.
6. Only after everything passes, delete `old_slop_project/` and any unused fresh scratch files.
7. Run the complete suite again after deletion to prove there is no old-code dependency.
8. Report tests, generated artifacts, commands, and any explicit data limitations.

Do not claim that range accuracy on hidden cards was measured. Do not claim CV selection scores are untouched-test scores.

---

## Small-context work order

Implement these as small, separately tested tasks in this exact order. Keep each task focused enough for a model with limited context; read only the listed architecture chapter plus relevant existing files.

1. **Scaffold:** package, CLI help, paths, pytest/offscreen.
2. **Cards/engine core:** deck, dealing, antes, positions, legal actions.
3. **Betting:** full raises, short all-ins, round transitions.
4. **Settlement:** showdown, side pots, refunds, chip conservation.
5. **Records:** `leduc-gui/2`, validation, safe JSONL I/O.
6. **Views:** acting-player and observer redaction.
7. **Players:** base, human queue, heuristic RNG.
8. **Session:** one interface-independent hand loop.
9. **Simulation spots:** fixed deals, distinct stacks, rotations.
10. **Simulation execution:** 10 threads, coordinator, reproducibility/reports.
11. **Model spec:** all constants, features, histories, sizes, metrics.
12. **Tree features:** pre-action heads-up extraction and equity.
13. **Tree training:** grouped CV/holdout, action and joint sizing.
14. **Tree artifacts/player:** fresh load, deterministic legal inference.
15. **Range contexts:** public rows and 11 backoff levels.
16. **Range counts:** normalized action/joint-size distributions.
17. **Foundations:** population, Dominik, heuristic training/artifacts.
18. **Range inference:** suit hypotheses and full-sequence updates.
19. **Observer memory:** explicit idempotent redacted imports.
20. **Personal EM:** hidden-rank soft counts and showdown anchors.
21. **Adaptation:** 30-hand recency, expert NLL, 10/5/25 blend.
22. **Explanations:** short evidence-based reasons and technical trace.
23. **Main GUI:** table, legal controls, background session.
24. **History GUI:** server replay and explicit import button.
25. **Predictor GUI:** observer-only dataset, stats, explanations.
26. **Release:** cheatsheet, full tests, hash check, old-directory deletion, retest.

After every numbered task: add its tests, run `QT_QPA_PLATFORM=offscreen python -m pytest -q`, and stop on failure. Do not combine tasks 15–21 into one opaque “predictor” implementation; their information and probability boundaries need separate review.
