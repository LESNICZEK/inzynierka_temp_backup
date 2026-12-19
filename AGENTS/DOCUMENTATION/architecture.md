# Leduc Research Project Architecture

**Status:** authoritative design for the fresh implementation  
**Applies to:** the whole project lifetime, including later three-player and exploitative-model work  
**Implementation order:** see `AGENTS/refactor.md`  
**Project rules:** `AGENTS/rules.txt` always takes precedence

This document is a contract, not a description of the old prototype. The old prototype is reference material only. Fresh code must not import it.

---

## 1. Purpose and lifetime direction

The project is a research environment for no-limit Leduc Hold'em. It has four long-term capabilities:

1. Play complete, correctly logged heads-up and three-player hands.
2. Reproduce fair experiments between interchangeable players.
3. Learn opponent behavior from information legally available to an observer.
4. Eventually predict actions under an assumed range and exploit that model in a decision-making player.

The first fresh release implements:

- Two- and three-player GUI play.
- Two- and three-player heuristic simulation.
- Heads-up-only tree imitation players.
- Heads-up-only range prediction and personal adaptation.
- A complete hand-history browser and predictor-memory browser.

The first release deliberately does **not** implement:

- Three-player tree artifacts.
- Three-player range adaptation.
- A user-facing next-action predictor.
- An exploitative decision-making player.
- CFR, GTO, or equilibrium computation.

Those later additions must fit the extension points in chapter 15 without rewriting the engine, game log, player API, or predictor information boundary.

### 1.1 What “clean rewrite” means

Only the root `games.jsonl` dataset carries over. New source code, models, artifacts, GUI, tests, commands, and storage formats are fresh.

The old directory is removed only after the complete replacement passes every test. Until then, it may remain as an unused reference, but:

- no fresh module imports it;
- no fresh command depends on its working directory;
- no old joblib artifact is loaded;
- no old simulation log is used for foundation training;
- no old predictor behavior is treated as correct by default.

### 1.2 Primary design principles

- Keep the game engine independent of Qt and machine learning.
- Keep server-complete records separate from observer-legitimate information.
- Use one game loop for GUI play, simulations, and tests.
- Keep every player's interface identical, whether human or artificial.
- Make random experiments reproducible and independent of worker scheduling.
- Put every model feature, bucket, target, default, and metric name in one specification module.
- Prefer plain, short Python that a first-year computer-science student can follow.
- Add abstraction only at a real boundary. Do not build a framework for imaginary future requirements.
- Tests are a release gate, not optional documentation.

---

## 2. Non-negotiable project constraints

### 2.1 Python style

The current `AGENTS/rules.txt` explicitly requires untyped, simple Python.

Therefore:

- Do not use `typing`, type annotations, `Protocol`, generics, or annotated dataclasses.
- Prefer small plain classes, dictionaries with documented keys, tuples, and functions.
- Validate important dictionary schemas at system boundaries instead of scattering type hints.
- Keep lines short and functions focused.
- Do not introduce metaclasses, dependency-injection frameworks, event-bus frameworks, or complex inheritance trees.
- Do not repeat feature extraction or probability formulas in training and live inference.

Immutability is achieved with copied values, tuples, and disciplined read-only views, not elaborate typed machinery.

### 2.2 Quality priorities

The tree and range implementations require the highest care:

- exact information semantics;
- shared training/inference code;
- deterministic tests;
- clear provenance;
- mathematically normalized probabilities;
- no silent leakage or fallback;
- inspectable metrics and artifacts.

The GUI may remain visually simple, but it must not bypass those boundaries.

### 2.3 Mandatory test-and-handover rule

Before handing **any** code change to the user, the coding agent must:

1. Add or update effective tests for the changed behavior.
2. Run the complete test suite, not only new tests.
3. Run all GUI tests in invisible/offscreen mode.
4. Fix failures rather than deleting, weakening, skipping, or renaming tests to hide them.
5. Report the exact command and result.
6. Keep all tests in the repository.

There is no coverage-percentage target. Tests must broadly exercise each component and specifically cover every scenario named in this document.

Canonical command from the project root:

```bash
QT_QPA_PLATFORM=offscreen python -m pytest -q
```

A documentation-only change requires checking the documents and repository state. Once a test suite exists, the complete suite is still run before final handover of implementation phases.

### 2.4 Cheatsheet maintenance

The root `cheatsheet.txt` must always contain 5–10 useful commands, at most 20 lines. Each command has a one-line description followed by its command. Update it whenever the supported CLI changes.

Never edit `AGENTS/rules.txt` or `AGENTS/prompt.txt`.

---

## 3. Exact game rules

The fresh engine preserves the old game's betting structure, not its implementation mistakes.

### 3.1 Deck and hand strength

- Deck: `Js`, `Jh`, `Qs`, `Qh`, `Ks`, `Kh`.
- Every physical card occurs once per hand.
- Each participant receives one private card.
- At most one public card is revealed.
- There are no burn cards.
- Suits never affect hand strength.
- A private rank matching the public rank makes a pair.
- Every pair beats every unpaired hand.
- All pairs on the same public rank tie.
- Unpaired hands rank `K > Q > J`.
- Showdown ties split the relevant pot.

### 3.2 Participation, stacks, and button

- Supported live table sizes are two and three seats.
- A seat participates when its starting stack is at least the ante of 1.
- Every participant posts exactly 1.
- Antes enter total contributions and the pot, but not street bets.
- At least two participants are required.
- Dealing and both betting rounds start clockwise after the dealer button.
- The dealer therefore acts last among initial participants on both streets, including heads-up preflop.
- The GUI advances the button after each completed hand, including across a busted seat.
- The button determines odd-chip order.

### 3.3 Betting

- No-limit, no raise cap other than stacks.
- Minimum preflop opening bet-to: 2.
- Minimum public-card-round opening bet-to: 4.
- A subsequent minimum full raise is:
  `current street bet + previous full raise increment`.
- The previous full increment starts at 2 preflop and 4 postflop.
- Maximum raise-to is:
  `actor street contribution + actor remaining stack`.
- Fold is legal only when facing a positive amount.
- Check/call is one player API action; the engine records `check` or `call` as appropriate.
- Raise requires raising rights, at least two live players with chips, and a maximum target above the current street bet.

### 3.4 Short all-ins

- A below-minimum bet/raise is legal only when it puts the actor completely all-in.
- A short all-in does not restore raising rights to anyone who had already acted.
- This remains true even across cumulative short all-ins; do not introduce a different poker-room rule.
- Players facing a newly increased price must still respond when they can.
- A short call is capped by remaining stack.
- GUI call text displays the actual amount payable: `min(to_call, stack)`.

### 3.5 Round completion and early showdown

- A full raise reopens action for every other live, non-folded player with chips.
- A check or call removes the actor's current raising rights.
- After preflop betting, reveal one public card and reset street bets.
- If fewer than two players can wager on a round, reveal the public card when necessary and resolve showdown without meaningless additional betting.
- If a fold leaves one live player, award by fold immediately; do not reveal a future board.
- A hand is complete only after fold settlement or showdown settlement.

### 3.6 Pots, refunds, and result semantics

Settlement uses contribution tiers for main and side pots:

1. Sort every positive total-contribution level.
2. For each tier, count all contributors reaching that level, including folded players.
3. Only live players reaching that level are eligible to win it.
4. Split tied amounts evenly.
5. Give odd chips one each clockwise after the button.

An uncalled high tier returned to its sole contributor is a **refund**, not a win.

The old implementation could list a refund recipient as a winner. Fresh behavior must distinguish:

- `refund` settlement;
- contested main-pot win;
- contested side-pot win;
- split-pot win.

`result.winner_seats` and `winner_names` contain winners of contested pots, never refund-only recipients. Preserve the existing result fields for compatibility and add explicit settlement details rather than overloading winner semantics again.

### 3.7 Engine invariants

Every completed hand must satisfy:

- no duplicate physical cards;
- no negative stacks;
- no illegal actor or action;
- every paid amount within stack and legal limits;
- sum of gross payouts equals total contributions;
- `final_stack = starting_stack - contributed + paid_out` per seat;
- sum of net payoffs is zero;
- event snapshots reproduce the same pot, bets, and stacks;
- no unfinished hand is serialized as complete.

---

## 4. Code layout and dependency direction

Fresh source uses a standard `src` package:

```text
leduc2or3player/
├── AGENTS/
│   ├── rules.txt
│   ├── prompt.txt
│   ├── refactor.md
│   └── DOCUMENTATION/architecture.md
├── src/leduc/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── paths.py
│   ├── game.py
│   ├── records.py
│   ├── observations.py
│   ├── session.py
│   ├── players.py
│   ├── tree_player.py
│   ├── simulation.py
│   ├── model_spec.py
│   ├── tree/
│   │   ├── features.py
│   │   ├── train.py
│   │   └── artifacts.py
│   ├── range/
│   │   ├── contexts.py
│   │   ├── model.py
│   │   ├── foundation.py
│   │   ├── adapt.py
│   │   ├── memory.py
│   │   └── explain.py
│   └── gui/
│       ├── app.py
│       ├── controller.py
│       ├── main_window.py
│       ├── history.py
│       └── predictor.py
├── tests/
├── TREE_MODELS/
├── PREDICTORS_MEMORY/
├── SIMULATIONS/
├── games.jsonl
├── cheatsheet.txt
└── pyproject.toml
```

### 4.1 Dependency rules

Dependencies flow inward:

```text
CLI / Qt GUI
    ↓
session, simulation, training, predictor application services
    ↓
game, observations, records, model specification
    ↓
Python standard library and declared external packages
```

Specific rules:

- `game.py` imports no GUI, player, tree, range, or simulation code.
- `players.py` imports the observation contract, not Qt.
- `tree_player.py` may load tree artifacts but does not train models.
- Range modules never import GUI or engine internals to obtain hidden cards.
- GUI controllers translate signals and button presses; they do not reimplement betting or feature formulas.
- Training and live inference import the same feature/context builders.
- `model_spec.py` contains declarations and small pure formulas only, not fitted state.
- `paths.py` is the only module that defines default project-root artifact locations.

The project root is derived from the source file location, not the process working directory. Explicit CLI paths may be relative to the caller's working directory and are then resolved clearly.

### 4.2 External dependencies

Keep dependencies limited to what is used:

- PyQt6 for the desktop GUI.
- numpy, pandas, scikit-learn, joblib, and threadpoolctl for tree training/inference.
- pytest and pytest-qt for tests.

The range foundation and personal statistical model should use plain numeric count tables and standard-library persistence where practical. Do not introduce a second machine-learning framework.

---

## 5. Information views and runtime boundaries

There are three deliberately different viewpoints.

### 5.1 Server-complete view

Used by:

- the engine;
- objective `games.jsonl` records;
- the full server-history browser;
- tree training;
- foundation range training.

It contains every dealt hole card, including cards folded before showdown. Access to this view does not grant permission to copy all of it into another component's memory.

### 5.2 Acting-player view

Passed to a `Player` at a decision. It contains:

- player's seat and nickname;
- player's own private card;
- currently public board;
- legal actions and legal raise limits;
- pot, stacks, street bets, and total contributions;
- folded/participation status;
- dealer and position information;
- chronological public action events;
- no other private cards;
- no remaining deck or future board;
- no predictor-training labels or model-internal targets.

Events and arrays are copied or otherwise protected from mutation. A player cannot corrupt engine history through its observation.

### 5.3 Observer view

Used for personal range memory and live range inference. For heads-up play it contains:

- observer seat/nickname and observer's own private card;
- target seat/nickname and public player kind/bot type;
- public dealer, stacks, actions, and amounts;
- board only after actual reveal;
- public result;
- target card only when genuinely revealed at showdown;
- no unrevealed target card;
- no third-party hidden information.

The observer's own card is legal information and is persisted for future blocker-aware learning. It is not called “public table information”; it is observer-private information.

A spectator view instead represents a non-participating audience member. `observer.role = "spectator"` and `observer.private_card = null`; the observer seat merely identifies the non-target participant for context construction. Spectator inference removes only the public board and genuine showdown cards, never a participant hole-card blocker. One watched hand creates one redacted record for each target, allowing both players to learn from the same public sequence without sharing hidden cards.

### 5.4 Conversion is one-way and explicit

Only a dedicated redaction function converts a completed server record into an observer record. Predictor memory APIs accept observer records, not arbitrary server dictionaries.

The redactor derives showdown reveals from hand outcome:

- only a genuine showdown reveals live target cards;
- folded cards remain unknown;
- an uncontested winner remains unknown;
- the fact that server JSON contains `hole_cards` is never treated as proof of visibility.

Current support is exactly two initial participants. Three-handed observer conversion is rejected with a clear reason until chapter 15's joint multiway model is implemented.

---

## 6. Player and session contract

### 6.1 General player class

`players.py` defines a small `Player` base class with this conceptual interface:

```text
Player.nickname
Player.start_hand(hand_start_view)
Player.choose_action(decision_view) → action dictionary
Player.end_hand(player_result_view)
```

No typing annotations are used. The accepted action dictionaries are exactly:

```python
{"action": "fold"}
{"action": "check_call"}
{"action": "raise", "target": integer_raise_to}
```

Lifecycle rules:

- `start_hand` resets per-hand state and receives only legitimate own/public information.
- `choose_action` receives the current immutable-by-convention decision view.
- `end_hand` is optional for players that do not need it.
- Each player owns its RNG when stochastic; no policy uses module-global random state.
- Nickname is identity for logs and personalization, not a filesystem path.
- Physical seat is not player identity.

### 6.2 Human player

`HumanPlayer` implements the same interface using a thread-safe action queue:

- the session waits in `choose_action`;
- GUI buttons call `submit_action`;
- closing the GUI sends a cancellation sentinel so no worker remains blocked;
- stale actions from a previous hand are rejected;
- the human does not have privileged engine access.

The human is seat 0 by CLI convention in the first GUI, but the engine and player API do not require seat 0 to be human.

### 6.3 Heuristic player

The fresh heuristic preserves the old broad strategy:

- hidden per-hand aggression and calliness sampled from four broad quadrants;
- paired hands played strongly;
- preflop K never folded;
- pot-price-sensitive J/Q continuation;
- variable legal raise sizes;
- randomization only through its injected RNG.

The hidden style is not written to the public log. It is not a stable nickname or archetype by itself.

### 6.4 Tree player

`TreePlayer`:

- loads a fresh artifact once at construction;
- supports initially heads-up games only in this release;
- rejects a three-player configuration loudly rather than falling back to another model;
- builds features through the same module used in training;
- uses `FastModel` for exact tree/encoder inference without reconstructing a pandas prediction frame at each decision; this is an implementation path, not a promised benchmark speedup;
- always chooses the highest-probability learned action;
- never samples actions;
- maps an illegal predicted fold or raise to continue, as the old deterministic imitation did;
- clamps predicted sizing to legal bounds;
- never overrides the learned action with an equity heuristic.

### 6.5 Session loop

`session.py` is the only production hand-driving loop:

1. Construct an engine and its players.
2. Notify each participant of hand start.
3. Obtain the current actor's legitimate observation.
4. Ask that player for an action.
5. Validate and apply it in the engine.
6. Publish public updates to observers such as the GUI/range service.
7. On completion, notify players and return one server-complete record.
8. Persist through the designated writer.

There is no separate bot loop in the GUI or simulation. Custom-player exceptions and unfinished hands are loud errors; they are not silently converted into omitted games.

---

## 7. Records and durable storage

### 7.1 Root dataset preservation

The original root `games.jsonl` must remain unchanged during the rewrite.

Initial preservation facts:

```text
SHA-256: 69f7ff080bc33416f1ab1c039eb8244ab00ed6353585e552a08ad23d0e033de3
Physical lines: 759
Valid JSON records: 757
Malformed lines: 100 and 512
```

Do not repair, reorder, compact, migrate, or delete malformed lines. Readers skip malformed records with line-numbered diagnostics. Writers append new complete records without altering existing bytes.

### 7.2 Compatible server schema

New records keep `schema = "leduc-gui/2"` and all established fields:

- top-level game ID, UTC timestamps, variant, engine, rules;
- dealer button and participant count;
- complete players array;
- board and ordered events;
- result, final stacks, payoffs, and winners.

Established player and event field names retain their meanings. New simulation metadata belongs in run sidecars rather than polluting the clean human dataset.

`result.settlements` is an additive extension containing one entry per tier:

```text
tier level
amount
contributors
eligible seats
kind = main_pot | side_pot | refund
winner seats
odd-chip recipients
```

Old readers can ignore it; new code no longer has to infer refunds from winner arrays.

### 7.3 Write protocol

- Only completed records enter JSONL.
- Simulation workers return records to a coordinator; they never append concurrently.
- A single application writer serializes the complete record as one compact UTF-8 JSON line.
- A file lock protects cross-process appends on the supported Linux platform.
- Writes are flushed; durable hand completion is reported only after success.
- Duplicate `game_id` values are rejected by stores that require uniqueness.
- A failed interactive save remains visible and retryable; starting another hand must not silently discard the only unsaved record.

### 7.4 Read protocol and provenance

Readers validate:

- JSON object shape and schema;
- variant and expected rules for training;
- initial participant count;
- unique seat and nickname requirements;
- required events and completed result;
- card legality/uniqueness when model training needs cards.

Training reports every exclusion category. Generated self-play is never accidentally admitted as human ground truth merely because a nickname matches.

---

## 8. Fair simulation architecture

### 8.1 Meaning of `X` games

The CLI calls the experimental unit a **base spot**. For `X` base spots and `N` players, exactly `X × N` hands are requested.

For every base spot:

1. Sample `N` distinct integer stacks without replacement from 20 through 100.
2. Sample the dealer/button and therefore positions.
3. Shuffle the six-card deck and fix every private card and the future public card.
4. Save this as an immutable deal specification.
5. Play `N` rotations, rotating policy identities through every fixed seat.

If policy `i` occupies base seat `(i + rotation) mod N`, then across the `N` rotations every policy receives every exact:

- starting stack;
- private card;
- seat and dealer-relative position;
- opponent-card arrangement;
- future board.

The fixed future board remains the same even when a particular rotation ends by fold before revealing it.

Nicknames and model identities rotate with policies. Cards and stacks stay with base seats; they do not follow nicknames.

### 8.2 Determinism and threads

- Default worker count is 10 actual Python threads through a small executor.
- The CLI option may change worker count, but not the experimental design.
- A run seed is generated and displayed when not supplied.
- Deck generation depends only on run seed and global base-spot index.
- Heuristic style/action RNG depends only on stable run/spot/rotation/policy keys.
- Worker scheduling and thread count never change a spot, RNG stream, or result.
- Deterministic trees consume no RNG.
- The coordinator orders output by `(spot_index, rotation)` regardless of completion order.

Threads share no mutable player or engine instance. Model payloads may be read-only shared; each hand receives independent policy state.

The coordinator prints simulation progress every 100 completed base spots and once at the end. Progress is reporting only; it does not affect ordering, seeds, or results.

### 8.3 Output and failure behavior

Simulation output never defaults to root `games.jsonl`.

```text
SIMULATIONS/<run_id>/
├── config.json
├── games.jsonl
├── results.json
└── summary.txt
```

`config.json` records seed, spots, rotations, policies, nicknames, model hashes, feature/artifact versions, and worker count. Worker count is provenance only, not an experimental variable.

Any player exception, illegal unrecoverable action, or unfinished requested hand is reported and makes the run failed. No 500-action silent drop is allowed. A conservative action guard may exist only to detect bugs and must report them.

### 8.4 Simulation report

The primary metric is chips:

- base spots, rotations, completed and failed hands;
- per-policy hand count and total net chips;
- mean net chips per hand;
- 95% confidence interval clustered by base spot;
- for two policies, paired mean net difference and 95% base-spot-clustered interval;
- fold-win, showdown, split-pot, and all-in frequencies;
- action frequencies by street;
- run provenance and artifact hashes.

Raw win count is secondary. Refund-only recipients never count as winners. Confidence intervals resample whole base spots, not individual rotations, because rotations within one spot are not independent.

---

## 9. Single model specification

`src/leduc/model_spec.py` is the canonical, human-readable location for:

- tree categorical and numeric feature names;
- original and compact-history feature sets;
- range context fields and backoff levels;
- every numeric formula and bucket boundary;
- history token grammar;
- action targets and size outcomes;
- smoothing and search defaults;
- adaptation constants `10`, `5`, `25`;
- recency half-life `30`;
- metric names and report section names.

Changing a feature, bucket, target, or metric requires changing this module and its tests, then updating this architecture document. No trainer, GUI, or player may privately redefine them.

### 9.1 Shared aggressive-size semantics

For a bet/raise:

```text
raise_increment = actual_raise_to - current_street_bet_before_action
size_ratio = raise_increment / pot_before_action
is_all_in = actual_raise_to == actor_maximum_legal_raise_to
```

This is not `paid / pot`; paid can include a call portion and is strategically different.

The five ratio buckets are:

| Bucket | Ratio |
|---|---:|
| `very_small` | `0 < ratio < .20` |
| `small` | `.20 ≤ ratio < .40` |
| `medium` | `.40 ≤ ratio < .70` |
| `big` | `.70 ≤ ratio < 1.10` |
| `very_big` | `ratio ≥ 1.10` |

`is_all_in` is a separate Boolean. It never replaces the ratio bucket.

Therefore the joint sizing outcome has ten possible labels:

```text
(very_small, false) ... (very_big, false)
(very_small, true)  ... (very_big, true)
```

Examples that must remain distinct:

- all-in for 18% pot: `(very_small, true)`;
- all-in for 120% pot: `(very_big, true)`;
- non-all-in 120% raise: `(very_big, false)`.

When merging rare tree sizing classes, only adjacent ratio buckets with the same all-in flag may merge. All-in and non-all-in outcomes never merge. The initial implementation uses five buckets; more buckets require evidence of better grouped-validation performance and a specification-version change.

### 9.2 Shared history grammar

History is relative to the modeled player:

- tree: `hero`, `opp1`, and future `opp2`;
- heads-up range: `target` and `observer`.

Each action token records:

```text
street : actor : action [ : is_all_in ] [ : size_bucket ]
```

Non-aggressive actions omit sizing fields. Aggressive actions include both all-in flag and ratio bucket. A street separator makes preflop and public-card actions unambiguous.

The model does not one-hot encode exact chip histories. Exact values remain in records; pot-relative buckets prevent almost every line from becoming a unique category.

---

## 10. Tree imitation player

### 10.1 Scope and learning goal

Tree training is supervised player imitation, not GTO and not range inference. This release trains only records whose **initial** `player_count == 2`.

A three-handed hand that later becomes heads-up is never admitted. This fixes the old contamination where most of the nominal 2p artifact came from initially three-handed hands.

The model predicts:

1. `fold`, `continue`, or `raise`;
2. conditional on raise, a joint `(size_bucket, is_all_in)` outcome.

There is one deterministic runtime mode: choose the most likely action/size. No sampled mode exists.

### 10.2 Training source policy

`train-tree --name Dominik` selects participating players by case-insensitive trimmed nickname, with these safeguards:

- default human training requires `kind == human`;
- heuristic training requires `bot_type == heuristic` when explicitly requested;
- generated tree decisions are excluded by default;
- duplicate target nicknames in one record are an error;
- malformed, duplicate, nonstandard-rule, unfinished, and non-heads-up records are reported and excluded;
- simulations require a separate explicit provenance option and are never mixed accidentally.

The authoritative default source is root `games.jsonl`, using all currently valid eligible hands, not the old artifacts' apparent prefix. Optional ISO `--before`/`--after` filters select by `finished_at`: before excludes hands finished at/after its cutoff, and after excludes hands finished before its cutoff. Cutoffs are recorded in provenance.

### 10.3 Original 58 feature set

The original comparison set contains 30 categorical features:

```text
street, private_rank, board_rank, position, bet_level,
last_aggressor, preflop_aggressor, preflop_closer, num_active,
made_pair, opp1_position, opp2_position,
spr_bucket, equity_bucket, call_price_bucket, bet_to_pot_bucket,
hero_stack_to_pot_bucket, opp1_stack_to_pot_bucket,
opp2_stack_to_pot_bucket, pot_bucket, min_raise_to_pot_bucket,
max_raise_to_pot_bucket, opponent_raises_bucket,
raise_count_street_bucket, preflop_actions_bucket,
num_opponents_bucket, can_fold, can_raise,
dealer_distance_bucket, last_raise_to_pot_bucket
```

It contains 28 numeric features:

```text
pot, hero_stack, opp1_stack, opp2_stack, spr, bet_to_pot,
call_price, preflop_pot, equity, opponent_raises,
num_opponents, effective_stack, effective_stack_to_pot,
hero_stack_to_pot, opp1_stack_to_pot, opp2_stack_to_pot,
opponent_bet_fraction, pot_odds, min_raise_increment,
max_raise_increment, min_raise_increment_to_pot,
max_raise_increment_to_pot, raise_count_this_street,
preflop_action_count, dealer_distance, last_raise_size,
last_raise_size_to_pot, ante
```

Heads-up-only values for absent `opp2` fields remain explicit (`none`/0) in the comparison set. The compact set removes useless or duplicate information through validated selection rather than manual runtime special cases.

### 10.4 Compact-history feature set

Remove four exact redundancies:

- `spr`, retaining `effective_stack_to_pot`;
- `opponent_bet_fraction`, retaining `bet_to_pot`;
- `pot_odds`, retaining `call_price`;
- `num_opponents_bucket`, retaining `num_opponents`.

Add four categorical histories:

- `history_full`;
- `preflop_line`;
- `street_line`;
- `history_last_2`.

Training compares original-58 and compact-history candidates using the same hand-grouped splits. The primary objective is deterministic top-action accuracy. A compact model is preferred only when statistically competitive under the one-standard-error rule; ties then prefer fewer features, leaves, and depth. This is a safeguard, not a promise that compactness can never hurt future data.

### 10.5 Feature formulas and categories

Every feature row is created **before** applying the current action.

Base definitions:

- `street`: `preflop` or `postflop`.
- `private_rank`: actor's own J/Q/K.
- `board_rank`: `none` before reveal; otherwise J/Q/K.
- `position`: first/last in initial participant order; `middle` reserved for later multiway support.
- `bet_level`: `not_facing_bet`, `opening_bet`, `2-bet`, `3-bet`, or `4-bet_plus`.
- `last_aggressor`: none/hero/opponent on current street.
- `preflop_aggressor`: none/hero/opponent.
- `preflop_closer`: last preflop actor, used as the postflop closer feature; preflop rows retain the explicitly documented current/none convention for compatibility comparison.
- `num_active`: initial participants not yet folded, including all-in live players.
- `made_pair`: canonical string `True` or `False`.
- opponent slots use a stable documented order; heads-up has only `opp1`.
- `pot = max(1, pot_before)`.
- `hero_stack`: chips behind before action.
- `effective_stack`: minimum chips behind among hero and live opponents.
- `effective_stack_to_pot = effective_stack / pot`.
- `bet_to_pot = to_call / pot`.
- `call_price = to_call / max(1, pot + to_call)`.
- `preflop_pot`: current pot preflop; final preflop pot after board reveal, never future information preflop.
- `opponent_raises`: sum of opponent bets/raises across the hand so far.
- `min_raise_increment`: previous full raise increment, initialized 2/4.
- `max_raise_to = hero_street_bet + hero_stack`.
- `max_raise_increment = max_raise_to - current_street_bet`.
- `can_raise`: current engine legality.
- `can_fold`: `to_call > 0`.
- `dealer_distance`: index in initial clockwise action order.
- `last_raise_size`: previous full increment on this street.
- `ante`: 1.

Bucket edges are inclusive at the upper edge for these legacy numeric buckets:

- SPR and stack/pot buckets: 1, 2, 4, 8, 16, then `16+`.
- Equity: .2, .4, .6, .8, then `.8-1`.
- Call price: .1, .2, .33, .5, .67, then `.67+`.
- Bet/pot: .01, .25, .5, 1, 1.5, 2, with a separate zero label.
- Pot: 4, 8, 16, 32, 64, 128, then `128+`.
- Min/max/last raise-to-pot: .25, .5, 1, 1.5, 2, then `2+`.
- Opponent raises: `0`, `1`, `2+`.
- Street raises: `0`, `1`, `2`, `3+`.
- Preflop action count: `0-1`, `2-3`, `4-5`, `6+`.
- Dealer distance: `0`, `1`, `2`, `3+`.

Categorical values are strings at both training and inference. Numeric values must be finite; missing/invalid values are not silently converted into plausible real states.

### 10.6 Equity input

`equity` is only an input feature, never an action override.

It enumerates legal opponent private cards and, preflop, possible future public cards. Known hero/public cards are blockers. Ties split showdown share equally.

Opponent rank weights depend on that opponent's prior whole-hand raise count:

| Prior raises | J | Q | K |
|---|---:|---:|---:|
| 0 | 1.0 | 1.0 | 1.0 |
| 1 | 0.7 | 1.0 | 1.5 |
| 2+ | 0.4 | 1.0 | 2.0 |

The result is exact only conditional on this declared prior. Reports call it heuristic range-weighted equity, not true opponent equity.

### 10.7 Targets and legal runtime sizing

Action mapping:

- logged `fold` → `fold`;
- logged `check`, `call`, or legacy `check_call` → `continue`;
- logged `bet` or `raise` → `raise`.

Only actual aggressive rows enter sizing training. Their target is the shared `(size_bucket, is_all_in)` pair.

Rare adjacent non-all-in ratio classes may merge within the same all-in flag when they have fewer than five examples. Every merge is recorded. A representative pot ratio is the median observed ratio for that final class, calculated using training data only. Defaults are used only for a declared missing class and are reported.

At runtime:

- all-in chooses maximum legal target;
- non-all-in chooses `current_bet + round(pot × representative_ratio)`;
- target is clamped to legal minimum/maximum;
- illegal predicted fold or raise becomes continue;
- a missing heads-up artifact is an error, never a silent heuristic fallback.

### 10.8 Model pipeline and search

Each candidate is:

```text
ColumnTransformer(
    categorical → OneHotEncoder(handle_unknown="ignore"),
    numeric → passthrough
)
→ DecisionTreeClassifier(random_state=declared_seed)
```

Preprocessing is fitted inside each training fold. Numeric scaling is unnecessary for trees.

Current search defaults are:

- action and conditional sizing have separate random hyperparameter searches;
- 160 random configurations plus the default configuration in full mode;
- hand-grouped `GroupKFold`, with at most three folds, for every candidate;
- one-standard-error preference for simpler trees;
- action seed 44 and sizing seed 144 for heads-up;
- quick mode: 8 random configurations plus the default configuration;
- deployment leaf smoothing alpha 0.

Search space:

- max depth: 2, 3, 4, 5, 6, 7, 8, 10, None;
- min samples split: 4, 6, 8, 10, 12, 16, 20, 24, 32;
- min samples leaf: 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 30;
- cost-complexity alpha: 0, .00005, .0001, .0003, .0007, .0015, .003, .006, .01;
- criterion: gini, entropy, log loss;
- splitter: best or random;
- max leaf nodes: 4, 6, 8, 10, 12, 16, 20, 24, 32, None;
- max features: None, sqrt, log2, .75.

Leaf probabilities shrink toward the root training class distribution:

```text
P(class) = (leaf_class_count + alpha × root_class_prior)
           / (leaf_total + alpha)
```

Smoothing changes probabilities, not splits.

### 10.9 Honest validation protocol

When class and hand support permit:

1. Reserve 20% of whole hands as an untouched test set.
2. Run repeated stratified hand-grouped CV on the remaining 80%.
3. Select feature set, hyperparameters, and smoothing there.
4. Fit on that 80% and evaluate once on the held-out 20%.
5. Fit a separate deployment artifact on all eligible hands after reporting.

Grouping is by `game_id`; decisions from one hand never cross a split. Size-label merging and representatives are recomputed within each training fold. Test hands are never used to select compact versus original features.

If a valid holdout cannot contain every required class, report that fact and use grouped-CV estimates explicitly labelled **model-selection estimates**, not untouched-test performance. Do not fabricate a score from one hand or an empty test set.

### 10.10 Required tree metrics

Dataset section:

- eligible, malformed, duplicate, wrong-variant, wrong-rules, and non-heads-up records;
- unique hands, decisions, raises;
- action and joint-size class counts/percentages;
- selected feature set and count.

Action section:

- accuracy, the primary deterministic objective;
- balanced accuracy;
- multiclass log loss;
- mean probability assigned to the true class;
- per-class precision, recall, F1;
- confusion matrix;
- majority-class accuracy baseline;
- uniform-probability log-loss baseline.

Sizing section, conditional on actual raises only and evaluated with the same hand-grouped protocol as action search:

- exact joint bucket/all-in accuracy;
- balanced accuracy;
- log loss;
- mean true-class probability;
- per-class precision/recall/F1 and confusion matrix;
- pot-relative raise-increment MAE and median absolute error after legal conversion.

Joint/complexity section:

- joint action+size exact-match accuracy; non-raises need only correct action;
- tree depth and leaf count;
- selected hyperparameters and smoothing;
- impurity feature importance, labelled descriptive rather than causal;
- original-58 versus compact-history comparison;
- training metrics labelled diagnostic only.

### 10.11 Fresh artifact layout

```text
TREE_MODELS/<strategy_key>/heads_up/
├── model.joblib
├── metrics.json
├── report.txt
├── action_tree.txt
├── sizing_tree.txt
├── action_feature_importance.csv
├── sizing_feature_importance.csv
└── provenance.json
```

Artifacts are fresh and versioned; old joblib files are incompatible by design.

Provenance includes:

- source path and SHA-256;
- eligible game-ID manifest or reproducible manifest hash;
- malformed/excluded counts;
- full CLI configuration and random seeds;
- feature specification version;
- model format version;
- Python/numpy/pandas/sklearn/joblib versions;
- training timestamp;
- deployment model hash.

Joblib loading is restricted to trusted project-local artifacts because pickle-based formats can execute code during deserialization. Artifact loading validates exact feature order, heads-up scope, model version, and required payloads.

---

## 11. Range predictor: purpose and statistical contract

The range predictor answers:

> Given the observer's card and all public actions so far, what is the normalized probability that the target holds each possible rank/card?

It does not choose actions. Its internal rank-conditional action probabilities are evidence measurements, not a user-facing action predictor.

### 11.1 Two fundamentally different training stages

**Foundation training** may use the complete server view and actual acting ranks, including unrevealed folded cards. It creates three immutable experts:

- `population`: every participant in valid initially heads-up `games.jsonl` records;
- `Dominik`: only the human named Dominik in those records;
- `heuristic`: every heuristic bot regardless of nickname.

**Personal adaptation** learns a new nickname such as Kuba only from explicitly approved observer records. It never receives Kuba's unrevealed server-side card.

Foundation simulations, three-handed hands, malformed records, and generated self-play are excluded by default. Personal imports never mutate a foundation or another predictor. Foundation changes require an explicit retraining command and produce a new version.

### 11.2 Public decision contexts

A separate context is built before every target action. Fields are:

| Field | Values/meaning |
|---|---|
| `street` | `preflop` or `postflop` |
| `board_rank` | `none`, `J`, `Q`, `K`; only after reveal |
| `position` | `first` or `last` in initial heads-up order |
| `facing` | `yes` if target owes chips, otherwise `no` |
| `call_to_pot_bucket` | `zero`, `(0,.25]`, `(.25,.5]`, `(.5,1]`, `>1` |
| `spr_bucket` | effective stack/pot: `0-1`, `1-2`, `2-4`, `4-8`, `8+` |
| `raise_count` | current-street `0`, `1`, `2`, `3+` |
| `last_aggressor` | `none`, `target`, `observer` this street |
| `preflop_aggressor` | `none`, `target`, `observer` |
| `preflop_closer` | last preflop actor, meaningful postflop |
| `can_raise` | current engine legality |
| `history_full` | every earlier public action |
| `history_last_3` | last three public actions |
| `history_last_2` | last two public actions |
| `history_last_1` | last public action |

Exact pot, stacks, call amount, current bet, minimum/maximum target, and timestamps are stored for audit but are not all used as fragile categorical keys.

History includes both actors because observer actions establish the target's situation. Only target actions contribute direct target-rank likelihood factors.

Observer and target identities select models; the observer's private card affects card removal, not the target's behavioral tendencies. Future board cards are never visible in a preflop context.

### 11.3 Action and sizing distributions

Action classes are:

```text
fold, check, call, bet, raise
```

All-in is not an action class. It and the five ratio buckets form the joint sizing outcome for bet/raise.

For every candidate rank and context, the model learns normalized distributions:

```text
P(action | rank, context)
P(is_all_in, size_bucket | rank, aggressive_action, context)
```

Impossible action classes are masked and the legal distribution is renormalized. Call all-ins remain calls. Aggressive all-ins retain both their all-in flag and ratio bucket.

### 11.4 Hierarchical backoff

Fine to coarse levels are:

1. Full history plus every non-history context field.
2. Last 3 actions plus every non-history context field.
3. Last 2 actions plus every non-history context field.
4. Last action plus every non-history context field.
5. Every non-history context field, without a history key.
6. Street, board, position, facing, raise count, call bucket.
7. Street, board, facing, raise count.
8. Street, position, facing.
9. Street, facing.
10. Street only.
11. Rank-specific global frequencies.

Each level uses Dirichlet shrinkage toward the next broader level:

```text
P_l(a | r,c) =
    (N_l(r,c,a) + alpha × P_(l+1)(a | r,c))
    / (N_l(r,c) + alpha)
```

Initial `alpha` is 4 and lives in `model_spec.py`. The broadest prior is explicit and symmetric over legal outcomes. Empty support produces that prior or “unavailable” as configured, never probability 1 for every action.

Sizing uses the same auditable backoff idea, conditional on aggressive action. Every distribution sums to 1 after legal masking.

### 11.5 Physical card hypotheses

Inference uses physical cards, then aggregates to ranks. Initially each rank has two suits. Remove:

- observer's private card;
- currently revealed public card;
- any genuine public showdown reveal.

Suit-level weights make without-replacement constraints exact. Behavioral probabilities depend on rank, not suit.

For a current prefix, each candidate has an unnormalized weight:

```text
candidate card prior
× product of every target action likelihood so far
× product of every target joint sizing likelihood so far
```

Weights are normalized after every update. Board reveal updates card constraints without resetting behavioral evidence. After target fold, the range is frozen and labelled “range at fold.” At showdown, genuine reveal collapses the corresponding hypothesis.

Observer actions modify future contexts but are not independent evidence of the target's rank. The observer's known card is used only through legal card removal.

### 11.6 Why history is sequential

For target actions `a1 ... at`, the likelihood for rank `r` is:

```text
P(a1 | r,C1)
× P(a2 | r,C2)
× ...
× P(at | r,Ct)
```

Each later context contains earlier public history. The resulting posterior is carried to the next action instead of restarting from blockers.

Thus a preflop 3-bet followed by an observer call still affects the meaning of a postflop check. This is the probability chain rule, not double-counting.

For an aggressive action, action and joint sizing are applied together in production. Explanation code may decompose their individual contributions without changing the final result.

### 11.7 Full public-hand likelihood

For expert `E` and a public target hand `h`:

```text
P(h | E) = Σ_r [
    P(r | observer card, public cards)
    × Π_t P_E(target_action_t | r, context_t)
    × Π_sized_t P_E(all_in_t, bucket_t | r, action_t, context_t)
]
```

The sum over rank occurs after multiplying the whole sequence, not after averaging separate action posteriors. A target has one fixed rank throughout the hand.

This marginal likelihood serves three purposes:

- comparing population/Dominik/heuristic on public hands;
- EM responsibilities for hidden personal cards;
- public-information evaluation that needs no hidden label.

At genuine showdown, the sum collapses to the shown rank. At non-showdown, every physically possible rank remains latent.

### 11.8 Personal EM learning

For each approved target nickname, personal statistics are fitted from its observer records:

1. Initialize from the selected reference behavior and declared smoothing.
2. **E-step:** compute each hand's public posterior responsibilities over J/Q/K using the complete public target sequence.
3. **M-step:** add fractional action and sizing counts to every applicable backoff level.
4. Recompute distributions and weighted public-hand likelihood.
5. Repeat until the declared likelihood tolerance or iteration cap is reached.

For a non-showdown hand with final responsibilities J=.14, Q=.14, K=.72, each target action contributes .14 to J's count for that action, .14 to Q, and .72 to K. It never becomes a fabricated hard K label.

For a shown K, responsibilities are exactly J=0, Q=0, K=1.

Live prediction uses only the current prefix. Retrospective training may use the complete approved public hand to calculate responsibilities, but never an unrevealed target card.

EM cannot create information that is fundamentally unidentifiable. Smoothing, foundation anchors, genuine showdowns, nonzero legal priors, and uncertainty diagnostics are mandatory. A high-confidence soft assignment is not reported as an observed card.

### 11.9 Recency

Foundation models are immutable and unweighted. Personal training and archetype selection use a 30-target-hand half-life:

```text
age = newest_target_hand_index - hand_index
recency_weight = 0.5 ** (age / 30)
```

Examples:

- latest hand: 1.0;
- 30 hands old: .5;
- 60 hands old: .25;
- 90 hands old: .125.

Hands are ordered by `finished_at`, then `game_id`, not import order. Therefore importing the same hands in a different order gives the same model.

Recency multiplies personal M-step counts and the public-hand NLL used for archetype selection. EM convergence uses the weighted likelihood.

The 10/5/25 blend uses **raw unique approved hand count**, not recency-effective count. Otherwise an old large history could never enter the personal stage. GUI stats show both raw count and effective recent count:

```text
effective_hands = sum(recency_weight)
```

A separate effective-sample diagnostic may use `sum(w)^2 / sum(w^2)` and must not be conflated with the simpler sum above.

### 11.10 Archetype selection

For target nickname `Kuba`:

1. Gather all approved Kuba hands in the current predictor.
2. Compute each foundation expert's marginal public-hand NLL.
3. Weight each hand by recency.
4. Select Dominik or heuristic with the lowest weighted mean NLL.
5. Report population NLL as a baseline even though population has its own separate blend component.

No target hidden rank is used. With no approved hands, population is the entire prediction.

### 11.11 Exact population/archetype/personal blend

Let `H` be raw unique approved hands for this target in this predictor.

```text
w_own = max(0, H - 10) / (max(0, H - 10) + 25)
w_archetype = (1 - w_own) × H / (H + 5)
w_population = 1 - w_own - w_archetype
```

Interpretation:

- First 10 hands have no personal weight.
- Personal weight begins on hand 11.
- At 5 hands, population and archetype each weigh 50%.
- At 35 total hands, personal weight is 50%.
- Personal never needs to be forced to exactly 100%.

| H | Population | Archetype | Personal |
|---:|---:|---:|---:|
| 0 | 100% | 0% | 0% |
| 5 | 50.0% | 50.0% | 0% |
| 10 | 33.3% | 66.7% | 0% |
| 11 | 30.0% | 66.1% | 3.8% |
| 25 | 10.4% | 52.1% | 37.5% |
| 35 | 6.3% | 43.8% | 50.0% |
| 50 | 3.5% | 35.0% | 61.5% |
| 100 | 1.0% | 20.7% | 78.3% |

The mixture combines expert **hand likelihoods before rank normalization**:

```text
mixed_candidate_weight =
    w_population × population_candidate_weight
    + w_archetype × selected_archetype_candidate_weight
    + w_own × personal_candidate_weight
```

Then normalize across candidates. Do not average three already normalized range percentages independently of their hand likelihoods.

Weights come only from previously approved memory. The current unapproved live hand cannot train a model or alter its own expert weights.

### 11.12 Explicit predictor memory

Default storage:

```text
PREDICTORS_MEMORY/
├── _foundations/
│   └── <foundation_version>/
│       ├── model.json.gz
│       ├── metrics.json
│       └── provenance.json
└── <predictor_id>/
    ├── config.json
    ├── observer_games.jsonl
    ├── personal_models.json.gz
    └── stats.json
```

`observer_games.jsonl` is the personal source of truth. Fitted models and stats are reproducible caches. Foundation provenance references the complete source dataset and hash without pretending those raw games are personal approved memory.

Every predictor directory contains:

- a safe user-selected predictor ID and configuration;
- selected immutable foundation version;
- only explicitly imported completed heads-up observer hands;
- personal target models, weights, and diagnostics;
- no hidden target card unless genuinely shown.

Imports are idempotent by `game_id`. A duplicate click changes no model or counts. Model/cache writes use temporary files and atomic replacement. A per-predictor thread/file write lock serializes the complete read-fit-append-cache operation across GUI entry points and processes. Import errors do not partially update counts. The current implementation deliberately rebuilds from observer source records: import `k` performs expert NLL and every EM iteration over all `k` hands, so sequential imports have roughly quadratic cumulative work. Timestamped start/finish logs expose this cost rather than hiding it.

### 11.13 Import rules

A hand may enter personal memory only through an explicit user action:

- “Add to predictor” after a completed live hand; or
- “Add to predictor” on a completed record in the full history browser.

There is no automatic import at startup, hand completion, history opening, or predictor training. The explicit `observe-range --log ... --hands N --predictor ID` command is the spectator exception: it imports each watched heads-up hand twice, once per target, with no private-card blocker. Duplicate identity is `(game_id, target seat)` so both targets can learn while repeated watches remain idempotent.

The participant import service requires:

- completed valid server record;
- exactly two initial participants;
- legitimate observer selection;
- current predictor selected by CLI;
- successful redaction to observer view;
- no existing `game_id` in that predictor.

Live observer defaults to the human player. History defaults to the unique human participant; ambiguous records require explicit observer selection. Replaying only a prefix does not create a partial import—the selected record must still be complete.

Live and History imports share one controller-owned background worker. During fitting the button shows “Adding...” and New hand/Restart are blocked. After import, the button becomes “Added” or “Already in predictor,” and the next hand loads the upgraded cache. The active hand never changes its own inference. A failure leaves import available for retry and displays the reason.

### 11.14 Range explanation contract

The GUI explains the actual evidence trace, not generic poker stereotypes.

For action `t` and rank `r`:

```text
evidence = log P(r | history_t) - log P(r | history_t-1)
impact = 0.5 × Σ_r abs(P(r | history_t) - P(r | history_t-1))
```

Evidence says which ranks an action supported or weakened. Impact ranks evidence items by total percentage-point movement.

The main panel contains:

- a scrollable table with up to three highest-impact rows;
- `Situation`, `Impact %`, and `What Happened` columns;
- target street, position, board, prior line, and current action/size in `Situation`;
- exact before/after percentages for all of J, Q, and K in `What Happened`;
- final normalized J/Q/K percentages.

Per-expert movement, joint-sizing explanations, and supporting prose are not duplicated in the live panel. The compact expert table above the range bars remains the sole expert-weight/range summary.

A visible row is telegraphic rather than generated prose:

```text
PREFLOP · OUT OF POSITION · SMALL CALL | 13.0% |
J: 33.0% → 40.0%; Q: 33.0% → 50.0%; K: 34.0% → 10.0%
```

The main panel does not use “Bayes,” “posterior,” “log loss,” “likelihood,” or formulas.

Every table cell is generated from actual model values. It must not claim “K is impossible” unless blockers make it impossible, and must not interpret a high raw action frequency as support without comparison against other ranks.

History replay computes explanations using only the timeline prefix. Predictor-memory replay of an imported hand is labelled in-sample interpretation, not held-out accuracy.

### 11.15 Range evaluation and browser metrics

All approved hands, including folds:

- public next-action log loss:
  `-log Σ_r P(r | history) × P(action | r,context)`;
- public joint-sizing log loss after aggressive actions;
- full-public-hand NLL per hand and per target decision;
- values by street and action class;
- population, Dominik, heuristic, and blended comparisons.

Genuine showdowns only, using the pre-reveal range:

- rank log loss;
- multiclass Brier score;
- top-rank accuracy;
- availability-only baselines;
- ten-bin reliability table and expected calibration error;
- showdown sample count beside every value.

No rank accuracy is reported for hidden cards in the predictor browser. Showdown metrics are explicitly a selected subset, not evidence of performance on all hands.

The separate `evaluate-range` simulation is an explicitly privileged offline oracle experiment, not a live-information metric. Required `--target-bot`, `--observer-bot`, `--target-name`, and `--observer-name` arguments declare the matchup; either side may be heuristic or a tree. It sequentially predicts the target from the participant observer's view before importing each hand, saves the final range on the last observed street, and uses the server rank only to score probability-mass error. Folded cards remain excluded from observer memory. It reports every simulated hand, an availability-only baseline, cumulative and 20-hand rolling means, and the actual pre-hand archetype/mixture in CSV, JSON, and SVG artifacts. By default it uses fresh isolated memory; `--predictor` resumes a persistent on-disk predictor. `--no-learn` disables every import for paused evaluation with fixed archetype and mixture weights; a fresh named predictor therefore remains population-only. Already-imported experiment IDs are rejected to prevent current-hand leakage. Timestamped progress identifies the matchup and selected archetype separately from its weight, and each import records its hand count and elapsed fitting time.

Personal diagnostics:

- raw/effective hands and target decisions;
- showdown/non-showdown/fold-ended counts;
- expert NLL values and selected archetype;
- exact three blend weights;
- EM iterations, likelihood improvement, and tolerance;
- mean posterior entropy on unrevealed hands;
- support by backoff level;
- prequential prediction-before-learning evaluation where feasible.

Dataset-browser statistics:

- approved hands and unique game IDs;
- observer/target nickname counts;
- action counts by class and street;
- shown versus latent targets;
- fold/showdown outcomes;
- foundation version and source hash;
- duplicate import count;
- predictor path and last model update.

---

## 12. GUI architecture

### 12.1 Main window

The GUI is intentionally minimal:

- approximately 35–40% width for a compact table;
- approximately 60–65% for the useful right panel;
- no decorative dashboard cards, redundant subtitles, or large empty felt;
- no board/deal setup widgets;
- compact header with History, Predictor memory, and New hand.

The table shows only seats, dealer, own/public cards, legitimate showdown cards, pot, bets, and stacks.

The right panel prioritizes:

1. Opponent range as normalized J/Q/K bars and percentages.
2. A scrollable three-column table for two or three highest-impact evidence rows.
3. Current hand status and compact legal action controls.

Three-handed live play works with heuristic players. Range and tree panels do not pretend to support three players; range UI is hidden or marked “heads-up only,” and selecting a tree player for three players is a configuration error.

### 12.2 Action controls

- Fold only when legal.
- Context-sensitive Check or actual payable Call.
- Raise-to numeric input with Min, Pot, and All-in presets.
- Pot-sized raise formula:
  `current_bet + pot + to_call`, clamped legally.
- No controls are active out of turn.
- Double clicks cannot apply duplicate actions.
- Bot/model work does not freeze the Qt event loop.

### 12.3 Interactive session behavior

- CLI initial stacks are used for the first hand.
- Final stacks carry into subsequent hands.
- Dealer rotates after each completed hand.
- Busted seats sit out; the interactive session ends when the human cannot continue or fewer than two seats are solvent.
- Explicit restart restores CLI stacks and dealer state.
- Optional `--seed` is supported; no fixed-board option exists.
- Live completion shows only own and genuine showdown cards, not folded/uncontested server secrets.

### 12.4 Full history browser

The server-history browser:

- reads root `games.jsonl` by default;
- lists newest completed hands first;
- supports stepping, previous/next, and autoplay;
- reconstructs states from validated events;
- may display all dealt cards because it is explicitly the objective completed-server-history view;
- clearly distinguishes refunds, main pots, and side pots;
- offers explicit “Add to current predictor” for eligible completed heads-up hands.

History range replay uses only the event prefix and observer-legitimate information. It does not use future board or target cards.

### 12.5 Predictor-memory browser

This browser is not the full server-history browser. It displays only what the selected predictor legitimately stores:

- observer card;
- target/public identities;
- public actions and amounts;
- revealed board;
- genuine shown target cards;
- latent/unknown markers everywhere else.

It also shows the statistics in section 11.15, current target adaptation stage/weights, recent effective hands, model support, and foundation provenance.

A user must be able to inspect any stored observer hand and verify that no unrevealed target card is present.

### 12.6 Agreed live-table and replay presentation

The visual presentation uses a green poker table with the human seat anchored at the bottom and bot seats across the top. It preserves the existing information boundaries: live seats show only the human card, public cards, and genuine showdown reveals.

A readable live action feed presents chronological actions with street, actor, action, and relevant amount context. It supplements the table and legal controls rather than replacing the underlying public event record.

The full server-history browser provides action-by-action replay through Previous/Next and Autoplay. Because it is explicitly the completed-server view, it shows **all dealt cards**, including folded and uncontested cards, while reconstructing each action state from the selected event prefix. This display privilege never passes server-hidden cards into live inference or predictor memory.

Heads-up range bars display normalized J/Q/K probabilities summing to 100% within display rounding. The bars are hidden when no foundation is loaded; an empty predictor or missing foundation must not produce fabricated equal-probability bars. Three-handed range UI remains unavailable under the existing scope contract.

Live inference combines population, selected-archetype, and personal candidate weights before normalization whenever approved target memory exists. A compact text table shows every expert's mixture weight and J/Q/K percentages above the large final blended-range bars. Concentration is not displayed during live play. Approved target-hand support remains visible.

Explanations show up to three highest-impact rows. Each table row describes the target opponent's exact street, position, board, relevant prior line, call or aggressive size, and all-in state, with exact before/after percentages for all three ranks. Range impact is `0.5 × sum(abs(after - before))`: probability mass moved, not accuracy or confidence. The table scrolls so long content remains accessible. Generic stereotypes are forbidden when the matched rank-conditional distributions do not support them.

Full history supports filtering by game-ID/nickname substring and minimum final pot. Predictor inspection is part of the GUI; importing approved hands rebuilds personal caches in the background. The separate `evaluate-range` command creates fresh experimental memory and never imports the user's predictor implicitly.

---

## 13. CLI and artifact lifecycle

Canonical commands use `python -m leduc` from the project root after editable installation.

### 13.1 Interactive examples

```bash
python -m leduc gui --players 2 --nickname Dominik \
  --bots heuristic --bot-names Kuba --predictor predictor1

python -m leduc gui --players 3 --stacks 100,80,60 \
  --nickname Dominik --bots heuristic,heuristic \
  --bot-names Kuba,Alice --predictor predictor1
```

Rules:

- one human nickname and one nickname per bot are supported;
- nicknames are case-insensitively unique within a game;
- the same nickname across sessions intentionally refers to the same personalization identity;
- tree syntax is `tree:STRATEGY_NAME`;
- `--predictor` defaults to `predictor1` unless the final CLI deliberately makes it required;
- a missing foundation leaves the game playable but range UI unavailable with a clear setup message.

### 13.2 Simulation examples

```bash
python -m leduc simulate --spots 100 --players 2 \
  --bots heuristic,tree:Dominik --names Kuba,TreeDominik \
  --threads 10 --seed 42

python -m leduc simulate --spots 100 --players 3 \
  --bots heuristic,heuristic,heuristic --names A,B,C \
  --threads 10 --seed 42
```

`--spots 100` means 200 records for two players and 300 for three. Human players are rejected in simulation. Tree players reject three-player simulation until corresponding artifacts exist. Runtime tree preprocessing is compiled to direct numpy operations with output-equivalence tests against the training pipeline. Progress is printed every 100 completed spots; worker scheduling never changes deals, actions, records, or reports.

### 13.3 Training and evaluation

```bash
python -m leduc train-tree --name Dominik --log games.jsonl
python -m leduc train-tree --name Dominik --log games.jsonl \
  --before 2026-11-01 --output TREE_MODELS/DominikOctober/heads_up
python -m leduc train-foundation --log games.jsonl
python -m leduc analyze-human --name Dominik --log games.jsonl
python -m leduc observe-range --hands 100 --log SIMULATIONS/run-99/games.jsonl --foundation FOUNDATION_PATH --predictor audienceA
python -m leduc evaluate-range --hands 200 --target-bot heuristic --observer-bot tree:DominikOctober --target-name Heuristic --observer-name TreeDominik --foundation FOUNDATION_PATH --seed 42
```

Training writes fresh versioned artifacts atomically. It never trains silently during GUI startup. The cheatsheet exposes only the most useful subset of these commands.

Tree training supports inclusive `--after` and exclusive `--before` UTC cutoffs recorded in provenance. `analyze-human` reports observed chip baselines and bootstrap intervals without fitting a policy. Public-behavior metrics and showdown-only rank metrics retain the distinct interpretations in section 11.15.

---

## 14. Test architecture

### 14.1 Test layout

```text
tests/
├── test_game.py
├── test_records.py
├── test_players.py
├── test_simulation.py
├── test_tree_features.py
├── test_tree_training.py
├── test_range_model.py
├── test_range_memory.py
├── test_range_adaptation.py
├── test_range_explanations.py
└── gui/
    ├── test_main_window.py
    ├── test_history.py
    └── test_predictor.py
```

Fixtures and small synthetic JSONL records live under `tests/fixtures` or are built by simple helpers. Tests never write to the real root `games.jsonl`, real predictor memory, or real model artifacts. Every test receives an isolated temporary project path.

### 14.2 Engine and record tests

At minimum:

- legal action sets on both streets;
- opening minima 2/4 and no-limit maximums;
- repeated full raises and minimum increment updates;
- short all-in below minimum;
- cumulative short all-ins do not reopen raising;
- short calls and correct payable amount;
- automatic all-in board/showdown;
- fold before board does not reveal board;
- pair/rank/tie hand ordering;
- main/side pots, split pots, odd-chip order;
- explicit uncalled refund is not a win;
- chip conservation over many seeded random hands;
- duplicate cards and negative stacks never occur;
- malformed actions and out-of-turn play fail loudly;
- old valid `leduc-gui/2` records load;
- malformed source lines are skipped and reported without source modification;
- concurrent/simulation output contains one complete JSON object per line.

### 14.3 Player and simulation tests

- Human, heuristic, tree, and scripted players use the same session loop.
- A player observation contains no opponent hole cards or future board.
- Mutating an observation cannot mutate engine history.
- Human queue cancellation does not leave a blocked worker.
- Heuristic style and actions are reproducible under injected RNG.
- Tree artifact absence and wrong variant are loud errors.
- For `X` spots and `N` players, exactly `X×N` records complete.
- Stacks are distinct integers in 20–100.
- Every policy receives every base-seat stack/card/position exactly once per spot.
- Board and private cards are fixed across rotations.
- Output and results are identical with 1, 2, and 10 workers for the same run seed.
- Simulations never write to root `games.jsonl`.
- Failures cannot be silently omitted.

### 14.4 Tree tests

- Every feature row is pre-action and has no future board/outcome leakage.
- Training and inference produce identical feature dictionaries for the same state.
- Initially three-handed records never enter heads-up training.
- All categorical values have consistent types.
- History tokens preserve actor/action/street/all-in/ratio correctly.
- Five ratio boundaries and separate all-in flags are exact.
- All-in for 20% and 120% are different targets.
- Rare merging never crosses all-in state.
- Hand-disjoint splits contain no shared game IDs.
- Preprocessing, size merges, and representatives are fold-local.
- Deterministic inference returns legal actions and legal targets.
- Missing/incompatible artifacts fail clearly.
- Reports contain every required metric and provenance field.
- Compact-versus-original selection honors accuracy and one-standard-error rules.

### 14.5 Range information and probability tests

- No automatic hand enters memory on startup, completion, or history opening.
- Only a completed explicit import changes personal memory.
- Duplicate imports are idempotent.
- Three-handed imports are rejected.
- Observer card persists; unrevealed target card does not.
- Folded and uncontested target cards never appear anywhere in observer JSON.
- Showdown target card becomes a hard label.
- Current unapproved live hand cannot alter personal counts or blend weights.
- Predictor directories cannot read each other's memory.
- Empty models produce declared priors/unavailable, never degenerate certainty.
- Every action/size distribution is normalized after legal masking.
- Every displayed range sums to 1 within tolerance.
- Impossible blockers have zero mass.
- Preflop prediction does not depend on eventual board.
- Suit permutations leave rank-only behavior unchanged.
- A full sequence preserves the effect of a preflop 3-bet on postflop range.
- Fold actions affect both inference and training.
- Explanations report actual before/after evidence and never unsupported certainty.

### 14.6 Non-showdown bias and adaptation tests

Build small synthetic datasets with known behavior:

1. Many hidden Jack folds and only a few shown failed Jack bluffs.
2. Genuine showdown anchors for each rank.
3. A player whose action frequencies change between old and recent hands.

Assert that:

- hidden fold hands change fitted counts compared with excluding them;
- no hidden hand contributes a hard rank label;
- responsibilities for each hand sum to 1;
- each soft action contribution sums to 1 across ranks before recency weighting;
- revealed hands contribute a hard count of 1;
- Jack is not learned as showdown-bluff-only merely because only bluffs were shown;
- EM likelihood does not decrease and convergence is reported;
- insufficiently identified situations retain uncertainty instead of fabricated confidence;
- expert selection uses public marginal likelihood, not hidden Kuba cards;
- blend weights exactly match the 10/5/25 table;
- personal weight starts on hand 11;
- recency weights match the 30-hand half-life;
- recent behavior has more influence than contradictory old behavior;
- import order does not change the fitted model;
- raw hand count, not effective recent count, drives blend stage.

These are behavioral/statistical sanity checks with broad tolerances where appropriate, not brittle assertions of arbitrary EM point estimates.

### 14.7 GUI tests with pytest-qt

All run with `QT_QPA_PLATFORM=offscreen` and never show a desktop window:

- two- and three-player startup;
- compact table/right-panel layout exists and action controls fit;
- legal buttons enable/disable by turn;
- human queue actions advance exactly once;
- bot completion does not block the Qt event loop;
- call text uses actual short-call amount;
- new hand carries stacks and restart resets them;
- live completion reveals only legitimate cards;
- explicit add button enables only for eligible completed hands;
- duplicate add becomes idempotent status;
- full history and predictor browser show different information views;
- predictor browser has no hidden target card;
- range bars and short explanations update after target actions;
- three-player range UI does not fabricate predictions;
- closing cancels pending work cleanly.

### 14.8 Required completion check

Before every implementation handover:

```bash
QT_QPA_PLATFORM=offscreen python -m pytest -q
```

Additionally run relevant CLI smoke commands against temporary copies/artifacts. A test run that does not collect tests, has unexpected skips, or fails is not a passing handover. Never declare completion from code inspection alone.

---

## 15. Lifetime extension contracts

The first release is intentionally heads-up for ML. The following boundaries allow later work without weakening current correctness.

### 15.1 Full three-player support

Engine, generic players, records, GUI, and simulation already support three players in the fresh release. Extending ML requires explicit new models, not relaxed validators.

Three-player tree work:

- train separate initially-three-handed artifacts;
- never mix decisions into heads-up artifacts after a fold;
- keep `num_active`, relative opponent positions/stacks, and multiway aggression features;
- define opponent slots in a stable relative order;
- use hand-disjoint evaluation and fresh metrics;
- never silently fall back to a heads-up tree.

Three-player range work is a joint multiway problem:

- maintain physically legal joint hole-card assignments without replacement;
- track a separate behavioral model for each named opponent;
- represent first/middle/last positions and multiple aggressors;
- condition on all public actors;
- handle folded players, all-ins, side pots, and partial showdown reveals;
- normalize over joint assignments before deriving each player's marginal range;
- do not treat two independent heads-up posteriors as a valid joint model.

The six-card deck is small enough for exact assignment enumeration. The current heads-up context builder may share primitives, but multiway contexts receive a new schema version and their own tests.

Observer memory schema must be extended deliberately with all participants and reveal masks. Existing heads-up records remain readable. No migration may invent previously hidden cards.

### 15.2 Future action predictor under an assumed range

The range model's internal `P(action | rank,context)` is not yet the future user-facing action predictor. A later `ActionPredictor` is a separate application service.

Its conceptual input is:

```text
current observer/public decision state
+ explicit assumed opponent range supplied by the caller
+ selected opponent model/memory
```

Its output is a normalized forecast over:

- fold/check/call/bet/raise as legally applicable;
- all-in flag;
- five ratio size buckets;
- uncertainty and evidence support.

It must be possible to supply:

- the current learned range;
- a manually assumed range for experiments;
- a point range for a known/test card;
- a future multiway joint range.

The action predictor must not silently replace the supplied range with its own favorite model. It must not read server-hidden cards. It receives its own explicitly approved memory and metrics when its learning behavior requires them.

Recommended future storage keeps range and action artifacts distinguishable within the selected predictor rather than overloading range count files. The exact action schema is deferred until its training objective is discussed and specified as thoroughly as this document specifies range learning.

### 15.3 Future exploitative decision-making player

An exploitative player is another `Player` implementation, not a modification of `HumanPlayer`, `TreePlayer`, or the engine.

Its conceptual dependencies are:

- own legitimate decision view;
- legal actions from the engine;
- opponent range posterior;
- action predictor under an explicitly supplied range;
- a small transition/evaluator component for candidate actions;
- an explicit expected-value objective and risk/abstraction configuration.

For each legal candidate action, it may estimate:

```text
P(opponent responses | current assumed range, public state)
→ resulting public states and updated ranges
→ showdown/fold outcomes
→ expected net chips
```

It chooses only legal actions and never receives opposing hidden cards or the future deck. Simulation evaluation must use the same fair-rotation protocol as other players.

Keep these concerns separate:

- range predictor estimates cards;
- action predictor estimates responses under a supplied range;
- exploit player values and chooses actions;
- engine alone determines legality and settlement.

Do not hard-code exploitation logic into the range model just because they share action-likelihood tables.

### 15.4 Versioning future research

Every new model family records:

- input-view schema;
- feature specification;
- information permissions;
- training source and hash;
- target definition;
- validation split;
- complete metrics;
- artifact and code versions.

A later model cannot claim improvement using a different information advantage or an incompatible test population without explicitly labelling that difference.

---

## 16. Cross-system invariants

These statements should remain true for the project's lifetime:

1. The engine is the sole authority on legality, cards, contributions, and settlement.
2. A player sees its own card and public state, never server-hidden opponents.
3. A personal range model receives only explicitly imported observer records.
4. Foundation and personal information permissions are never conflated.
5. Unrevealed cards are latent, never invented labels.
6. Every action, size, and range distribution is normalized over legal possibilities.
7. All-in and pot-ratio size are separate, preserved attributes.
8. Every live range is a function of the complete observed prefix, not just the last action.
9. The current unapproved hand never trains the model predicting it.
10. Root `games.jsonl` remains clean human/server history; simulations go elsewhere.
11. Feature and context construction is shared by training and inference.
12. No model silently switches table size, foundation, predictor identity, or artifact version.
13. Every stochastic experiment is reproducible independently of worker scheduling.
14. Metrics distinguish all-hand public behavior from showdown-only rank truth.
15. Explanations derive from actual evidence and disclose limited support.
16. Future action/exploit models consume explicit ranges rather than hidden information.
17. Every change is accompanied by effective tests and a complete offscreen test run before handover.

---

## 17. Glossary

- **Server record:** objective complete hand history, including all dealt cards.
- **Observer record:** one predictor owner's legitimate view of a completed hand.
- **Foundation:** immutable population, Dominik, and heuristic models trained with server rank labels.
- **Personal model:** recency-weighted statistics for one target nickname in one predictor directory.
- **Archetype:** selected Dominik or heuristic foundation expert.
- **Base spot:** one fixed stack/card/position arrangement used for all policy rotations.
- **Rotation:** one assignment of policies to the fixed seats of a base spot.
- **Range:** normalized probabilities over physically possible target hole cards, aggregated to J/Q/K for display.
- **Latent rank:** a target rank not publicly revealed and therefore unknown to personal learning.
- **Backoff:** shrinkage from a sparse exact context toward broader action/size frequencies.
- **Pre-action row:** features computed before the current logged action is applied.
- **Public-hand NLL:** negative log marginal likelihood of observed public behavior without using a hidden target rank.
- **Prequential evaluation:** predict a hand before adding it to learning memory.
- **Refund:** uncalled contribution returned without constituting a pot win.

This architecture is complete for the fresh release. Implementation details that would change these contracts require updating this document and the canonical model specification together.

