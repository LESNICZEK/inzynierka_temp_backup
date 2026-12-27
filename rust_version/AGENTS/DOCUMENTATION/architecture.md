# Leduc research architecture

The project root is the directory containing Cargo.toml, Makefile, AGENTS and games.jsonl. All paths here are relative to that directory. The packaged application also works in a writable extracted directory. The runtime has no source or interpreter dependency on the sibling implementation.

## Entry points

- desktop/src/main.rs builds the Tauri 2 application. It routes command-line work to the library before initializing a window. With no arguments or with gui, it creates exactly one table and forwards messages on a blocking worker, serialized by a mutex. The webview has one application command, dispatch. No shell or filesystem plug-in is required.
- src/main.rs is a headless development entry point for the same library. Only the desktop executable goes into the ZIP. src/cli.rs handles arguments, records and output creation.
- ui/index.html, style.css and app.js implement the table, forecasting, history, memory and replay. explorer.js materializes expanded branches, keeps parent references and shows root and step EVs. The compiled application embeds the UI assets. It uses no HTTP server or Node runtime.
- src/gui.rs owns the live hand, player snapshots, archive and approval boundaries. History is an explicitly omniscient view of completed hands. New game IDs are independent of policy RNG. Rust decompresses legacy gzip archives and saves new traces as compressed JSON before predictor updates.

## State, transition and objective

The primary references are the [2022 paper](https://doi.org/10.3390/app122412766) and the original parallel-machine implementation at the paths in ../context_prompt.txt. F_Generate_Traject.m alternates decision selection and F_Next_State.m until a goal or inadmissible state. The scheduling example updates index, time and proper state. Our poker adaptation uses a stochastic decision tree, Bayesian opponent inference and unit time per action or public-card event. These poker rules and approximations are project choices. We do not implement every learning mechanism in the scheduling paper.

src/game.rs owns public betting state. Game::apply accepts fold (-1), check or call (0) or an integer street total. It validates actor permissions, full raises and short all-ins before payment. Only a full raise reopens raising. Phase::Board defers the reveal. Phase::Fold and Phase::Showdown terminate play. Settlement splits contributions into layers, including refunds and clockwise odd chips. Only src/session.rs owns the actual deal. Hand passes a policy its own rank and the public game. Simulation and GUI share Hand::run. Human play pauses it at seat zero. The turn resumes after a validated action.

src/almm.rs implements the heads-up research policy. Search::decide rebuilds an initial belief from public evidence and starts a fresh search at zero. An action or observed outcome determines a single next state. Transition failure rejects the branch. Even a losing completed hand belongs to the goal set. Utility is final stack. The visible root EV subtracts the starting stack of that decision. Step EV subtracts the parent node's remaining stack. For heads-up showdowns a win or loss transfers the smaller total contribution. Ties leave both initial stacks unchanged.

The joint belief has one row per expert and one column per J/Q/K. MAX optimizes once for the whole observable state. Each opponent action multiplies the joint mass by its likelihood. The child receives the normalized joint mass. A board of rank r given own h and opposing k has probability (2 − [r=h] − [r=k])/4. Zero-mass outcomes disappear. No board branch is discarded for speed. The evaluator never sees the actual opponent card or undealt board.

Root bet increments use nearby legal integers plus 20, 30, 50, 75, 100, 150, 200 and 250 percent of pot. Effective totals at least 90 percent of the limit round to the limit. The limit itself is excluded at 350 percent or more of pot. Depths 2–3 use pot and deeper searches use two thirds. First opponent responses retain small sets of integer representatives. Deeper ordinary sizes share a representative, with distinct shove mass. Merging sums joint mass before conditioning. Real actions remain literal.

Search approximates by representative sizes and a combined discarded probability budget of 0.0005 × 4^(step−1), capped at 0.01. Remaining mass is normalized. Upper-bound pruning is a separate optimization. If partial expectation plus remaining probability times maximum attainable stack falls below the best completed alternative, the tree records a bound. Small-stack tests use exact=true and prune=false for exhaustive evaluation. Never read a bound as a completed EV.

## Bayesian V4

src/model.rs builds likelihood keys compatible with leduc-range/4. Training and inference share every key. Model files contain population, Dominik and heuristic counts. Only population uses calibration.json. Alpha is 8 and postflop uniform mixing is 2 percent. A size is the increase above the previous table price divided by the pre-action pot. Cuts are 20, 40, 70, 110 and 200 percent, with a separate all-in bit. Tree policies retain five categories. Calls remain calls even when all-in.

Payable is the smaller of nominal call and stack. Required equity is payable / (pot − nominal call + 2 × payable). V4 bins positive prices by inclusive 5-point bands, then 10-point bands. Postflop facing a wager, levels 0–5 retain board and rank, 6–7 retain price but pool hand strength, 8–9 broaden price, and 10–12 omit it. Sparse corrections fade as 8/(8+support). See Context::new and Expert::dist.

src/memory.rs stores redacted leduc-observer/1 JSONL. It rebuilds counts in order on load. The log is authoritative. Config binds the foundation and stats.json summarizes imports. The old SQLite cache is unnecessary. The deduplication key is game ID plus target seat. Imports lock the log and reject a stale file length. Spectators know neither private card at a fold. A participant may use their own card. Only a revealed target contributes a hard label.

Recency half-life is 150 hands. Showdowns have weight 1, hidden targets 0.4. Choose the archetype minimizing recency-weighted public negative log likelihood. The personal model adds evidence to that archetype. For n hands and x=max(n−15,0), personal weight is x/(x+45), archetype is (1−personal)n/(n+10), population takes the remainder. These are starting weights. Joint conditioning changes the posterior. Archive the finished tree before ALMM learns. A manual human import first affects the next hand.

## Experiments and extension

src/tree.rs evaluates the exported DominikOctober splits and probability leaves without Python. New trees use a smaller native CART implementation, validation grouped by hand, separate action and sizing models, and median size representatives. The search grid, diagnostics and random generator differ from the historical trainer. Never overwrite the original policy with a refit. src/training.rs handles training, spectator imports, replay and human summaries.

src/simulation.rs rotates policies over identical deals and aggregates per spot before bootstrapping. Each worker has a bounded queue. The writer streams results in deal order and keeps per-spot scores for the bootstrap. Thread order does not change policy seeds or output order. Saved deals.json files preserve the full physical deal, including a board that might never be exposed in play. Keep them out of policy inputs. src/evaluation.rs scores frozen actions or scores a hand before updating range memory. Only evaluation scoring uses server truth. Full research comparisons require identical deals, training evidence, calibration and policy artifacts.

Two and three seats share betting, side pots, session control and heuristic play. Restrict ALMM, imitation and Bayesian work to heads-up. A three-seat extension needs joint card removal for both opponents, seat-aware observations and expected layer settlement. Reusing independent heads-up ranges or the two-player smaller-contribution shortcut would be incorrect.

## Tests

Run make test. tests/engine.rs covers card removal, exact pruning, refunds, short raises, replay, privacy and settlement across 120 deals. tests/parity.rs uses fixed observer data and matched policy rotations. tests/workflows.rs rebuilds real calibration counts and checks CLI isolation. tests/gui.rs exercises the Rust bridge in process. tests/ui.mjs checks bindings and tree interaction on a small DOM test double. A real desktop launch is a separate check.
