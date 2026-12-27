# Leduc · build and run

## Linux and Windows

Start in the directory containing Makefile. One Tauri executable handles the table, simulations, training and evaluation. The packaged directory includes the models, approved memories, recorded hands, tree archives and research inputs. Keep it writable. **The ZIP contains private game data.**

### Build on Linux

On EndeavourOS or Arch with a current system, install the build tools once. Skip packages you already have. The registry must be reachable for the first build.

```bash
cd /home/lesnik/coding/URZ/inzynierka_research/leduc2or3player/rust_version
sudo pacman -S --needed base-devel rustup webkit2gtk-4.1 libayatana-appindicator librsvg openssl libarchive nodejs
rustup default stable
rustup component add rustfmt
make linux
cd bin/linux
./leduc gui --nickname Dominik --predictor Dominik --bots almm --bot-names ALMM --almm-predictor ALMM
```

The Linux ZIP relies on the host's GTK 3 and WebKitGTK 4.1 libraries. For wider Linux distribution, build on the oldest supported system and use the optional AppImage target below. The normal executable and AppImage both embed the UI.

To cross-compile Windows x64 on Linux, run these additional commands from the source root. The first cargo-xwin build downloads Microsoft's SDK and runtime components. Review the Microsoft licence before proceeding.

```bash
sudo pacman -S --needed clang llvm lld
rustup target add x86_64-pc-windows-msvc
export CARGO_HOME="$PWD/target/cargo"
export PATH="$CARGO_HOME/bin:$PATH"
cargo install --locked cargo-xwin
make windows
```

Once set up, **make bundles** runs the tests and builds both systems. **make linux** and **make windows** each build one. The Makefile defaults to project-local Cargo and xwin caches under target. Deleting that folder requires fetching the packages again. No separate Tauri CLI is needed for either normal ZIP.

| Target | Extracted program | ZIP |
|---|---|---|
| make linux | bin/linux/leduc | bin/linux.zip |
| make windows | bin/windows/leduc.exe | bin/windows.zip |

The ZIP is a fresh snapshot of the source data. Rebuilding updates the program in the extracted bin directory while leaving existing local game logs and models in place. Play in a consistent working directory. With an explicit command from the project root the program uses that root's data. With no arguments the packaged program opens its own adjacent data. When launched inside an extracted bundle it uses that bundle's separate copy. Back up your active directory before moving, replacing or distributing it. Avoid running two copies with the same predictor.

### Run or build on Windows

Extract the complete windows folder. Open PowerShell in that folder. WebView2 Runtime must be installed. It is normally included on Windows 11.

```powershell
.\leduc.exe gui --nickname Dominik --predictor Dominik --bots almm --bot-names ALMM --almm-predictor ALMM
.\leduc.exe simulate --players 2 --bots almm,tree:DominikOctober --names ALMM,Tree --spots 10 --seed 73129 --run-id windows-test
```

For a native Windows build, install Rust stable MSVC, Visual Studio Build Tools with Desktop development with C++, the Windows SDK, Node.js and WebView2. In the source root, run the following from a Developer PowerShell prompt.

```powershell
cargo test --locked
if ($LASTEXITCODE) { exit 1 }
node tests/ui.mjs
if ($LASTEXITCODE) { exit 1 }
cargo build --release --manifest-path desktop/Cargo.toml
if ($LASTEXITCODE) { exit 1 }
.\desktop\target\release\leduc.exe gui --bots almm --bot-names ALMM --predictor Dominik --almm-predictor ALMM
```

See the [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/), [Windows cross-build notes](https://v2.tauri.app/distribute/windows-installer/) and [AppImage requirements](https://v2.tauri.app/distribute/appimage/). For an optional Linux AppImage, install the version 2 Tauri CLI with `cargo install tauri-cli --version '^2' --locked` and run `make appimage`. This replaces the Linux launcher in bin/linux and builds a new ZIP. AppImage tooling may download extra dependencies.

### Test and develop

Run `make test` from the source root. The build stops on failed formatting checks, Rust tests, JS syntax or explorer tests. Run `make cli` for the headless development binary at target/release/leduc. It uses the same library as the packaged program. No player needs a separate executable. The headless development binary does not open a window.

The remaining examples use a terminal inside the extracted Linux directory. On Windows replace `./leduc` with `.\leduc.exe`. Run each experiment with a fresh output name. Relative paths refer to the current data directory.

## Play

```bash
./leduc gui
./leduc gui --bots almm --bot-names ALMM --nickname Dominik --predictor Dominik --almm-predictor ALMM
./leduc gui --bots tree:DominikOctober --bot-names Tree --predictor Dominik --stacks 100,100
./leduc gui --players 3 --bots heuristic,heuristic --bot-names Kuba,Ola --stacks 100,100,100
```

No arguments opens a heuristic match. Use --seed for repeatable deals and --log for a separate JSONL history. ALMM uses the calibrated October V4 foundation by default. Omit --almm-predictor for population-only search. Specify --foundation with a directory to use another V4 model. A different foundation needs a fresh predictor ID or a replay. Named tree policies resolve to TREE_MODELS/NAME/heads_up/model.json.

Each participant antes one. Each holds a single card from two J, two Q and two K. A pair with the public card beats high card. The dealer acts last. Minimum opening amounts are 2 before and 4 after the board. The amount control is a street total. Min, Pot and All-in set that target. Confirm with Bet or Raise to. A short all-in cannot reopen a closed raise. New hand carries stacks and moves the button. Restart restores the starting stacks.

With two players, reveal predictions to see the opponent range, current active expert weights, evidence and before/after changes. The full range forecast opens automatically. Hover or focus J, Q, K or Full range to switch the forecast. Each line highlights the most likely response. Previews cover legal increments through 250% of pot. The betting controls still allow larger bets. Expert weights update with public evidence. At showdown, the top line reveals the card and the expert table retains its pre-reveal estimates. Increasing a bet by 33 into 22 is a 150% size. A call of 33 for a final pot of 88 requires 37.5% equity. These are different model inputs.

History exposes both private cards for completed hands. Filter by ID, nickname and minimum pot, then step or autoplay. ALMM decisions opens the archived tree. Each row gives the actor, move, next node, conditional chance, two EVs, pot, rank distribution and descendant count. Select a row to inspect the board, stacks and range changes. Click to collapse or expand. Arrow keys move between rows or into a branch. Parent and Root return to earlier nodes. A star marks the maximizing choice. A dot marks the recorded prefix while it matches the represented sizes. A ceiling symbol indicates a pruned upper bound. An archived decision never changes when memory grows.

## Predictor memory

--predictor selects the human observer. Add to predictor explicitly approves a finished hand. The next hand uses the update. Predictor memory shows summary and individual redacted records. --almm-predictor selects a different memory that learns automatically when a hand completes. ALMM and Dominik are the original live IDs. Never use them for simulated training. The original ALMM snapshot starts with 67 hands. The separate Dominik memory starts empty.

The observer log is authoritative. A fold keeps the target card hidden. A spectator knows neither card until showdown. Duplicate observations are skipped. Replay creates a new memory from a source log. A spectator import learns both directions.

```bash
./leduc replay-range --source ALMM --predictor Replay01
./leduc observe-range --log games.jsonl --hands 50 --predictor Spectator01
./leduc analyze-human --log games.jsonl --name Dominik --before 2026-11-01
```

Human results include grouped payoff statistics against heuristic bots. --after includes its boundary and --before excludes it. Use UTC ISO dates matching the stored logs.

## Fit models

The included DominikOctober tree preserves the exported original action and size leaves. New training uses native CART with a smaller feature set and hand-grouped validation. It will not reproduce a scikit-learn grid search. --quick reduces the search. Read action_tree.txt and sizing_tree.txt for the fitted rules. metrics.json includes hand counts, cross-validated accuracy, natural-log loss and a confusion matrix indexed by true label then predicted label. The same folds select the hyperparameters, so the scores can be optimistic. A dataset with fewer than two distinct hands has no validation score. --kind heuristic pools heuristic opponents under the supplied output name. Use --output to override the default new directory.

```bash
./leduc train-tree --name Dominik --log games.jsonl --before 2026-11-01 --quick
./leduc train-tree --name HeuristicFit --kind heuristic --log games.jsonl
./leduc train-foundation --log games.jsonl --month 2026-10 --version OctoberPlain
```

For the calibrated rebuild, keep the four original simulation sources. Calibration affects population forecasts only. The regression test compares every cell against the bundled reference.

```bash
./leduc train-foundation --log games.jsonl --month 2026-10 --version OctoberRebuild --calibration-log SIMULATIONS/october-cal-DominikOctober-91262/games.jsonl --calibration-log SIMULATIONS/october-cal-HeuristicBot-91262/games.jsonl --calibration-log SIMULATIONS/october-short-stack.jsonl --calibration-log SIMULATIONS/october-open-bets.jsonl
./leduc replay-range --source ALMM --predictor ALMMRebuilt --foundation PREDICTORS_MEMORY/_foundations/OctoberRebuild
```

## Simulate

```bash
./leduc simulate --players 2 --bots almm,tree:DominikOctober --names ALMM,Tree --spots 100 --threads 4 --seed 73129 --run-id october-zero
./leduc simulate --players 2 --bots almm,heuristic --names ALMM,H --spots 100 --seed 73129 --train-hands 50 --run-id trained
./leduc simulate --players 2 --bots almm,heuristic --names ALMM,H --spots 100 --seed 73129 --probe-hands 50 --run-id probed
./leduc simulate --players 3 --bots heuristic,heuristic,heuristic --names A,B,C --spots 100 --seed 42 --run-id three
```

Every spot fixes stacks, physical cards and dealer. Rotate each policy through every seat. A hundred two-seat spots give 200 hands. Confidence intervals resample complete spots. --train-hands uses separate observations. --probe-hands replaces the population model for this run with probe evidence. These switches are mutually exclusive. Neither writes to live memory. Output includes config.json, deals.json, games.jsonl, results.json and summary.txt in SIMULATIONS/RUN_ID or --output-dir. To repeat a schedule pass --deals SIMULATIONS/RUN_ID/deals.json and the original seed, spot count and policies with a new run ID. For a cross-language comparison pass --deals with the fixed JSON array and matching spot count. See AGENTS/DOCUMENTATION/comparison.md.

## Measure prediction error

```bash
./leduc evaluate-actions --target DominikTree --tree DominikOctober --train-hands 50 --hands 100 --seed 42
./leduc evaluate-actions --target HeuristicBot --hands 100 --seed 42
./leduc evaluate-range --target-bot tree:DominikOctober --target-name Tree --observer-bot heuristic --observer-name H --hands 100 --predictor Eval01 --seed 42 --log-every 10
./leduc evaluate-range --target-bot tree:DominikOctober --target-name Tree --observer-bot heuristic --observer-name H --hands 100 --predictor Eval01 --seed 43 --no-learn
```

Action evaluation freezes memory after training and reports actual-rank, inferred-range, uniform and passive baselines. Range evaluation scores before learning. Error equals one minus the probability assigned to the true rank. The blocker-only baseline uses visible cards. Inspect predictions.csv, prediction_error.svg and summary.json. Use an unseen seed when resuming. Without a named predictor, learning stays in the evaluation output. --no-learn leaves persistent memory alone.
