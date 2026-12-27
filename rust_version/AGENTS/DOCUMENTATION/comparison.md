# Python and Rust comparison · 27 December 2026

## Historical bluff

Hand 87097bc1-9090-4d4b-95ef-345db94cbf1c. ALMM held Q♠, opened 3, faced a raise to 10 and called. The board was J♥. Both stacks were 89 and pot was 22. Dominik held K♥. Only the scorer knows the human card before showdown. Each replay uses the same public prefix and its own snapshot of the first n approved hands.

| Metric | Python 40 | Rust 40 | Python 41 | Rust 41 | Python 67 | Rust 67 |
|---|---:|---:|---:|---:|---:|---:|
| P(K), % | 87.341 | 87.341 | 87.474 | 87.474 | 88.450 | 88.450 |
| P(call 33 given K), % | 24.7991 | 24.7991 | 39.1527 | 39.1527 | 45.1297 | 45.1297 |
| EV of 33 | +4.87325 | +4.87325 | −0.89118 | −0.89118 | −3.81051 | −3.81051 |
| Best bet | 33 | 33 | 10 | 10 | 5 | 5 |
| Best EV | +4.87325 | +4.87325 | +3.08524 | +3.08524 | +1.80485 | +1.80485 |

The archived original decision and its historical reconstruction agreed. The other checkpoints are counterfactual replays. The test disables pruning to obtain completed values for the rejected bluff. These numbers measure the model's estimates, not empirical call frequencies.

## Frozen simulation

Python generated five spots with seed 42. tests/deals.json preserves physical cards, stacks and dealer. Both implementations played both seat assignments against the identical fitted DominikOctober policy with population-only V4. The Python simulation command used one worker. Rust used the packaged Linux release executable with one worker and --deals. No decision trees were recorded. Every run matched all 54 action types, players, amounts and all-in flags. Repeating a fixed schedule measures timing variability. It does not create more independent observations.

| Spot | ALMM in seat 0, both engines | ALMM in seat 1, both engines | Combined |
|---|---:|---:|---:|
| 1 | +1 | −11 | −10 |
| 2 | +32 | −3 | +29 |
| 3 | +20 | −3 | +17 |
| 4 | 0 | 0 | 0 |
| 5 | 0 | 0 | 0 |
| Total | +53 | −17 | +36 |

Both versions returned +3.6 chips per hand for ALMM and −3.6 for Tree. Five spots cannot establish playing strength. Equal seed values alone do not reproduce the same deals across the two random generators.

## Linux release timing

Three runs per implementation on the same host, alternating execution order. Each simulation used ten hands and 26 timed ALMM searches. Search times are pooled over 78 decisions per language. The search timers exclude belief reconstruction, startup, GUI work and logging. Command times include loading, computation and writing fresh outputs.

| Metric | Python | Rust | Python / Rust |
|---|---:|---:|---:|
| Mean search | 90.43 ms | 4.18 ms | 21.6× |
| Median search | 85.74 ms | 4.02 ms | 21.3× |
| Median ten-hand simulation | 3685.08 ms | 176.39 ms | 20.9× |
| Median calibrated October rebuild | 2344.46 ms | 490.14 ms | 4.8× |
| Median 67-hand observer replay | 366.80 ms | 72.90 ms | 5.0× |

Raw command durations in milliseconds follow in run order.

| Command | Python | Rust |
|---|---|---|
| simulate | 4675.76, 3685.08, 3618.13 | 183.64, 176.39, 171.79 |
| train-foundation | 2344.46, 2393.05, 2298.71 | 506.76, 490.14, 477.45 |
| replay-range | 381.26, 366.80, 351.18 | 137.64, 72.90, 66.96 |

Whole-command timing compares user workflows. Python also generates additional diagnostic metrics, compresses the foundation and maintains an SQLite cache for replay. Rust uses JSON and reconstructs memory from the observer log. Python generated the deals during simulation while Rust read them from disk. These ratios depend on the machine, search positions and storage formats. They do not measure GUI latency or isolated Bayesian inference speed.

## Training checks

| October 2026 | Python archive | Rust rebuild |
|---|---:|---:|
| Eligible hands | 180 | 180 |
| Population decisions | 688 | 688 |
| Dominik decisions | 321 | 321 |
| Heuristic decisions | 355 | 355 |
| Calibration hands | 7,040 | 7,040 |
| Calibration observations | 10,328 | 10,328 |

The automated tests compare all model and calibration count cells, excluding metadata. The 67-hand Dominik replay gave personal weight 53.6082% and Dominik archetype NLL 4.142283 in both versions. A separate Rust-only 1,500-spot heuristic run produced 4,500 three-seat hands with zero chip-conservation failures.

From the source root, run make test for the frozen numerical checks. After make linux, run the following in a fresh output directory. In an extracted bundle use ./leduc with --deals AGENTS/DOCUMENTATION/deals.json.

```sh
bin/linux/leduc simulate --players 2 --names ALMM,Tree --bots almm,tree:DominikOctober --spots 5 --seed 42 --deals tests/deals.json --threads 1 --output-dir target/matched-42
```
