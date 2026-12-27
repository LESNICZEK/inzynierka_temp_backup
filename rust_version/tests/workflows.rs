use leduc::json::Fields;
use leduc::{
    DEFAULT,
    json::{J, parse},
    session::stamp,
};
use std::{fs, path::Path, process::Command};
fn run(dir: &Path, args: &[&str]) -> J {
    let out = Command::new(env!("CARGO_BIN_EXE_leduc"))
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{:?} {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    parse(&String::from_utf8(out.stdout).unwrap()).unwrap()
}
#[test]
fn october_rebuild_matches_every_count() {
    let root = std::env::current_dir().unwrap();
    let temp = root.join(format!("target/counts-{}", stamp()));
    let out = temp.to_str().unwrap();
    let stats = run(
        &root,
        &[
            "train-foundation",
            "--output",
            out,
            "--log",
            "games.jsonl",
            "--month",
            "2026-10",
            "--calibration-log",
            "SIMULATIONS/october-cal-DominikOctober-91262/games.jsonl",
            "--calibration-log",
            "SIMULATIONS/october-cal-HeuristicBot-91262/games.jsonl",
            "--calibration-log",
            "SIMULATIONS/october-short-stack.jsonl",
            "--calibration-log",
            "SIMULATIONS/october-open-bets.jsonl",
        ],
    );
    assert_eq!(stats["hands"].u(), 180);
    assert_eq!(stats["invalid_replay"].u(), 0);
    for (file, key) in [("model.json", "models"), ("calibration.json", "counts")] {
        let reference = J::read(Path::new(DEFAULT).join(file)).unwrap();
        let migrated = J::read(temp.join(file)).unwrap();
        assert!(reference[key] == migrated[key], "Mismatch in {file}")
    }
    fs::remove_dir_all(temp).unwrap()
}
#[test]
fn memory_and_simulation_stay_isolated() {
    let root = std::env::current_dir().unwrap();
    let temp = root.join(format!("target/training-{}", stamp()));
    fs::create_dir_all(&temp).unwrap();
    let foundation = root.join(DEFAULT);
    let f = foundation.to_str().unwrap();
    let log = root.join("games.jsonl");
    let log = log.to_str().unwrap();
    let observe = [
        "observe-range",
        "--foundation",
        f,
        "--predictor",
        "Watch",
        "--log",
        log,
        "--hands",
        "6",
    ];
    let watched = run(&temp, &observe);
    assert_eq!(watched["added"].i(), 12);
    assert_eq!(run(&temp, &observe)["added"].i(), 0);
    let replay = run(
        &temp,
        &[
            "replay-range",
            "--source",
            "Watch",
            "--predictor",
            "Fresh",
            "--foundation",
            f,
        ],
    );
    assert_eq!(replay["memory"], watched["memory"]);
    let trained = run(
        &temp,
        &[
            "train-tree",
            "--quick",
            "--name",
            "Dominik",
            "--log",
            log,
            "--before",
            "2026-11-01",
        ],
    );
    for label in ["action", "sizing"] {
        let metrics = &trained[label];
        let count: usize = metrics["confusion"]
            .pairs()
            .flat_map(|(_, m)| m.pairs())
            .map(|(_, n)| n.u())
            .sum();
        assert_eq!(count, metrics["rows"].u());
        assert!(metrics["hands"].u() > 1 && metrics["accuracy"].n() > 0.);
        assert!(
            temp.join(format!("TREE_MODELS/Dominik/heads_up/{label}_tree.txt"))
                .exists()
        );
    }
    let mut logs = vec![];
    for workers in ["1", "3"] {
        run(
            &temp,
            &[
                "simulate",
                "--spots",
                "4",
                "--seed",
                "51",
                "--players",
                "2",
                "--bots",
                "tree:Dominik,heuristic",
                "--names",
                "A,B",
                "--threads",
                workers,
                "--output-dir",
                workers,
            ],
        );
        logs.push(fs::read_to_string(temp.join(workers).join("games.jsonl")).unwrap())
    }
    assert_eq!(logs[0], logs[1]);
    run(
        &temp,
        &[
            "simulate",
            "--spots",
            "4",
            "--seed",
            "51",
            "--names",
            "A,B",
            "--bots",
            "tree:Dominik,heuristic",
            "--deals",
            "1/deals.json",
            "--output-dir",
            "replayed",
        ],
    );
    assert_eq!(
        logs[0],
        fs::read_to_string(temp.join("replayed/games.jsonl")).unwrap()
    );
    let base = [
        "evaluate-range",
        "--target-bot",
        "tree:Dominik",
        "--target-name",
        "A",
        "--observer-bot",
        "heuristic",
        "--observer-name",
        "B",
        "--foundation",
        f,
        "--hands",
        "6",
        "--predictor",
        "Eval",
    ];
    let evaluate = |opts: &[&str]| run(&temp, &[&base[..], opts].concat());
    let fresh = evaluate(&["--output-dir", "learn"]);
    assert_eq!(fresh["next_target_hands"].i(), 6);
    let path = temp.join("PREDICTORS_MEMORY/Eval/observer_games.jsonl");
    let before = fs::read(&path).unwrap();
    let paused = evaluate(&["--output-dir", "paused", "--seed", "53", "--no-learn"]);
    assert_eq!(paused["next_target_hands"].i(), 6);
    assert_eq!(before, fs::read(path).unwrap());
    fs::remove_dir_all(temp).unwrap()
}
#[test]
fn cli_rejects_mistyped_flags_before_running() {
    for args in [
        "evaluate-range --no-lern",
        "simulate --seed --threads 4",
        "gui --predictor a --predictor b",
    ] {
        assert!(
            leduc::cli::Args(args.split_whitespace().map(str::to_string).collect())
                .validate()
                .is_err()
        )
    }
}
