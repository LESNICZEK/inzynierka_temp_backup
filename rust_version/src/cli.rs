use crate::json::Fields;
use crate::{
    json::{J, parse},
    session::*,
    *,
};
use std::{collections::HashSet, fs};
#[derive(Default)]
pub struct Args(pub Vec<String>);
impl Args {
    pub fn command(&self) -> &str {
        self.0.first().map_or("help", String::as_str)
    }
    pub fn validate(&self) -> Result<()> {
        let options = match self.command() {
            "gui" => {
                "players bots bot-names nickname stacks seed predictor almm-predictor foundation log"
            }
            "simulate" => {
                "players bots names spots seed threads deals foundation run-id output-dir train-hands probe-hands"
            }
            "train-tree" => "log name kind quick output after before month",
            "train-foundation" => "log version output calibration-log after before month",
            "analyze-human" => "log name after before month",
            "observe-range" => "log predictor foundation hands",
            "replay-range" => "source predictor foundation",
            "evaluate-actions" => "target tree train-hands hands seed foundation",
            "evaluate-range" => {
                "target-bot target-name observer-bot observer-name hands seed foundation predictor output-dir log-every no-learn"
            }
            _ => return Ok(()),
        };
        let mut seen = HashSet::new();
        let mut args = self.0.iter().skip(1);
        while let Some(flag) = args.next() {
            if !options
                .split_whitespace()
                .any(|k| Some(k) == flag.strip_prefix("--"))
            {
                return Err(format!(
                    "Unknown {} option {flag}. Available options: {options}",
                    self.command()
                ));
            }
            if !seen.insert(flag) && flag != "--calibration-log" {
                return Err(format!("Repeated {flag}"));
            }
            if !matches!(flag.as_str(), "--quick" | "--no-learn")
                && args
                    .next()
                    .is_none_or(|v| v.is_empty() || v.starts_with("--"))
            {
                return Err(format!("Missing value for {flag}"));
            }
        }
        Ok(())
    }
    pub fn has(&self, k: &str) -> bool {
        self.0.iter().any(|a| a == k)
    }
    pub fn get<'a>(&'a self, k: &str, default: &'a str) -> &'a str {
        self.0
            .windows(2)
            .find(|a| a[0] == k)
            .map_or(default, |a| a[1].as_str())
    }
    pub fn need(&self, k: &str) -> Result<&str> {
        let v = self.get(k, "");
        if v.is_empty() || v.starts_with("--") {
            Err(format!("Missing {k}"))
        } else {
            Ok(v)
        }
    }
    pub fn num(&self, k: &str, default: usize) -> Result<usize> {
        if !self.has(k) {
            return Ok(default);
        }
        self.need(k)?.parse().map_err(|_| format!("Invalid {k}"))
    }
    pub fn seed(&self) -> Result<u64> {
        if self.has("--seed") {
            self.need("--seed")?
                .parse()
                .map_err(|_| "Invalid seed".into())
        } else {
            Ok(42)
        }
    }
    pub fn foundation(&self) -> &str {
        self.get("--foundation", DEFAULT)
            .trim_end_matches(['/', '\\'])
            .trim_start_matches("./")
    }
    pub fn players(&self, human: bool) -> Result<Vec<Policy>> {
        let mut kinds: Vec<_> = self.get("--bots", "heuristic").split(',').collect();
        let mut names: Vec<_> = if human {
            self.get("--bot-names", "Kuba")
        } else {
            self.need("--names")?
        }
        .split(',')
        .collect();
        if human {
            kinds.insert(0, "human");
            names.insert(0, self.get("--nickname", "Dominik"))
        }
        let n = self.num("--players", 2)?;
        if !(2..=3).contains(&n)
            || names.len() != n
            || kinds.len() != n
            || names.iter().any(|v| v.trim().is_empty())
            || names
                .iter()
                .map(|n| n.to_lowercase())
                .collect::<HashSet<_>>()
                .len()
                != n
        {
            return Err("Use two or three distinct player names and one policy per bot".into());
        }
        if kinds[usize::from(human)..]
            .iter()
            .any(|&p| p != "heuristic" && (n != 2 || !(p == "almm" || p.starts_with("tree:"))))
            || kinds.iter().filter(|&&p| p == "almm").count() > 1
        {
            return Err("Only heuristics support three seats. Use at most one ALMM.".into());
        }
        names
            .iter()
            .zip(kinds)
            .map(|(n, k)| Policy::new(n, k))
            .collect()
    }
}
pub fn records(path: &str) -> Result<Vec<J>> {
    Ok(fs::read_to_string(path)
        .map_err(err)?
        .lines()
        .filter_map(|s| parse(s).ok())
        .filter(|r| {
            r["schema"].s() == "leduc-gui/2"
                && !r["result"].null()
                && !r["game_id"].s().is_empty()
                && !r["events"].list().is_empty()
        })
        .collect())
}
pub fn run(a: &Args) -> Result<()> {
    a.validate()?;
    let out = match a.command() {
        "help" | "--help" | "-h" => {
            println!(
                "leduc gui | simulate | train-tree | train-foundation | analyze-human | replay-range | observe-range | evaluate-actions | evaluate-range\nSee TUTORIAL.md for arguments and examples."
            );
            return Ok(());
        }
        "gui" => return Err("Use the desktop build for gui (make linux)".into()),
        "train-foundation" => training::foundation(a)?,
        "train-tree" => training::train_tree(a)?,
        "analyze-human" => training::baseline(a)?,
        "observe-range" | "replay-range" => training::import(a)?,
        "simulate" => simulation::simulate(a)?,
        "evaluate-range" | "evaluate-actions" => evaluation::evaluate(a)?,
        _ => return Err("Unknown command. Run leduc --help".into()),
    };
    println!("{out}");
    Ok(())
}
pub fn create(path: &str) -> Result<()> {
    let p = std::path::Path::new(path);
    if let Some(dir) = p.parent() {
        fs::create_dir_all(dir).map_err(err)?
    }
    fs::create_dir(p).map_err(|e| format!("{path}: {e}"))
}
pub fn save(path: &str, j: &J) -> Result<()> {
    fs::write(path, j.to_string()).map_err(err)
}
pub fn positive(a: &Args, key: &str, default: usize) -> Result<usize> {
    let n = a.num(key, default)?;
    if n == 0 {
        Err(format!("Expected positive {key}"))
    } else {
        Ok(n)
    }
}
