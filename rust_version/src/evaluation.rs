use crate::json::Fields;
use crate::{
    almm::*, cli::*, game::*, json::J, memory::*, model::*, session::*, simulation::*,
    training::mean, *,
};
use std::{collections::BTreeMap, fs};
#[derive(Default)]
struct Score {
    n: usize,
    correct: f64,
    loss: f64,
    prob: f64,
    facing: usize,
    folds: usize,
    fold: f64,
}
impl Score {
    fn add(&mut self, p: &[f64], y: usize, uniform: bool) {
        let probability = p[y];
        self.n += 1;
        self.loss -= probability.max(1e-300).ln();
        self.prob += probability;
        self.correct += if uniform {
            probability
        } else {
            f64::from(
                p.iter()
                    .position(|v| *v == p.iter().copied().fold(0., f64::max))
                    == Some(y),
            )
        };
        if p.len() == 9 && p[0] > 0. {
            self.facing += 1;
            self.fold += p[0];
            self.folds += usize::from(y == 0)
        }
    }
    fn json(&self) -> J {
        let n = self.n.max(1) as f64;
        let mut j = obj!(
            "count" => self.n,
            "accuracy" => self.correct/n,
            "log_loss" => self.loss/n,
            "mean_true_probability" => self.prob/n
        );
        if self.facing > 0 {
            j["facing"] = self.facing.into();
            j["fold_probability"] = (self.fold / self.facing as f64).into();
            j["folds"] = self.folds.into()
        }
        j
    }
}
fn actions(a: &Args, f: &Foundation, seed: u64, n: usize) -> Result<J> {
    let target = a.need("--target")?;
    let tree = a.get("--tree", "DominikOctober");
    let policies = [
        Policy::new("DominikTree", &format!("tree:{tree}"))?,
        Policy::new("HeuristicBot", "heuristic")?,
    ];
    let index = policies
        .iter()
        .position(|p| p.name == target)
        .ok_or("Expected DominikTree or HeuristicBot")?;
    let p = train(
        f,
        &policies[index],
        a.num("--train-hands", 0)?,
        seed.wrapping_add(1),
        tree,
    )?;
    let mut groups: BTreeMap<&str, Score> = BTreeMap::new();
    let mut passive = 0;
    for i in 0..n {
        let r = rotation(
            seed,
            i,
            Deal::spot(seed, i / 2, 2),
            &policies,
            f,
            &Personal::default(),
        )?;
        let seat = (index + i) % 2;
        let k = rank(r["players"][seat]["hole_cards"].s());
        let s = Search::new(
            f,
            &p,
            1 - seat,
            r["players"][1 - seat]["hole_cards"].s(),
            false,
        );
        let g = replay(&r, |g, e| {
            if e.actor != seat {
                return;
            }
            let y = if e.kind >= 3 { 3 + size(e) / 2 } else { e.kind };
            let rows = s.forecast(g, s.infer(g).belief);
            let mut uniform = rows[3].map(|x| f64::from(x > 0.));
            norm(&mut uniform);
            for (key, pred) in [
                ("known_rank", rows[k]),
                ("estimated_range", rows[3]),
                ("uniform_legal", uniform),
                (strength(k, g.board), rows[k]),
            ] {
                groups
                    .entry(key)
                    .or_default()
                    .add(&pred, y, key == "uniform_legal")
            }
            if g.call() > 0 && g.stack[1 - seat] == 0 {
                groups
                    .entry("facing_all_in")
                    .or_default()
                    .add(&rows[k], y, false)
            }
            if y == 1 || y == 2 {
                passive += 1
            }
        })?;
        groups
            .entry("final_rank")
            .or_default()
            .add(&ranks(&s.infer(&g).belief), k, false)
    }
    let decisions = groups.get("estimated_range").map_or(0, |s| s.n);
    let mut result = obj!(
        "target" => target,
        "tree" => tree,
        "training_hands" => p.hands,
        "test_hands" => n,
        "decisions" => decisions,
        "check_call_accuracy" => passive as f64/decisions.max(1)as f64
    );
    for (key, score) in groups {
        if matches!(key, "estimated_range" | "known_rank" | "uniform_legal") {
            result[key] = score.json()
        } else {
            result["groups"][key] = score.json()
        }
    }
    Ok(result)
}
pub fn evaluate(a: &Args) -> Result<J> {
    let seed = a.seed()?;
    let f = load(a.foundation())?;
    let n = positive(a, "--hands", 500)?;
    if a.command() == "evaluate-actions" {
        return actions(a, &f, seed, n);
    }
    let policies = [
        Policy::new(a.need("--target-name")?, a.need("--target-bot")?)?,
        Policy::new(a.need("--observer-name")?, a.need("--observer-bot")?)?,
    ];
    if policies[0].name.eq_ignore_ascii_case(&policies[1].name)
        || policies
            .iter()
            .any(|b| b.kind != "heuristic" && !b.kind.starts_with("tree:"))
    {
        return Err("Use two distinct names and tree or heuristic policies".into());
    }
    let target = &policies[0].name;
    let log_every = positive(a, "--log-every", 10)?;
    let default = format!("SIMULATIONS/range-eval-{seed}");
    let out = a.get("--output-dir", &default);
    let learn = !a.has("--no-learn");
    let id = a.get("--predictor", "");
    if matches!(id.to_ascii_lowercase().as_str(), "almm" | "dominik") && learn {
        return Err("Use a separate simulation predictor, not live player memory".into());
    }
    let mut m = if id.is_empty() {
        Memory::default()
    } else {
        Memory::load(id, a.foundation(), &f)?
    };
    let mut p = m.targets.get(target).cloned().unwrap_or_default();
    let start = p.hands;
    if !id.is_empty() && (0..n).any(|i| m.has_id(&format!("range-eval-{seed}-{i:08}"))) {
        return Err("Repeated evaluation seed in predictor".into());
    }
    create(out)?;
    save(
        &format!("{out}/config.json"),
        &obj!("args"=>a.0.clone(),"starting_target_hands"=>start,"learning"=>learn),
    )?;
    let mut csv = String::from(
        "hand,game_id,street,showdown,actual_rank,predicted_J,predicted_Q,predicted_K,error,cumulative_error,rolling_error,baseline_error,baseline_mean,archetype,population_weight,archetype_weight,personal_weight\n",
    );
    let mut errors = vec![];
    let mut baseline = vec![];
    let mut lines = [String::new(), String::new(), String::new()];
    let mut observed = vec![];
    let mut sums = [0.; 2];
    let mut showdowns = 0;
    let mut post = 0;
    let mut counts = obj!();
    for i in 0..n {
        let mut r = rotation(
            seed,
            i,
            Deal::spot(seed, i / 2, 2),
            &policies,
            &f,
            &Personal::default(),
        )?;
        let game_id = format!("range-eval-{seed}-{i:08}");
        r["game_id"] = game_id.as_str().into();
        let seat = i % 2;
        let o = redact(&r, 1 - seat, false)?;
        let g = replay(&o, |_, _| {})?;
        let observer = o["observer"]["private_card"].s();
        let pred = ranks(
            &Search::new(&f, &p, 1 - seat, observer, false)
                .infer(&g)
                .belief,
        );
        let mut prior =
            [0, 1, 2].map(|k| 2. - f64::from(k == rank(observer)) - f64::from(k == g.board));
        norm(&mut prior);
        let k = rank(r["players"][seat]["hole_cards"].s());
        let error = 1. - pred[k];
        let base = 1. - prior[k];
        errors.push(error);
        baseline.push(base);
        sums[0] += error;
        sums[1] += base;
        let hand = i + 1;
        let cum = sums[0] / hand as f64;
        let avg = sums[1] / hand as f64;
        let rolling = mean(&errors[hand.saturating_sub(20)..]);
        let street = if g.board == 3 {
            "preflop"
        } else {
            post += 1;
            "postflop"
        };
        let showdown = g.phase == Phase::Showdown;
        showdowns += usize::from(showdown);
        let [j, q, king] = pred;
        let [pop, arch, own] = p.blend();
        let name = if p.hands == 0 {
            "none"
        } else {
            EXPERTS[p.arch]
        };
        counts[name] = (counts[name].u() + 1).into();
        csv += &format!(
            "{hand},{game_id},{street},{showdown},{},{j},{q},{king},{error},{cum},{rolling},{base},{avg},{name},{pop},{arch},{own}\n",
            R[k]
        );
        for (j, v) in [avg, cum, rolling].iter().enumerate() {
            lines[j] += &format!(
                "{:.1},{:.1} ",
                60. + 800. * i as f64 / (n - 1).max(1) as f64,
                410. - 360. * v
            )
        }
        append(&format!("{out}/games.jsonl"), &r)?;
        if learn {
            p.learn(&f, &o)?;
            if id.is_empty() {
                append(&format!("{out}/observer_games.jsonl"), &o)?
            } else {
                observed.push(o)
            }
        }
        if hand % log_every == 0 || hand == n {
            eprintln!("{hand}/{n} · {name} · mean error {cum:.4}")
        }
    }
    if learn && !id.is_empty() {
        m.import(&f, &observed)?;
    }
    let mut summary = obj!(
        "hands" => n,
        "starting_target_hands" => start,
        "next_target_hands" => p.hands,
        "mean_error" => mean(&errors),
        "baseline_mean_error" => mean(&baseline),
        "showdown_hands" => showdowns,
        "postflop_hands" => post,
        "archetype_counts" => counts,
        "next" => p.stats(),
        "output_dir" => out
    );
    for (key, slice) in [("first", 0..n.min(20)), ("last", n.saturating_sub(20)..n)] {
        let e = mean(&errors[slice.clone()]);
        let b = mean(&baseline[slice]);
        summary[&format!("{key}_20_mean_error")] = e.into();
        summary[&format!("{key}_20_baseline_mean_error")] = b.into();
        summary[&format!("{key}_20_mean_gain")] = (b - e).into()
    }
    let mut svg = format!(
        "<svg xmlns='http://www.w3.org/2000/svg' width='900' height='480'><rect width='100%' height='100%' fill='white'/><text x='60' y='27'>Final range error · lower is better</text><text x='22' y='55'>1</text><text x='22' y='410'>0</text><path d='M60 50V410H860' fill='none' stroke='black'/><text x='760' y='435'>Hand {n}</text>"
    );
    for (i, (color, label)) in [
        ("#677480", "Blockers only"),
        ("#1366ad", "Cumulative"),
        ("#158059", "Last 20"),
    ]
    .iter()
    .enumerate()
    {
        svg += &format!(
            "<polyline points='{}' fill='none' stroke='{color}' stroke-width='2'/><text x='{}' y='460' fill='{color}'>{label}</text>",
            lines[i],
            60 + 220 * i
        )
    }
    fs::write(format!("{out}/prediction_error.svg"), svg + "</svg>").map_err(err)?;
    fs::write(format!("{out}/predictions.csv"), csv).map_err(err)?;
    save(&format!("{out}/summary.json"), &summary)?;
    Ok(summary)
}
