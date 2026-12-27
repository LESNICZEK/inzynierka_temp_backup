use crate::json::Fields;
use crate::{
    cli::*,
    game::*,
    json::{J, parse},
    memory::*,
    model::*,
    session::*,
    *,
};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::Path,
};
pub fn import(a: &Args) -> Result<J> {
    let id = safe(a.need("--predictor")?)?;
    if a.command() == "observe-range"
        && matches!(id.to_ascii_lowercase().as_str(), "dominik" | "almm")
    {
        return Err("Use a separate spectator ID for research data".into());
    }
    let f = load(a.foundation())?;
    let rows = if a.command() == "replay-range" {
        let source = safe(a.need("--source")?)?;
        if Path::new(&format!("PREDICTORS_MEMORY/{id}")).exists() {
            return Err("Replay needs an unused predictor".into());
        }
        fs::read_to_string(format!("PREDICTORS_MEMORY/{source}/observer_games.jsonl"))
            .map_err(err)?
            .lines()
            .map(parse)
            .collect::<Result<Vec<_>>>()?
    } else {
        let n = positive(a, "--hands", 0)?;
        let mut rows = vec![];
        for r in records(a.need("--log")?)?
            .into_iter()
            .filter(eligible)
            .take(n)
        {
            for p in r["players"]
                .list()
                .iter()
                .filter(|p| p["starting_stack"].i() > 0)
            {
                rows.push(redact(&r, p["seat"].u(), true)?)
            }
        }
        if rows.len() != 2 * n {
            return Err("Insufficient eligible hands".into());
        }
        rows
    };
    let mut m = Memory::load(id, a.foundation(), &f)?;
    let added = m.import(&f, &rows)?;
    Ok(obj!("added"=>added,"memory"=>m.stats()))
}
fn eligible(r: &J) -> bool {
    let mut cards = HashSet::new();
    r["player_count"].i() == 2
        && r["players"]
            .list()
            .iter()
            .filter(|p| p["starting_stack"].i() > 0)
            .all(|p| CARDS.contains(&p["hole_cards"].s()) && cards.insert(p["hole_cards"].s()))
        && cards.len() == 2
        && (r["board"].null() || CARDS.contains(&r["board"].s()) && cards.insert(r["board"].s()))
}
fn selected(a: &Args, r: &J) -> bool {
    let date = r["finished_at"].s();
    eligible(r)
        && date >= a.get("--after", "")
        && date < a.get("--before", "~")
        && date.starts_with(a.get("--month", ""))
}
fn calibration(a: &Args) -> Result<J> {
    let mut counts = obj!();
    let mut sources = obj!();
    let mut seen = HashSet::new();
    for pair in a.0.windows(2).filter(|v| v[0] == "--calibration-log") {
        let file = &pair[1];
        let logs = records(file)?;
        if logs.is_empty() || logs.len() != fs::read_to_string(file).map_err(err)?.lines().count() {
            return Err("Invalid calibration source".into());
        }
        sources[file] = logs.len().into();
        for r in logs {
            let players = r["players"].list();
            if !eligible(&r) || players.len() != 2 || players.iter().any(|p| p["kind"].s() != "bot")
            {
                return Err("Expected heads-up calibration bots".into());
            }
            let i = players
                .iter()
                .position(|p| matches!(p["bot_type"].s(), "tree" | "heuristic"))
                .ok_or("Missing calibration target")?;
            if !matches!(players[1 - i]["bot_type"].s(), "almm" | "probe")
                || !seen.insert((
                    players[i]["bot_type"].s().to_string(),
                    r["game_id"].s().to_string(),
                ))
            {
                return Err("Invalid or repeated calibration hand".into());
            }
            let k = rank(players[i]["hole_cards"].s());
            replay(&r, |g, e| {
                if e.actor != i {
                    return;
                }
                let c = Context::new(g);
                let mut add = |shove: bool, hit: bool| {
                    let key = c.calibration(k, shove);
                    let x = &counts[&key];
                    counts[&key] = [x[0].i() + i32::from(hit), x[1].i() + 1].into()
                };
                if g.call() > 0 && (g.can_raise() || c.price < 0.2) {
                    add(false, e.kind == 0)
                }
                if c.shove > 0. && e.kind >= 3 && c.sizes[size(e) ^ 1] {
                    add(true, e.all)
                }
            })?;
        }
    }
    Ok(obj!("sources"=>sources,"counts"=>counts))
}
pub fn foundation(a: &Args) -> Result<J> {
    let cal = calibration(a)?;
    let mut models = Foundation::default();
    let mut totals = [0usize; 3];
    let mut hands = 0;
    let mut excluded = 0;
    let file = a.need("--log")?;
    for r in records(file)?.iter().filter(|r| selected(a, r)) {
        let players: Vec<_> = r["players"]
            .list()
            .iter()
            .filter(|p| p["starting_stack"].i() > 0)
            .collect();
        let mut rows = vec![];
        if replay(r, |g, e| rows.push((Context::new(g), e))).is_err() {
            excluded += 1;
            continue;
        }
        hands += 1;
        for (c, e) in rows {
            let p = players[e.actor];
            if matches!(p["bot_type"].s(), "tree" | "almm") {
                continue;
            }
            let k = rank(p["hole_cards"].s());
            for (i, use_it) in [
                true,
                p["kind"].s() == "human" && p["name"].s().trim().eq_ignore_ascii_case("Dominik"),
                p["bot_type"].s() == "heuristic",
            ]
            .into_iter()
            .enumerate()
            {
                if use_it {
                    models[i].add(&c, k, e, 1.);
                    totals[i] += 1
                }
            }
        }
    }
    if totals[0] == 0 {
        return Err("No eligible decisions".into());
    }
    let default = format!("foundation-v4-{}", stamp());
    let id = safe(a.get("--version", &default))?;
    let path = format!("PREDICTORS_MEMORY/_foundations/{id}");
    let out = a.get("--output", &path);
    create(out)?;
    let mut payload = obj!("format"=>"leduc-range/4","version"=>id);
    let mut metrics = obj!("hands"=>hands,"invalid_replay"=>excluded,"path"=>out);
    for (i, name) in EXPERTS.iter().enumerate() {
        payload["models"][*name] = models[i].export();
        metrics[*name] = totals[i].into()
    }
    save(&format!("{out}/model.json"), &payload)?;
    save(&format!("{out}/metrics.json"), &metrics)?;
    save(
        &format!("{out}/provenance.json"),
        &obj!("source"=>file,"args"=>a.0.clone(),"version"=>id),
    )?;
    if cal["sources"].pairs().next().is_some() {
        save(&format!("{out}/calibration.json"), &cal)?
    }
    Ok(metrics)
}
pub fn train_tree(a: &Args) -> Result<J> {
    let name = safe(a.need("--name")?)?;
    let kind = a.get("--kind", "human");
    if !matches!(kind, "heuristic" | "human") {
        return Err("Unknown player kind".into());
    }
    let mut actions = vec![];
    let mut sizes = vec![];
    let mut samples: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (hand, r) in records(a.need("--log")?)?
        .iter()
        .filter(|r| selected(a, r))
        .enumerate()
    {
        let players: Vec<_> = r["players"]
            .list()
            .iter()
            .filter(|p| p["starting_stack"].i() > 0)
            .collect();
        let mut rows = vec![];
        if replay(r, |g, e| {
            let p = players[e.actor];
            if !(kind == "heuristic" && p["bot_type"].s() == "heuristic"
                || kind == "human"
                    && p["kind"].s() == "human"
                    && p["name"].s().eq_ignore_ascii_case(name))
            {
                return;
            }
            let row = tree::features(g, rank(p["hole_cards"].s()));
            rows.push((row, e))
        })
        .is_err()
        {
            continue;
        }
        for (row, e) in rows {
            let label = match e.kind {
                0 => "fold",
                1 | 2 => "continue",
                _ => "raise",
            };
            actions.push(tree::Sample {
                row: row.clone(),
                hand,
                label: label.into(),
            });
            if e.kind >= 3 {
                let ratio = e.ratio();
                let label = format!("{}|{}", SIZES[bucket(ratio).min(4)], e.all);
                samples.entry(label.clone()).or_default().push(ratio);
                sizes.push(tree::Sample { row, hand, label })
            }
        }
    }
    if actions.is_empty() {
        return Err("No matching action samples".into());
    }
    let mut ratios = obj!();
    for (k, mut v) in samples {
        v.sort_by(f64::total_cmp);
        ratios[&k] = ((v[v.len() / 2] + v[(v.len() - 1) / 2]) * 0.5).into()
    }
    let quick = a.has("--quick");
    let (action, am) = tree::fit(&actions, quick);
    let (sizing, sm) = tree::fit(&sizes, quick);
    let path = format!("TREE_MODELS/{name}/heads_up");
    let out = a.get("--output", &path);
    create(out)?;
    for (name, model) in [("action", &action), ("sizing", &sizing)] {
        fs::write(format!("{out}/{name}_tree.txt"), tree::describe(model, "")).map_err(err)?;
    }
    let metrics = obj!("action"=>am,"sizing"=>sm,"path"=>out);
    save(
        &format!("{out}/model.json"),
        &obj!("action"=>action,"sizing"=>sizing,"ratios"=>ratios),
    )?;
    save(&format!("{out}/metrics.json"), &metrics)?;
    save(
        &format!("{out}/provenance.json"),
        &obj!("args"=>a.0.clone()),
    )?;
    Ok(metrics)
}
pub fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}
pub fn interval(v: &[f64], seed: u64, n: usize) -> J {
    if v.is_empty() {
        return J::Null;
    }
    let mut rng = Rng(seed);
    let mut means: Vec<_> = (0..n)
        .map(|_| (0..v.len()).map(|_| v[rng.pick(v.len())]).sum::<f64>() / v.len() as f64)
        .collect();
    means.sort_by(f64::total_cmp);
    [means[n / 40], means[n - 1 - n / 40]].into()
}
fn summary(mut v: Vec<f64>) -> J {
    let n = v.len();
    v.sort_by(f64::total_cmp);
    obj!(
        "hands" => n,
        "net_chips" => v.iter().sum::<f64>(),
        "mean_net_chips" => mean(&v),
        "median_net_chips" => (n>0).then(||(v[n/2]+v[(n-1)/2])*0.5),
        "bootstrap_95_interval" => interval(&v,44,5000)
    )
}
pub fn baseline(a: &Args) -> Result<J> {
    let name = a.get("--name", "Dominik");
    let mut overall = vec![];
    let mut groups: BTreeMap<(&str, String), Vec<f64>> = BTreeMap::new();
    for r in records(a.need("--log")?)?.iter().filter(|r| selected(a, r)) {
        let p = r["players"].list();
        let Some(h) = p.iter().find(|p| {
            p["kind"].s() == "human"
                && p["name"].s().eq_ignore_ascii_case(name)
                && p["starting_stack"].i() > 0
        }) else {
            continue;
        };
        let Some(bot) = p
            .iter()
            .find(|p| p["bot_type"].s() == "heuristic" && p["starting_stack"].i() > 0)
        else {
            continue;
        };
        let net = h["net"].n();
        overall.push(net);
        groups
            .entry(("months", r["finished_at"].s().chars().take(7).collect()))
            .or_default()
            .push(net);
        groups
            .entry(("opponents", bot["name"].s().into()))
            .or_default()
            .push(net)
    }
    let mut j = obj!("nickname"=>name,"overall"=>summary(overall));
    for ((key, name), v) in groups {
        j[key][&name] = summary(v)
    }
    Ok(j)
}
