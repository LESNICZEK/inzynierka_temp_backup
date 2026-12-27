use crate::json::Fields;
use crate::{
    cli::*,
    json::J,
    memory::*,
    model::*,
    session::*,
    training::{interval, mean},
    *,
};
use std::fs;
pub fn rotation(
    seed: u64,
    i: usize,
    d: Deal,
    policies: &[Policy],
    f: &Foundation,
    p: &Personal,
) -> Result<J> {
    let n = policies.len();
    let mut seats = policies.to_vec();
    seats.rotate_right(i % n);
    let mut h = Hand::new(d, &seats, seed.wrapping_add(i as u64))?;
    h.run(&seats, f, p, false)?;
    h.id = format!("sim-{seed}-{}-{}", i / n, i % n);
    let mut j = h.record(&seats, false);
    for key in ["started_at", "finished_at"] {
        j[key] = "1970-01-01T00:00:00+00:00".into()
    }
    Ok(j)
}
pub fn train(f: &Foundation, bot: &Policy, n: usize, seed: u64, tree: &str) -> Result<Personal> {
    let mut p = Personal::default();
    if n == 0 {
        return Ok(p);
    }
    let other = if bot.kind == "heuristic" {
        Policy::new("Tree", &format!("tree:{tree}"))?
    } else {
        Policy::new("Heuristic", "heuristic")?
    };
    let mut policies = [bot.clone(), other];
    let index = usize::from(bot.kind == "heuristic");
    policies.rotate_right(index);
    for i in 0..n {
        let r = rotation(
            seed,
            i,
            Deal::spot(seed, i / 2, 2),
            &policies,
            f,
            &Personal::default(),
        )?;
        p.learn(f, &redact(&r, 1 - (index + i) % 2, false)?)?
    }
    Ok(p)
}
fn probe(f: &Foundation, bot: &Policy, n: usize, seed: u64) -> Result<Model> {
    let policies = [bot.clone(), Policy::new("Probe", "probe")?];
    let mut model = Model::default();
    for i in 0..n {
        let r = rotation(
            seed,
            2 * i,
            Deal::spot(seed, i, 2),
            &policies,
            f,
            &Personal::default(),
        )?;
        let mut rows = vec![];
        let g = replay(&r, |g, e| {
            if g.actor == 0 {
                rows.push((Context::new(g), e))
            }
        })?;
        let shown = r["result"]["reason"].s() == "showdown";
        let k = game::rank(r["players"][0]["hole_cards"].s());
        let b = almm::Search::new(
            f,
            &Personal::default(),
            1,
            r["players"][1]["hole_cards"].s(),
            false,
        )
        .infer(&g)
        .belief[0];
        for (c, e) in rows {
            for (j, &mass) in b.iter().enumerate() {
                model.add(&c, j, e, if shown { f64::from(k == j) } else { 0.4 * mass })
            }
        }
    }
    Ok(model)
}
pub fn simulate(a: &Args) -> Result<J> {
    let policies = a.players(false)?;
    let n = policies.len();
    let seed = if a.has("--seed") { a.seed()? } else { stamp() };
    let spots = positive(a, "--spots", 0)?;
    let hands = spots.checked_mul(n).ok_or("Too many spots")?;
    let threads = positive(a, "--threads", 10)?.min(128).min(hands);
    let mut f = Foundation::default();
    let mut p = Personal::default();
    let training = a.num("--train-hands", 0)?;
    let probes = a.num("--probe-hands", 0)?;
    if let Some(i) = policies.iter().position(|b| b.kind == "almm") {
        if training > 0 && probes > 0 {
            return Err("Separate probes from training".into());
        }
        f = load(a.foundation())?;
        let bot = &policies[1 - i];
        p = train(&f, bot, training, seed.wrapping_add(1), "DominikOctober")?;
        if probes > 0 {
            f[0] = probe(&f, bot, probes, seed.wrapping_add(1))?
        }
    } else if training + probes > 0 {
        return Err("Training requires ALMM".into());
    }
    let deals = if a.has("--deals") {
        let j = J::read(a.need("--deals")?)?;
        if j.list().len() != spots {
            return Err("Deal count must match --spots".into());
        }
        j.list()
            .iter()
            .map(|d| Deal::read(d, n))
            .collect::<Result<Vec<_>>>()?
    } else {
        (0..spots).map(|i| Deal::spot(seed, i, n)).collect()
    };
    let default = format!("run-{seed}");
    let id = safe(a.get("--run-id", &default))?;
    let path = format!("SIMULATIONS/{id}");
    let out = a.get("--output-dir", &path);
    create(out)?;
    save(
        &format!("{out}/config.json"),
        &obj!("seed"=>seed.to_string(),"args"=>a.0.clone(),"training"=>p.stats()),
    )?;
    use std::io::{BufWriter, Write};
    let mut file = BufWriter::new(fs::File::create(format!("{out}/games.jsonl")).map_err(err)?);
    let mut schedule = BufWriter::new(fs::File::create(format!("{out}/deals.json")).map_err(err)?);
    write!(schedule, "[").map_err(err)?;
    for (i, d) in deals.iter().enumerate() {
        write!(schedule, "{}{}", if i == 0 { "" } else { "," }, d.json()).map_err(err)?;
    }
    writeln!(schedule, "]").map_err(err)?;
    schedule.flush().map_err(err)?;
    let mut spot_scores = vec![vec![0.; spots]; n];
    let mut totals =
        vec![obj!("hands"=>hands,"fold_wins"=>0,"split_pots"=>0,"showdowns"=>0,"all_ins"=>0); n];
    // One bounded queue per worker keeps logs in deal order even when searches finish out of order.
    std::thread::scope(|scope| -> Result<()> {
        let play = |i: usize| rotation(seed, i, deals[i / n].clone(), &policies, &f, &p);
        let queues: Vec<_> = (0..threads)
            .map(|j| {
                let (send, recv) = std::sync::mpsc::sync_channel(8);
                scope.spawn(move || {
                    for i in (j..hands).step_by(threads) {
                        if send.send(play(i)).is_err() {
                            break;
                        }
                    }
                });
                recv
            })
            .collect();
        for i in 0..hands {
            let r = queues[i % threads].recv().map_err(|_| "Worker stopped")??;
            writeln!(file, "{r}").map_err(err)?;
            for (j, pol) in policies.iter().enumerate() {
                let name = &pol.name;
                let stats = &mut totals[j];
                let scores = &mut spot_scores[j];
                let player = r["players"]
                    .list()
                    .iter()
                    .find(|p| p["name"].s() == name)
                    .unwrap();
                scores[i / n] += player["net"].n() / n as f64;
                let result = &r["result"];
                for (key, hit) in [
                    (
                        "fold_wins",
                        result["reason"].s() == "fold" && result["winner_names"][0].s() == name,
                    ),
                    ("split_pots", result["winner_names"].list().len() > 1),
                    ("showdowns", result["reason"].s() == "showdown"),
                ] {
                    if hit {
                        stats[key] = (stats[key].i() + 1).into()
                    }
                }
                for e in r["events"]
                    .list()
                    .iter()
                    .filter(|e| e["player_name"].s() == name)
                {
                    if e["all_in"].yes() {
                        stats["all_ins"] = (stats["all_ins"].i() + 1).into()
                    }
                    let cell = &mut stats["actions"][e["street"].s()][e["action"].s()];
                    *cell = (cell.i() + 1).into()
                }
            }
        }
        file.flush().map_err(err)
    })?;
    let mut summary = obj!(
        "status" => "completed",
        "base_spots" => spots,
        "rotations" => n,
        "completed_hands" => hands,
        "failed_hands" => 0,
        "output_dir" => out
    );
    let mut lines = format!("Seed: {seed}\nHands: {}\n", hands);
    for (j, mut stats) in totals.into_iter().enumerate() {
        let name = &policies[j].name;
        let scores = &spot_scores[j];
        let total = (scores.iter().sum::<f64>() * n as f64).round();
        stats["net_chips"] = total.into();
        stats["mean_net_chips"] = mean(scores).into();
        stats["net_chips_95_ci_by_spot"] = interval(scores, seed, 1000);
        lines += &format!("{name}: {total} chips, {:.3}/hand\n", mean(scores));
        summary["policies"][name] = stats;
    }
    if n == 2 {
        let diff: Vec<_> = (0..spots)
            .map(|i| spot_scores[0][i] - spot_scores[1][i])
            .collect();
        summary["paired_comparison"] = obj!(
            "policy" => policies[0].name.as_str(),
            "opponent" => policies[1].name.as_str(),
            "mean_net_difference" => mean(&diff),
            "difference_95_ci_by_spot" => interval(&diff,seed,1000)
        )
    }
    save(&format!("{out}/results.json"), &summary)?;
    fs::write(format!("{out}/summary.txt"), lines).map_err(err)?;
    Ok(summary)
}
