use crate::json::Fields;
use crate::{
    game::*,
    json::J,
    model::{SIZES, bucket},
};
pub fn bot_raise(g: &Game, ratio: f64, shove: bool) -> i32 {
    if !g.can_raise() {
        return CALL;
    }
    let high = g.high(g.actor);
    let cost = (high - g.current) as f64 / g.pot() as f64;
    if shove && cost <= 2. && bucket(cost).min(4) == bucket(ratio).min(4) {
        return high;
    }
    (g.current + (ratio.min(2.) * g.pot() as f64).round_ties_even() as i32).clamp(g.low(), high)
}
fn equity(k: usize, b: usize, raises: usize) -> f64 {
    let weights = [[1.; 3], [0.7, 1., 1.5], [0.4, 1., 2.]][raises.min(2)];
    let (mut total, mut share) = (0., 0.);
    for (o, w) in weights.iter().enumerate() {
        for r in 0..3 {
            if b < 3 && b != r {
                continue;
            }
            let n = 2. - f64::from(o == k) - f64::from(b == o);
            let boards = if b < 3 {
                1.
            } else {
                2. - f64::from(k == r) - f64::from(o == r)
            };
            let mass = w * n * boards;
            total += mass;
            share += mass * (1. + value(k, r).cmp(&value(o, r)) as i32 as f64) * 0.5
        }
    }
    share / total
}
pub fn features(g: &Game, k: usize) -> J {
    let i = g.actor;
    let other = 1 - i;
    let pot = g.pot() as f64;
    let stack = g.stack[i];
    let opp = g.stack[other];
    let effective = stack.min(opp);
    let max = g.high(i) - g.current;
    let raises = g
        .events
        .iter()
        .filter(|e| e.actor != i && e.kind >= 3)
        .count();
    let pre: Vec<_> = g.events.iter().filter(|e| !e.post).collect();
    let street: Vec<_> = g
        .events
        .iter()
        .filter(|e| e.post == (g.board < 3))
        .collect();
    let line = |events: &[&Event]| {
        events
            .iter()
            .map(|e| {
                let mut tok = format!(
                    "{}:{}:{}",
                    if e.post { "postflop" } else { "preflop" },
                    if e.actor == i { "hero" } else { "opp1" },
                    ACTIONS[e.kind]
                );
                if e.kind >= 3 {
                    tok += &format!(":{}:{}", e.all, SIZES[bucket(e.ratio()).min(4)])
                }
                tok
            })
            .collect::<Vec<_>>()
            .join("|")
    };
    let aggressor = |events: &[&Event]| {
        events
            .iter()
            .rev()
            .find(|e| e.kind >= 3)
            .map_or("none", |e| if e.actor == i { "hero" } else { "opponent" })
    };
    let band = |v: f64, edges: &[i32]| {
        edges
            .iter()
            .find(|&&x| v <= x as f64)
            .map(|x| x.to_string())
            .unwrap_or_else(|| format!("{}+", edges.last().unwrap()))
    };
    obj!(
        "private_rank" => R[k],
        "hand_strength" => strength(k,g.board),
        "hero_stack" => stack,
        "hero_stack_to_pot" => stack as f64/pot,
        "effective_stack" => effective,
        "effective_stack_to_pot" => effective as f64/pot,
        "max_raise_increment" => max,
        "max_raise_increment_to_pot" => max as f64/pot,
        "min_raise_increment" => g.increment,
        "pot_bucket" => band(pot,&[4,8,16,32,64,128]),
        "opp1_stack_to_pot_bucket" => band(opp as f64/pot,&[1,2,4,8,16]),
        "bet_to_pot" => g.call() as f64/pot,
        "equity" => equity(k,g.board,raises),
        "preflop_action_count" => pre.len(),
        "preflop_line" => if pre.is_empty(){"none".into()}else{line(&pre)},
        "preflop_pot" => pre.last().map_or(2,|e|e.pot+e.paid),
        "street_line"=>if street.is_empty(){"none".into()}else{line(&street)},
        "last_aggressor"=>aggressor(&street),
        "preflop_aggressor"=>aggressor(&pre),
        "raise_count_this_street"=>street.iter().filter(|e|e.kind>=3).count(),
        "min_raise_increment_to_pot"=>g.increment as f64/pot,
        "opp1_stack"=>opp,
        "opp1_stack_to_pot"=>opp as f64/pot,
        "can_fold"=>g.call()>0,
        "pot" => g.pot(),
        "call_price" => g.call() as f64/(pot+g.call() as f64),
        "raises" => raises,
        "first" => i!=g.dealer,
        "rank" => k,
        "board" => g.board,
        "can_raise" => g.can_raise()
    )
}
fn feature(row: &J, key: &str, equals: &str) -> f64 {
    if equals.is_empty() {
        row[key]
            .as_bool()
            .map_or_else(|| row[key].n() as f32 as f64, f64::from)
    } else {
        f64::from(row[key].s() == equals)
    }
}
fn leaf<'a>(mut node: &'a J, row: &J) -> &'a J {
    while !node["key"].null() {
        let v = feature(row, node["key"].s(), node["equals"].s());
        node = &node[if v <= node["cut"].n() {
            "left"
        } else {
            "right"
        }]
    }
    node
}
pub fn decide(model: &J, g: &Game, k: usize) -> i32 {
    let row = features(g, k);
    let a = leaf(&model["action"], &row);
    if a["fold"].n() > a["continue"].n() && a["fold"].n() >= a["raise"].n() {
        return if g.call() > 0 { FOLD } else { CALL };
    }
    if a["raise"].n() <= a["continue"].n() || !g.can_raise() {
        return CALL;
    }
    let s = leaf(&model["sizing"], &row);
    let mut best = 0.;
    let mut target = CALL;
    for name in ["big", "medium", "small", "very_big", "very_small"] {
        let normal = format!("{name}|false");
        let shove = format!("{name}|true");
        let p = s[&normal].n();
        let q = s[&shove].n();
        if p + q > best {
            best = p + q;
            let r = &model["ratios"];
            target = bot_raise(
                g,
                if r[&normal].null() {
                    r[&shove].n()
                } else {
                    r[&normal].n()
                },
                q > p,
            )
        }
    }
    target
}
// CART with grouped hand-level validation. Categorical variables use one-vs-rest splits.
#[derive(Clone)]
pub struct Sample {
    pub row: J,
    pub label: String,
    pub hand: usize,
}
fn counts(rows: &[&Sample]) -> J {
    let mut c = obj!();
    for r in rows {
        c[&r.label] = (c[&r.label].n() + 1.).into()
    }
    c
}
fn split(rows: &[&Sample], depth: usize, min: usize) -> J {
    let freq = counts(rows);
    let n = rows.len();
    let mut best = freq.pairs().map(|(_, x)| x.n().powi(2)).sum::<f64>() / n as f64 + 1e-10;
    let mut choice = None;
    if depth > 0 && n >= 2 * min && freq.pairs().count() > 1 {
        for (key, v) in rows[0].row.pairs() {
            let cats = if matches!(v, J::String(_)) {
                rows.iter()
                    .map(|r| r.row[key].s())
                    .collect::<std::collections::BTreeSet<_>>()
            } else if matches!(v, J::Number(_) | J::Bool(_)) {
                std::collections::BTreeSet::from([""])
            } else {
                continue;
            };
            for eq in cats {
                let mut order: Vec<_> = rows
                    .iter()
                    .map(|r| (feature(&r.row, key, eq), r.label.as_str()))
                    .collect();
                order.sort_by(|x, y| x.0.total_cmp(&y.0));
                let mut left = obj!();
                let mut right = freq.clone();
                for j in 1..n {
                    let (x, l) = order[j - 1];
                    left[l] = (left[l].n() + 1.).into();
                    right[l] = (right[l].n() - 1.).into();
                    if j < min || n - j < min || x == order[j].0 {
                        continue;
                    }
                    let purity = |c: &J, size: usize| {
                        c.pairs().map(|(_, x)| x.n().powi(2)).sum::<f64>() / size as f64
                    };
                    let score = purity(&left, j) + purity(&right, n - j);
                    if score > best {
                        best = score;
                        choice = Some((key, eq, (x + order[j].0) * 0.5))
                    }
                }
            }
        }
    }
    if let Some((key, eq, cut)) = choice {
        let (l, r): (Vec<_>, Vec<_>) = rows
            .iter()
            .copied()
            .partition(|s| feature(&s.row, key, eq) <= cut);
        obj!(
            "key" => key.as_str(),
            "equals" => eq,
            "cut" => cut,
            "left" => split(&l,depth-1,min),
            "right" => split(&r,depth-1,min)
        )
    } else {
        J::Object(
            freq.pairs()
                .map(|(k, x)| (k.clone(), J::from(x.n() / n as f64)))
                .collect(),
        )
    }
}
pub fn fit(rows: &[Sample], quick: bool) -> (J, J) {
    use std::collections::BTreeMap;
    let all: Vec<_> = rows.iter().collect();
    let mut groups = BTreeMap::new();
    for r in rows {
        let i = groups.len();
        groups.entry(r.hand).or_insert(i);
    }
    let folds = groups.len().min(if quick { 2 } else { 5 });
    let mut metrics =
        obj!("rows"=>rows.len(),"hands"=>groups.len(),"folds"=>folds,"classes"=>counts(&all));
    if folds < 2 {
        return (split(&all, 0, 1), metrics);
    }
    // Assign whole eligible hands to folds, even if source log indices are sparse.
    let mut best = f64::INFINITY;
    let mut model = obj!();
    for depth in if quick {
        vec![3, 6]
    } else {
        vec![2, 3, 4, 6, 8, 10]
    } {
        for min in if quick { vec![3] } else { vec![2, 5, 10, 20] } {
            let mut loss = 0.;
            let mut hits = 0;
            let mut confusion = obj!();
            for fold in 0..folds {
                let (test, train): (Vec<_>, Vec<_>) =
                    rows.iter().partition(|r| groups[&r.hand] % folds == fold);
                let tree = split(&train, depth, min);
                for r in test {
                    let dist = leaf(&tree, &r.row);
                    loss -= dist[&r.label].n().max(1e-6).ln();
                    let (predicted, _) = dist
                        .pairs()
                        .reduce(|a, b| if a.1.n() >= b.1.n() { a } else { b })
                        .unwrap();
                    hits += usize::from(*predicted == r.label);
                    let entry = &mut confusion[&r.label][predicted];
                    *entry = (entry.u() + 1).into();
                }
            }
            if loss < best {
                best = loss;
                model = split(&all, depth, min);
                metrics["max_depth"] = depth.into();
                metrics["min_leaf"] = min.into();
                metrics["log_loss"] = (loss / rows.len() as f64).into();
                metrics["accuracy"] = (hits as f64 / rows.len() as f64).into();
                metrics["confusion"] = confusion;
            }
        }
    }
    (model, metrics)
}
pub fn describe(tree: &J, indent: &str) -> String {
    let key = tree["key"].s();
    if key.is_empty() {
        let labels = tree
            .pairs()
            .map(|(name, v)| format!("{name} {:.2}%", 100. * v.n()))
            .collect::<Vec<_>>();
        return format!("{indent}{}\n", labels.join(", "));
    }
    let eq = tree["equals"].s();
    let test = if eq.is_empty() {
        format!("{key} <= {}", tree["cut"])
    } else {
        format!("{key} != {eq}")
    };
    let nested = format!("{indent}  ");
    format!(
        "{indent}if {test}\n{}{indent}else\n{}",
        describe(&tree["left"], &nested),
        describe(&tree["right"], &nested)
    )
}
