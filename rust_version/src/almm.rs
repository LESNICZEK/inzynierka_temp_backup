use crate::json::Fields;
use crate::{game::*, json::J, memory::Personal, model::*};
use std::time::Instant;
pub type Belief = [Range; 3];
pub fn ranks(b: &Belief) -> Range {
    [0, 1, 2].map(|k| b.iter().map(|r| r[k]).sum())
}
fn normalize(b: &mut Belief) -> f64 {
    let sum: f64 = b.iter().flatten().sum();
    if sum > 0. {
        for x in b.iter_mut().flatten() {
            *x /= sum
        }
    }
    sum
}
fn snap(x: i32, limit: i32) -> i32 {
    if 10 * x >= 9 * limit { limit } else { x }
}
pub fn targets(g: &Game, t: usize) -> Vec<i32> {
    let (low, high, price, pot) = (g.low(), g.high(g.actor), g.current, g.pot());
    let effective = g.high(1 - g.actor).max(low);
    let limit = effective.min(high);
    let mut v = vec![];
    match t {
        0 => {
            let cap = effective.min(high - 1).min(price + 5 * pot / 2);
            let count = if high - low <= 10 { 11 } else { 7 };
            v.extend(low..(low + count).min(cap + 1));
            for ratio in [0.2, 0.3, 0.5, 0.75, 1., 1.5, 2., 2.5] {
                let amount = cap.min(price + (pot as f64 * ratio).round_ties_even() as i32);
                if amount >= low {
                    v.push(amount)
                }
            }
        }
        1 => v.extend([low, low.max(price + pot)]),
        _ => v.push(low.max(price + if t <= 3 { pot } else { (2 * pot + 1) / 3 })),
    }
    if t < 2 && high <= effective {
        v.push(high)
    }
    for x in &mut v {
        *x = snap(*x, limit)
    }
    if 2 * (limit - price) >= 7 * pot {
        v.retain(|&x| x != limit)
    }
    v.sort();
    v.dedup();
    v
}
// Map each likelihood label to representative legal targets without iterating huge stacks.
fn groups(g: &Game, t: usize) -> Vec<(usize, Vec<i32>)> {
    let mut out = vec![];
    if !g.can_raise() {
        return out;
    }
    let hi = g.high(g.actor);
    let pot = g.pot();
    let price = g.current;
    let mut lo = g.low();
    let limit = lo.max(hi.min(price + g.stack[1 - g.actor]));
    for (j, edge) in [2, 4, 7, 11, 20, 0].into_iter().enumerate() {
        let end = if edge == 0 {
            hi
        } else {
            hi.min(price + (edge * pot + 9) / 10)
        };
        if end <= lo {
            continue;
        }
        let values = if t > 1 || end - lo > 4 {
            vec![lo + ((end - lo) / 2).min(pot)]
        } else {
            (lo..end).collect()
        };
        out.push((2 * j, values));
        lo = end
    }
    if t >= 2 && !out.is_empty() {
        let mid = out[out.len() / 2].1[0];
        for (_, v) in &mut out {
            v[0] = mid
        }
    }
    out.push((2 * bucket((hi - price) as f64 / pot as f64) + 1, vec![hi]));
    for (_, v) in &mut out {
        for x in v {
            *x = snap(*x, limit)
        }
    }
    out
}
pub struct Search<'a> {
    pub seat: usize,
    pub own: usize,
    pub models: [Expert<'a>; 3],
    pub weights: Range,
    pub trace: bool,
    pub prune: bool,
    pub exact: bool,
}
pub struct Inference {
    pub belief: Belief,
    pub timeline: Vec<J>,
    pub evidence: Vec<J>,
}
pub struct Decision {
    pub action: i32,
    pub tree: J,
    pub ns: u64,
    pub ev: f64,
}
impl<'a> Search<'a> {
    pub fn new(f: &'a Foundation, p: &'a Personal, seat: usize, card: &str, trace: bool) -> Self {
        Self {
            seat,
            own: rank(card),
            models: p.experts(f),
            weights: p.blend(),
            trace,
            prune: true,
            exact: false,
        }
    }
    pub fn infer(&self, g: &Game) -> Inference {
        let mut b = self
            .weights
            .map(|w| [0, 1, 2].map(|k| w * (2. - f64::from(k == self.own)) / 5.));
        let mut timeline = vec![];
        let mut evidence = vec![];
        let mut log = |label: String, b: &Belief| {
            timeline.push(J::from([J::from(label), range_json(ranks(b))]))
        };
        log("Deal".into(), &b);
        let mut replay = Game::new(g.start.clone(), g.dealer).unwrap();
        for event in g.events.iter().map(Some).chain([None]) {
            if replay.phase == Phase::Board && g.board != 3 {
                replay.reveal(g.board);
                b = self.board(b, g.board).1;
                log(format!("Board {}", R[g.board]), &b)
            }
            let Some(&e) = event else { break };
            if e.actor != self.seat {
                let c = Context::new(&replay);
                let before = ranks(&b);
                for (j, r) in b.iter_mut().enumerate() {
                    for (k, x) in r.iter_mut().enumerate() {
                        if *x > 0. {
                            *x *= self.models[j].likelihood(&c, k, e)
                        }
                    }
                }
                normalize(&mut b);
                let after = ranks(&b);
                log(e.name(), &b);
                let impact: f64 = (0..3).map(|k| (before[k] - after[k]).abs() * 0.5).sum();
                let mut label = format!("{} · {}", if e.post { "Board" } else { "Pre" }, e.name());
                if e.kind >= 3 {
                    label += &format!(" · {:.0}%", 100. * e.ratio())
                }
                if impact >= 0.00005 {
                    evidence.push(J::from([
                        J::from(label),
                        before.into(),
                        after.into(),
                        impact.into(),
                    ]))
                }
            }
            replay.apply(e.target).unwrap();
        }
        evidence.sort_by(|x, y| y[3].n().total_cmp(&x[3].n()));
        Inference {
            belief: b,
            timeline,
            evidence,
        }
    }
    fn board(&self, mut b: Belief, r: usize) -> (f64, Belief) {
        for row in &mut b {
            for (k, v) in row.iter_mut().enumerate() {
                *v *= (2. - f64::from(self.own == r) - f64::from(k == r)) / 4.
            }
        }
        (normalize(&mut b), b)
    }
    pub fn outcomes(&self, g: &Game, b: Belief, t: usize) -> Vec<(i32, f64, Belief)> {
        if g.phase == Phase::Board {
            return (0..3)
                .filter_map(|k| {
                    let (p, next) = self.board(b, k);
                    (p > 0.).then_some((k as i32, p, next))
                })
                .collect();
        }
        let c = Context::new(g);
        let sizes = if self.exact && g.can_raise() {
            (g.low()..=g.high(g.actor)).fold(Vec::<(usize, Vec<i32>)>::new(), |mut groups, x| {
                let label = 2 * bucket((x - g.current) as f64 / g.pot() as f64)
                    + usize::from(x == g.high(g.actor));
                if let Some((_, amounts)) = groups.iter_mut().find(|row| row.0 == label) {
                    amounts.push(x)
                } else {
                    groups.push((label, vec![x]))
                }
                groups
            })
        } else {
            groups(g, t)
        };
        let mut moves: Vec<(i32, Belief)> = vec![];
        let mut add = |a, j: usize, k: usize, mass| {
            if let Some(row) = moves.iter_mut().find(|r| r.0 == a) {
                row.1[j][k] += mass
            } else {
                let mut b = [[0.; 3]; 3];
                b[j][k] = mass;
                moves.push((a, b))
            }
        };
        for (j, row) in b.iter().enumerate() {
            for (k, &mass) in row.iter().enumerate() {
                if mass == 0. {
                    continue;
                }
                let m = self.models[j];
                let a = m.actions(&c, k);
                if c.legal[0] {
                    add(FOLD, j, k, mass * a[0])
                }
                add(CALL, j, k, mass * (a[1] + a[2]));
                if !sizes.is_empty() {
                    let p = m.sizes(&c, k);
                    for (l, amounts) in &sizes {
                        let x = mass * (a[3] + a[4]) * p[*l] / amounts.len() as f64;
                        for &amount in amounts {
                            add(amount, j, k, x)
                        }
                    }
                }
            }
        }
        moves
            .into_iter()
            .filter_map(|(a, mut b)| {
                let p = normalize(&mut b);
                (p > 0.).then_some((a, p, b))
            })
            .collect()
    }
    pub fn quality(&self, g: &Game, b: &Belief) -> f64 {
        let i = self.seat;
        let start = g.start[i] as f64;
        if g.phase == Phase::Fold {
            return if g.folded[i] {
                g.stack[i] as f64
            } else {
                start + g.paid(1 - i) as f64
            };
        }
        let stake = g.paid(0).min(g.paid(1)) as f64;
        ranks(b)
            .iter()
            .enumerate()
            .map(|(k, p)| {
                p * (start + stake * value(self.own, g.board).cmp(&value(k, g.board)) as i32 as f64)
            })
            .sum()
    }
    // Return final stack. Only an upper bound is available for a pruned expectation.
    fn evaluate(&self, g: &Game, b: Belief, t: usize, threshold: f64, node: &mut J) -> (f64, i32) {
        debug_assert!(g.stack.iter().all(|&x| x >= 0) && b.iter().flatten().sum::<f64>() > 0.);
        let mut children = vec![];
        let mut chosen = 0;
        let mut total = 0.;
        let mut kind = "MAX";
        let mut pruned = false;
        match g.phase {
            Phase::Fold | Phase::Showdown => {
                kind = if g.phase == Phase::Fold {
                    "fold"
                } else {
                    "showdown"
                };
                total = self.quality(g, &b)
            }
            Phase::Play if g.actor == self.seat => {
                total = f64::NEG_INFINITY;
                let mut actions = vec![];
                if g.call() > 0 {
                    actions.push(FOLD)
                }
                actions.push(CALL);
                if g.can_raise() {
                    if self.exact {
                        actions.extend(g.low()..=g.high(g.actor))
                    } else {
                        actions.extend(targets(g, t))
                    }
                }
                for a in actions {
                    let mut next = g.clone();
                    let e = next.apply(a).unwrap();
                    let mut branch = J::Null;
                    let (v, _) = self.evaluate(&next, b, t + 1, total, &mut branch);
                    if v > total + 1e-10 {
                        chosen = a;
                        total = v;
                        if self.trace {
                            node["selected"] = e.name().into()
                        }
                    }
                    if self.trace {
                        branch["move"] = e.name().into();
                        children.push(branch)
                    }
                }
            }
            _ => {
                let board = g.phase == Phase::Board;
                kind = if board { "Board" } else { "Opponent" };
                let mut options = self.outcomes(g, b, t);
                options.sort_by(|x, y| y.1.total_cmp(&x.1));
                let mut budget = if board || self.exact {
                    0.
                } else {
                    (0.0005 * 4f64.powi(t as i32 - 1)).min(0.01)
                };
                while options.len() > 1 && options.last().unwrap().1 < budget {
                    budget -= options.pop().unwrap().1
                }
                let mass: f64 = options.iter().map(|x| x.1).sum();
                let mut remaining = 1.;
                if self.trace {
                    node["omitted"] = (1. - mass).into()
                }
                let upper = (g.start[self.seat] + g.start[0].min(g.start[1])) as f64;
                for (a, p, belief) in options {
                    if self.prune && total + remaining * upper < threshold - 1e-10 {
                        pruned = true;
                        total += remaining * upper;
                        break;
                    }
                    let mut next = g.clone();
                    let mut branch = J::Null;
                    if board {
                        next.reveal(a as usize);
                        if self.trace {
                            branch["move"] = R[a as usize].into()
                        }
                    } else {
                        let e = next.apply(a).unwrap();
                        if self.trace {
                            branch["move"] = e.name().into()
                        }
                    }
                    let (v, _) =
                        self.evaluate(&next, belief, t + 1, f64::NEG_INFINITY, &mut branch);
                    total += p / mass * v;
                    remaining -= p / mass;
                    if self.trace {
                        branch["p"] = (p / mass).into();
                        children.push(branch)
                    }
                }
            }
        }
        if self.trace {
            node["descendants"] = children
                .iter()
                .map(|c| 1 + c["descendants"].u())
                .sum::<usize>()
                .into();
            if !children.is_empty() {
                node["children"] = children.into()
            }
            node["kind"] = kind.into();
            node[if pruned { "bound" } else { "value" }] = total.into();
            node["stack"] = g.stack[self.seat].into();
            node["stacks"] = g.stack.clone().into();
            node["board"] = R.get(g.board).copied().into();
            node["pot"] = g.pot().into();
            node["depth"] = t.into();
            node["ranks"] = range_json(ranks(&b))
        }
        (total, chosen)
    }
    pub fn decide(&self, g: &Game, card: &str, opponent: &str) -> Decision {
        assert_eq!(g.actor, self.seat);
        assert_eq!(g.stack.len(), 2);
        let info = self.infer(g);
        let mut tree = J::Null;
        let start = Instant::now();
        let (v, action) = self.evaluate(g, info.belief, 0, f64::NEG_INFINITY, &mut tree);
        let ns = start.elapsed().as_nanos() as u64;
        if self.trace {
            tree["move"] = card.into();
            tree["opponent"] = opponent.into();
            tree["timeline"] = info.timeline.into();
            tree["seq"] = (g.events.len() + usize::from(g.board != 3)).into();
            tree["search_ns"] = ns.into()
        }
        Decision {
            action,
            tree,
            ns,
            ev: v - g.stack[self.seat] as f64,
        }
    }
}
impl Search<'_> {
    pub fn forecast(&self, g: &Game, b: Belief) -> [[f64; 9]; 4] {
        let mut rows = [[0.; 9]; 4];
        let c = Context::new(g);
        for (j, r) in b.iter().enumerate() {
            for (k, &mass) in r.iter().enumerate() {
                if mass == 0. {
                    continue;
                }
                let a = self.models[j].actions(&c, k);
                let mut p = [0.; 9];
                p[..3].copy_from_slice(&a[..3]);
                if g.can_raise() {
                    for (i, v) in self.models[j].sizes(&c, k).iter().enumerate() {
                        p[3 + i / 2] += (a[3] + a[4]) * v
                    }
                }
                for (i, v) in p.iter().enumerate() {
                    rows[k][i] += mass * v;
                    rows[3][i] += mass * v
                }
            }
        }
        for row in &mut rows {
            norm(row)
        }
        rows
    }
}
