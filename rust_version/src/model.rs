use crate::json::Fields;
use crate::{Result, game::*, json::J};
use std::collections::HashMap;
pub const EXPERTS: [&str; 3] = ["population", "Dominik", "heuristic"];
pub const SIZES: [&str; 6] = [
    "very_small",
    "small",
    "medium",
    "big",
    "very_big",
    "extreme",
];
pub fn bucket(x: f64) -> usize {
    [0.2, 0.4, 0.7, 1.1, 2.0].partition_point(|&e| x >= e)
}
pub fn size(e: Event) -> usize {
    2 * bucket(e.ratio()) + usize::from(e.all)
}
pub type Range = [f64; 3];
pub fn norm(v: &mut [f64]) {
    let t: f64 = v.iter().sum();
    if t > 0. {
        for x in v {
            *x /= t
        }
    }
}
pub fn range_json(r: Range) -> J {
    obj!("J"=>r[0],"Q"=>r[1],"K"=>r[2])
}
pub fn legal_sizes(g: &Game) -> [bool; 12] {
    let mut a = [false; 12];
    if g.can_raise() {
        let hi = g.high(g.actor);
        let lo = g.low();
        let bucket_at = |x: i32| bucket((x - g.current) as f64 / g.pot() as f64);
        if hi > lo {
            for i in bucket_at(lo)..=bucket_at(hi - 1) {
                a[i * 2] = true
            }
        }
        a[2 * bucket_at(hi) + 1] = true
    }
    a
}
pub struct Context {
    pub keys: Vec<String>,
    pub board: usize,
    pub legal: [bool; 5],
    pub sizes: [bool; 12],
    pub price: f64,
    pub odds: i32,
    pub shove: f64,
}
fn street(post: bool) -> &'static str {
    if post { "postflop" } else { "preflop" }
}
impl Context {
    pub fn new(g: &Game) -> Self {
        let i = g.actor;
        let post = g.board != 3;
        let pot = g.pot();
        let call = g.call();
        let pay = call.min(g.stack[i]);
        let contested = pot - call + 2 * pay;
        let odds = 5 * ((20 * pay + contested - 1) / contested);
        let band = 10 * ((10 * pay + contested - 1) / contested);
        let facing = call > 0;
        let can = g.can_raise();
        let actor = |j| if j == i { "target" } else { "observer" };
        let (mut last, mut pre, mut closer, mut raises) = ("none", "none", "none", 0);
        let mut tokens = vec![];
        for e in &g.events {
            let role = actor(e.actor);
            let mut tok = format!("{}:{}:{}", street(e.post), role, ACTIONS[e.kind]);
            if !e.post && post {
                closer = role
            }
            if e.kind >= 3 {
                if e.post == post {
                    last = role;
                    raises += 1
                }
                if !e.post {
                    pre = role
                }
                tok += &format!(":{}:{}", e.all, SIZES[bucket(e.ratio())])
            }
            tokens.push(tok)
        }
        let hist = |n| {
            if tokens.is_empty() {
                "none".to_string()
            } else {
                tokens[tokens.len().saturating_sub(n)..].join("|")
            }
        };
        let spr = g.stack[i].min(g.stack[1 - i]);
        let spr =
            ["0-1", "1-2", "2-4", "4-8", "8+"][[1, 2, 4, 8].partition_point(|x| spr > x * pot)];
        let price_bucket = if !facing {
            "zero"
        } else if 4 * call <= pot {
            "(0,.25]"
        } else if 2 * call <= pot {
            "(.25,.5]"
        } else if call <= pot {
            "(.5,1]"
        } else {
            ">1"
        };
        let fields = [
            ("street", street(post).into()),
            ("board_rank", R.get(g.board).unwrap_or(&"none").to_string()),
            (
                "position",
                if g.order().next() == Some(i) {
                    "first"
                } else {
                    "last"
                }
                .into(),
            ),
            ("facing", if facing { "yes" } else { "no" }.into()),
            ("call_to_pot_bucket", price_bucket.into()),
            ("spr_bucket", spr.into()),
            (
                "raise_count",
                if raises >= 3 {
                    "3+".into()
                } else {
                    raises.to_string()
                },
            ),
            ("last_aggressor", last.into()),
            ("preflop_aggressor", pre.into()),
            ("preflop_closer", closer.into()),
            ("can_raise", if can { "True" } else { "False" }.into()),
            ("history_full", hist(usize::MAX)),
            ("history_last_3", hist(3)),
            ("history_last_2", hist(2)),
            ("history_last_1", hist(1)),
            ("pot_odds", odds.to_string()),
            ("price_band", band.to_string()),
        ];
        // Exact V4 tuple spelling permits direct use of the October count tables.
        let parts: Vec<_> = fields
            .iter()
            .enumerate()
            .map(|(i, (k, v))| {
                if i == 10 || i >= 15 {
                    format!("('{k}', {v})")
                } else {
                    format!("('{k}', '{v}')")
                }
            })
            .collect();
        let mut keys = vec![];
        let mut key = |ids: &[usize]| {
            let mut s = String::from("(");
            for (j, &idx) in ids.iter().enumerate() {
                if j > 0 {
                    s.push_str(", ")
                }
                s.push_str(&parts[idx])
            }
            if ids.len() == 1 {
                s.push(',')
            }
            s.push(')');
            keys.push(s)
        };
        if facing && !post {
            key(&[0, 1, 2, 3, 15, 5, 6, 7, 8, 9, 10, 11])
        }
        let price = if facing && post { 15 } else { 4 };
        let mut full = [0, 1, 2, 3, price, 5, 6, 7, 8, 9, 10, 11];
        for h in 11..15 {
            full[11] = h;
            key(&full)
        }
        key(&full[..11]);
        key(&[0, 1, 2, 3, 6, price]);
        if post {
            key(&[2, 3, 6, price, 10]);
            key(&[3, price, 10]);
            if facing {
                key(&[3, 16, 10]);
                key(&[3, 16])
            }
            key(&[3, 10]);
            key(&[3])
        } else {
            if facing {
                key(&[3, 15, 10])
            }
            key(&[0, 1, 3, 6]);
            key(&[0, 2, 3]);
            key(&[0, 3]);
            key(&[0])
        }
        key(&[]);
        Self {
            keys,
            board: g.board,
            legal: [
                facing,
                !facing,
                facing,
                can && g.current == 0,
                can && g.current != 0,
            ],
            sizes: legal_sizes(g),
            odds,
            price: pay as f64 / contested as f64,
            shove: if can {
                (2. * g.low() as f64 / g.high(i) as f64 - 1.).max(0.)
            } else {
                0.
            },
        }
    }
    pub fn label(&self, l: usize, k: usize) -> &'static str {
        if l >= 6 && self.board != 3 {
            strength(k, self.board)
        } else {
            R[k]
        }
    }
    pub fn calibration(&self, k: usize, shove: bool) -> String {
        let role = self.label(6, k);
        let st = street(self.board != 3);
        if shove {
            format!("shove:{st}:{role}")
        } else if self.legal[4] {
            format!("open:{st}:{role}:{}", self.odds)
        } else {
            format!(
                "fold:{st}:{role}:{}",
                if self.price < 0.05 {
                    "0-5"
                } else if self.price < 0.10 {
                    "5-10"
                } else {
                    "10-20"
                }
            )
        }
    }
}
type Counts = [f64; 29];
// Decay only touched cells. Foundation time stays fixed at zero.
#[derive(Clone, Default)]
struct Cell {
    updated: usize,
    counts: Counts,
}
pub fn recency(age: usize) -> f64 {
    if age == 0 {
        1.
    } else {
        0.5f64.powf(age as f64 / 150.)
    }
}
#[derive(Default, Clone)]
pub struct Model {
    levels: Vec<HashMap<String, HashMap<String, Cell>>>,
    pub hands: usize,
    pub calibration: J,
}
fn outcome(i: usize) -> String {
    if i < 5 {
        return ACTIONS[i].into();
    }
    let j = i - 5;
    format!(
        "{}|{}|{}",
        ACTIONS[3 + j / 12],
        SIZES[j % 12 / 2],
        j % 2 == 1
    )
}
impl Model {
    fn load(j: &J) -> Self {
        let mut m = Model::default();
        let names: Vec<_> = (0..29).map(outcome).collect();
        for (l, keys) in j.pairs() {
            let l: usize = l.parse().unwrap();
            for (key, labels) in keys.pairs() {
                for (label, c) in labels.pairs() {
                    let dst = m.cell(l, key, label);
                    for (name, count) in c.pairs() {
                        if let Some(index) = names.iter().position(|v| v == name) {
                            dst[index] = count.n()
                        }
                    }
                }
            }
        }
        m
    }
    pub fn export(&self) -> J {
        let mut out = obj!();
        for (l, keys) in self.levels.iter().enumerate() {
            for (key, labels) in keys {
                for (label, c) in labels {
                    for (i, &v) in c.counts.iter().enumerate() {
                        if v > 0. {
                            out[&l.to_string()][key][label][&outcome(i)] = v.into()
                        }
                    }
                }
            }
        }
        out
    }
    fn cell(&mut self, l: usize, key: &str, label: &str) -> &mut Counts {
        if self.levels.len() <= l {
            self.levels.resize_with(l + 1, Default::default)
        }
        let cell = self.levels[l]
            .entry(key.into())
            .or_default()
            .entry(label.into())
            .or_default();
        if cell.updated != self.hands {
            let factor = recency(self.hands - cell.updated);
            for count in &mut cell.counts {
                *count *= factor
            }
            cell.updated = self.hands;
        }
        &mut cell.counts
    }
    pub fn add(&mut self, c: &Context, k: usize, e: Event, w: f64) {
        if w == 0. {
            return;
        }
        for (l, key) in c.keys.iter().enumerate() {
            let row = self.cell(l, key, c.label(l, k));
            row[e.kind] += w;
            if e.kind >= 3 {
                row[5 + (e.kind - 3) * 12 + size(e)] += w
            }
        }
    }
}
pub type Foundation = [Model; 3];
pub fn load(path: &str) -> Result<Foundation> {
    let raw = format!("{path}/model.json");
    let j = if std::path::Path::new(&raw).exists() {
        J::read(raw)?
    } else {
        J::read(format!("{raw}.gz"))?
    };
    if j["format"].s() != "leduc-range/4"
        || EXPERTS.iter().any(|&k| {
            !j["models"][k].is_object()
                || j["models"][k]
                    .pairs()
                    .any(|(l, _)| l.parse::<usize>().map_or(true, |n| n > 12))
        })
    {
        return Err("Expected V4 foundation".into());
    }
    let mut models = EXPERTS.map(|k| Model::load(&j["models"][k]));
    let cal = format!("{path}/calibration.json");
    if std::path::Path::new(&cal).exists() {
        models[0].calibration = J::read(cal)?["counts"].clone()
    }
    Ok(models)
}
#[derive(Clone, Copy)]
pub struct Expert<'a> {
    pub base: &'a Model,
    pub own: Option<&'a Model>,
}
impl<'a> Expert<'a> {
    pub fn plain(base: &'a Model) -> Self {
        Self { base, own: None }
    }
    fn dist<const N: usize>(
        &self,
        c: &Context,
        k: usize,
        offset: usize,
        legal: [bool; N],
    ) -> [f64; N] {
        let mut p = [1. / N as f64; N];
        let mut support = 0.;
        for (l, key) in c.keys.iter().enumerate().rev() {
            let mut counts = [0.; N];
            let label = c.label(l, k);
            for m in [Some(self.base), self.own].into_iter().flatten() {
                if let Some(row) = m
                    .levels
                    .get(l)
                    .and_then(|v| v.get(key))
                    .and_then(|v| v.get(label))
                {
                    let weight = recency(m.hands - row.updated);
                    for (i, x) in counts.iter_mut().enumerate() {
                        *x += weight * row.counts[offset + i]
                    }
                }
            }
            if offset == 0 && c.board != 3 && c.legal[2] && !c.legal[4] {
                counts[2] += counts[4];
                counts[4] = 0.
            }
            let n: f64 = counts.iter().sum();
            if n == 0. {
                continue;
            }
            if l <= 7 {
                support = n
            }
            for i in 0..N {
                p[i] = (counts[i] + 8. * p[i]) / (n + 8.)
            }
        }
        for i in 0..N {
            if !legal[i] {
                p[i] = 0.
            }
        }
        norm(&mut p);
        if c.board != 3 {
            let n = legal.iter().filter(|&&b| b).count() as f64;
            for i in 0..N {
                if legal[i] {
                    p[i] = 0.98 * p[i] + 0.02 / n
                }
            }
        }
        let alpha = 8. / (8. + support);
        let calibration = |shove| {
            if self.base.calibration.null() || self.own.is_some() {
                return (0., 0.);
            }
            let cell = &self.base.calibration[&c.calibration(k, shove)];
            (cell[0].n(), cell[1].n())
        };
        if offset != 0 {
            if c.shove > 0. {
                let (h, n) = calibration(true);
                let target = 0.5 + 0.5 * (h - 0.5 * n) / (n + 8.);
                for i in (0..N).step_by(2) {
                    if legal[i] && legal[i + 1] {
                        let delta = alpha * c.shove * (target * (p[i] + p[i + 1]) - p[i + 1]);
                        p[i] -= delta;
                        p[i + 1] += delta
                    }
                }
            }
        } else if c.legal[0] {
            let (h, n) = calibration(false);
            if c.legal[4] {
                let mut target = p[0];
                if c.board != 3 {
                    target *= (3. * c.price).min(1.)
                }
                target += (h - n * target) / (n + 16.);
                if p[0] < 1. {
                    let adj = p[0] + alpha * (target - p[0]);
                    let scale = (1. - adj) / (1. - p[0]);
                    p[2] *= scale;
                    p[4] *= scale;
                    p[0] = adj
                }
            } else {
                let factor = (5. * c.price).min(1.);
                let delta = (p[0] - 0.5 * h / (n + 8.) * factor) * alpha * (1. - factor);
                p[0] -= delta;
                p[2] += delta
            }
        }
        p
    }
    pub fn actions(&self, c: &Context, k: usize) -> [f64; 5] {
        self.dist(c, k, 0, c.legal)
    }
    pub fn sizes(&self, c: &Context, k: usize) -> [f64; 12] {
        self.dist(c, k, if c.legal[3] { 5 } else { 17 }, c.sizes)
    }
    pub fn likelihood(&self, c: &Context, k: usize, e: Event) -> f64 {
        let p = self.actions(c, k)[e.kind];
        if e.kind >= 3 {
            p * self.sizes(c, k)[size(e)]
        } else {
            p
        }
    }
}
