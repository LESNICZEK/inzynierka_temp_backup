use crate::json::Fields;
use crate::{Result, almm::Search, err, game::*, json::J, memory::Personal, model::*, safe, tree};
use std::{
    fs::OpenOptions,
    io::Write,
    time::{SystemTime, UNIX_EPOCH},
};
pub fn stamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
}
fn utc() -> String {
    time::OffsetDateTime::now_utc()
        .format(&time::format_description::well_known::Rfc3339)
        .unwrap()
}
pub struct Rng(pub u64);
impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    pub fn pick(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / 9007199254740992.
    }
    fn style(&mut self) -> f64 {
        if self.unit() < 0.5 {
            0.55 + self.unit() * 0.33
        } else {
            0.15 + self.unit() * 0.32
        }
    }
}
#[derive(Clone)]
pub struct Deal {
    pub stacks: Vec<i32>,
    pub dealer: usize,
    pub cards: Vec<usize>,
}
impl Deal {
    pub fn new(stacks: Vec<i32>, dealer: usize, rng: &mut Rng) -> Self {
        let mut cards: Vec<_> = (0..6).collect();
        for i in 0..5 {
            cards.swap(i, i + rng.pick(6 - i))
        }
        cards.truncate(stacks.len() + 1);
        Self {
            stacks,
            dealer,
            cards,
        }
    }
    pub fn spot(seed: u64, i: usize, n: usize) -> Self {
        let mut rng = Rng(seed.wrapping_add((i as u64).wrapping_mul(7919)));
        let mut stacks = vec![];
        while stacks.len() < n {
            let x = 20 + rng.pick(81) as i32;
            if !stacks.contains(&x) {
                stacks.push(x)
            }
        }
        Self::new(stacks, rng.pick(n), &mut rng)
    }
    pub fn json(&self) -> J {
        let n = self.stacks.len();
        obj!("stacks"=>self.stacks.clone(),"dealer"=>self.dealer,
             "hole_cards"=>self.cards[..n].iter().map(|&i| CARDS[i]).collect::<Vec<_>>(),
             "board"=>CARDS[self.cards[n]])
    }
    pub fn read(j: &J, n: usize) -> Result<Self> {
        let stacks: Vec<_> = j["stacks"].list().iter().map(J::i).collect();
        let cards: Vec<_> = j["hole_cards"]
            .list()
            .iter()
            .chain([&j["board"]])
            .map(|c| CARDS.iter().position(|&s| s == c.s()).unwrap_or(6))
            .collect();
        if !j["dealer"].is_u64()
            || j["dealer"].u() >= n
            || j["stacks"]
                .list()
                .iter()
                .any(|v| !v.is_u64() || !(1..=10_000_000).contains(&v.i()))
            || stacks.len() != n
            || cards.len() != n + 1
            || cards
                .iter()
                .enumerate()
                .any(|(i, x)| *x >= 6 || cards[..i].contains(x))
        {
            return Err("Invalid deal".into());
        }
        Ok(Self {
            stacks,
            dealer: j["dealer"].u(),
            cards,
        })
    }
}
#[derive(Clone)]
pub struct Policy {
    pub name: String,
    pub kind: String,
    pub model: std::sync::Arc<J>,
}
impl Policy {
    pub fn new(name: &str, kind: &str) -> Result<Self> {
        let model = if let Some(id) = kind.strip_prefix("tree:") {
            J::read(format!("TREE_MODELS/{}/heads_up/model.json", safe(id)?))?
        } else if matches!(kind, "heuristic" | "human" | "almm" | "probe") {
            J::Null
        } else {
            return Err(format!("Unknown policy {kind}"));
        };
        Ok(Self {
            name: name.into(),
            kind: kind.into(),
            model: model.into(),
        })
    }
}
pub struct Hand {
    pub g: Game,
    pub cards: Vec<usize>,
    pub names: Vec<String>,
    pub id: String,
    pub events: Vec<J>,
    pub trees: Vec<J>,
    pub result: J,
    pub started: String,
    styles: Vec<(f64, f64)>,
    rng: Rng,
}
impl Hand {
    pub fn new(d: Deal, policies: &[Policy], seed: u64) -> Result<Self> {
        let mut rng = Rng(seed);
        let mut hand = Self {
            g: Game::new(d.stacks, d.dealer)?,
            cards: d.cards,
            names: policies.iter().map(|p| p.name.clone()).collect(),
            id: format!("hand-{}-{}", stamp(), std::process::id()),
            events: vec![],
            trees: vec![],
            result: J::Null,
            started: utc(),
            styles: policies
                .iter()
                .map(|_| (rng.style(), rng.style()))
                .collect(),
            rng,
        };
        hand.advance();
        Ok(hand)
    }
    pub fn card(&self, i: usize) -> &'static str {
        CARDS[self.cards[i]]
    }
    fn advance(&mut self) {
        if self.g.phase == Phase::Board {
            let c = self.card(self.names.len());
            self.g.reveal(rank(c));
            self.events.push(obj!(
                "type" => "board_revealed",
                "round" => "Public card",
                "seq" => self.events.len(),
                "cards" => [c]
            ))
        }
        if matches!(self.g.phase, Phase::Fold | Phase::Showdown) {
            self.result = self.g.settle(
                &self.cards.iter().map(|x| x / 2).collect::<Vec<_>>(),
                &self.names,
            )
        }
    }
    pub fn play(&mut self, a: i32, ns: u64) -> Result<()> {
        let before = self.g.clone();
        let e = self.g.apply(a)?;
        let g = &self.g;
        let mut row = obj!(
            "type" => "action",
            "seq" => self.events.len(),
            "round" => if e.post{"Public card"}else{"Preflop"},
            "street" => if e.post{"postflop"}else{"preflop"},
            "player" => e.actor,
            "player_name" => self.names[e.actor].as_str(),
            "action" => ACTIONS[e.kind],
            "paid" => e.paid,
            "pot_before" => e.pot,
            "pot_after" => g.pot(),
            "current_bet_before" => e.current,
            "to_call" => before.call(),
            "full_raise" => a>=e.current+before.increment,
            "all_in" => e.all,
            "stacks_before" => before.stack,
            "stacks_after" => g.stack.clone(),
            "bets_before" => before.bets,
            "bets_after" => g.bets.clone()
        );
        if a > 0 {
            row["to"] = a.into()
        }
        if ns > 0 {
            row["search_ns"] = ns.into();
            row["search_seconds"] = format!("{:.4}", ns as f64 / 1e9).into()
        }
        self.events.push(row);
        self.advance();
        Ok(())
    }
    fn heuristic(&mut self, k: usize) -> i32 {
        let g = &self.g;
        let (ag, caller) = self.styles[g.actor];
        let r = &mut self.rng;
        let facing = g.call() > 0;
        let price = g.call() as f64 / (g.pot() + g.call()) as f64;
        let ratio = if g.board == k {
            if facing && g.can_raise() {
                Some(0.65 + 0.75 * r.unit())
            } else if !facing && r.unit() < 0.55 + ag * 0.4 {
                None
            } else {
                return CALL;
            }
        } else if g.board == 3 && k == 2 && facing {
            if r.unit() >= ag * 0.65 {
                return CALL;
            }
            None
        } else if facing {
            if r.unit() < ([0.15, 0.34, 0.62][k] + caller * 0.35 - price).max(0.03) {
                return CALL;
            }
            if k == 0 || r.unit() >= ag * 0.12 {
                return FOLD;
            }
            None
        } else {
            if r.unit() >= [0.055, 0.34, 0.66][k] + (ag - 0.5) * 0.35 {
                return CALL;
            }
            None
        };
        tree::bot_raise(
            g,
            ratio.unwrap_or_else(|| (0.35 + 0.8 * r.unit()) * (0.7 + ag)),
            r.unit() < ag * 0.08,
        )
    }
    pub fn run(
        &mut self,
        policies: &[Policy],
        f: &Foundation,
        p: &Personal,
        trace: bool,
    ) -> Result<()> {
        while self.g.phase == Phase::Play {
            let i = self.g.actor;
            let card = self.card(i);
            let k = rank(card);
            let mut ns = 0;
            let a = match policies[i].kind.as_str() {
                "human" => break,
                "heuristic" => self.heuristic(k),
                "probe" => {
                    if self.g.can_raise() && self.rng.unit() < 0.5 {
                        let g = &self.g;
                        let lo = g.low();
                        let hi = g.high(i);
                        match self.rng.pick(9) {
                            0 => lo,
                            1 => hi,
                            2 => lo + self.rng.pick((hi - lo + 1) as usize) as i32,
                            j => tree::bot_raise(g, [0.3, 0.5, 0.75, 1., 1.5, 2.][j - 3], false),
                        }
                    } else {
                        CALL
                    }
                }
                "almm" => {
                    let d =
                        Search::new(f, p, i, card, trace).decide(&self.g, card, &self.names[1 - i]);
                    if trace {
                        self.trees.push(d.tree)
                    }
                    ns = d.ns;
                    d.action
                }
                _ => tree::decide(&policies[i].model, &self.g, k),
            };
            self.play(a, ns)?
        }
        Ok(())
    }
    pub fn record(&self, policies: &[Policy], public: bool) -> J {
        let g = &self.g;
        let done = !self.result.null();
        let players: Vec<_> = g
            .seats()
            .map(|i| {
                let policy = &policies[i];
                let human = policy.kind == "human";
                let show =
                    !public || human || self.result["reason"].s() == "showdown" && !g.folded[i];
                let stack = if done {
                    self.result["final_stacks"][i].i()
                } else {
                    g.stack[i]
                };
                obj!(
                    "seat" => i,
                    "name" => policy.name.as_str(),
                    "kind" => if human{"human"}else{"bot"},
                    "bot_type" => (!human).then(||policy.kind.split(':').next().unwrap()),
                    "participated" => g.start[i]>0,
                    "starting_stack" => g.start[i],
                    "final_stack" => stack,
                    "stack" => stack,
                    "bet" => g.bets[i],
                    "net" => stack-g.start[i],
                    "hole_cards" => show.then(||self.card(i)),
                    "folded" => g.folded[i],
                    "contributed" => g.paid(i),
                    "paid_out" => stack-g.stack[i]
                )
            })
            .collect();
        obj!(
            "schema" => "leduc-gui/2",
            "variant" => "leduc_holdem",
            "engine" => obj!("name" => "LeducRust","version" => "1"),
            "rules" => obj!("ante" => 1,"minimum_opening_bet_preflop" => 2,"minimum_opening_bet_public_card_round" => 4,"betting_structure" => "no_limit","raise_cap" => J::Null,"minimum_raise_rule" => "at least the previous full bet/raise increment","short_all_in_below_minimum_allowed" => true),
            "game_id" => self.id.as_str(),
            "started_at" => self.started.as_str(),
            "finished_at" => done.then(utc),
            "dealer_button" => g.dealer,
            "player_count" => g.start.iter().filter(|&&s|s>0).count(),
            "players" => players,
            "board" => (g.board!=3).then(||self.card(g.start.len())),
            "events" => self.events.clone(),
            "result" => self.result.clone(),
            "pot" => g.pot()
        )
    }
    pub fn archive(&mut self) -> J {
        for root in &mut self.trees {
            let mut node = root;
            for e in &self.events[node["seq"].u()..] {
                let mut label = e["action"].s().to_string();
                if label.is_empty() {
                    label = R[rank(e["cards"][0].s())].into()
                }
                if !e["to"].null() {
                    label += &format!(" {}", e["to"])
                }
                if e["all_in"].yes() {
                    label += " all-in"
                }
                let J::Array(children) = &mut node["children"] else {
                    break;
                };
                let Some(next) = children.iter_mut().find(|x| x["move"].s() == label) else {
                    break;
                };
                next["played"] = true.into();
                node = next
            }
        }
        obj!("trees"=>std::mem::take(&mut self.trees))
    }
}
pub fn append(path: &str, record: &J) -> Result<()> {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .read(true)
        .open(path)
        .map_err(err)?;
    file.lock().map_err(err)?;
    writeln!(file, "{record}").map_err(err)
}
