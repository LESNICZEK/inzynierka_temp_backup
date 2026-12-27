use crate::json::Fields;
use crate::{
    almm::*,
    cli::*,
    game::*,
    json::{J, parse},
    memory::*,
    model::*,
    session::*,
    *,
};
use std::{fs, path::Path};
pub struct App {
    policies: Vec<Policy>,
    start: Vec<i32>,
    hand: Hand,
    rng: Rng,
    log: String,
    models: Foundation,
    human: Option<Memory>,
    bot: Option<Memory>,
    snapshot: Personal,
}
impl App {
    pub fn new(a: &Args) -> Result<Self> {
        a.validate()?;
        let policies = a.players(true)?;
        let mut start: Vec<i32> = a
            .get("--stacks", "100,100")
            .split(',')
            .map(|s| s.parse().map_err(|_| "Invalid stacks"))
            .collect::<std::result::Result<_, _>>()?;
        if policies.len() == 3 && start.len() == 2 {
            start.push(start[1])
        }
        if start.len() != policies.len() {
            return Err("Specify a stack for each player".into());
        }
        let mut rng = Rng(if a.has("--seed") { a.seed()? } else { stamp() });
        let hand = Hand::new(
            Deal::new(start.clone(), 0, &mut rng),
            &policies,
            rng.next_u64(),
        )?;
        let almm = policies[1].kind == "almm";
        let use_model =
            policies.len() == 2 && (almm || a.has("--foundation") || a.has("--predictor"));
        let models = if use_model {
            load(a.foundation())?
        } else {
            Foundation::default()
        };
        let id = a.get("--predictor", "predictor1");
        let human = if use_model {
            Some(Memory::load(id, a.foundation(), &models)?)
        } else {
            None
        };
        let bot = if a.has("--almm-predictor") {
            let other = a.need("--almm-predictor")?;
            if !almm || id.eq_ignore_ascii_case(other) {
                return Err("Use separate predictor IDs and one ALMM opponent".into());
            }
            Some(Memory::load(other, a.foundation(), &models)?)
        } else {
            None
        };
        let mut app = Self {
            policies,
            start,
            hand,
            rng,
            log: a.get("--log", "games.jsonl").into(),
            models,
            human,
            bot,
            snapshot: Personal::default(),
        };
        app.begin()?;
        Ok(app)
    }
    fn begin(&mut self) -> Result<()> {
        self.snapshot = self
            .human
            .as_ref()
            .and_then(|m| m.targets.get(&self.hand.names[1]))
            .cloned()
            .unwrap_or_default();
        self.run()
    }
    fn run(&mut self) -> Result<()> {
        let empty = Personal::default();
        let p = self
            .bot
            .as_ref()
            .and_then(|m| m.targets.get(&self.hand.names[0]))
            .unwrap_or(&empty);
        self.hand.run(&self.policies, &self.models, p, true)?;
        if !self.hand.result.null() {
            let record = self.hand.record(&self.policies, false);
            if !self.hand.trees.is_empty() {
                let dir = format!("{}.trees", self.log);
                fs::create_dir_all(&dir).map_err(err)?;
                let path = format!("{dir}/{}.json.gz", self.hand.id);
                json::gzip(Path::new(&path), &self.hand.archive())?
            }
            append(&self.log, &record)?;
            if let Some(m) = &mut self.bot {
                m.import(&self.models, &[redact(&record, 1, false)?])?;
            }
        }
        Ok(())
    }
    fn observer(&self) -> Search<'_> {
        Search::new(&self.models, &self.snapshot, 0, self.hand.card(0), false)
    }
    fn state(&self) -> J {
        let h = &self.hand;
        let g = &h.g;
        let mut v = h.record(&self.policies, true);
        v["hide"] = (self.policies[1].kind == "almm").into();
        v["min"] = if g.can_raise() { g.low() } else { 0 }.into();
        v["max"] = g.high(0).into();
        v["current"] = g.current.into();
        v["call"] = if g.phase == Phase::Play {
            g.call().min(g.stack[0])
        } else {
            0
        }
        .into();
        let stacks = h.result["final_stacks"].list();
        v["can_continue"] = (!stacks.is_empty()
            && stacks[0].i() > 0
            && stacks.iter().filter(|s| s.i() > 0).count() > 1)
            .into();
        if self.human.is_some() {
            let s = self.observer();
            let info = s.infer(g);
            let mut b = info.belief;
            let experts: Vec<_> = ["Population", EXPERTS[self.snapshot.arch], "Personal"]
                .iter()
                .enumerate()
                .filter(|(j, _)| s.weights[*j] > 0.)
                .map(|(j, &name)| {
                    let mut row = b[j];
                    let row_mass: f64 = row.iter().sum();
                    norm(&mut row);
                    J::from([
                        J::from(name),
                        row_mass.into(),
                        row[0].into(),
                        row[1].into(),
                        row[2].into(),
                    ])
                })
                .collect();
            if g.phase == Phase::Showdown {
                for r in &mut b {
                    *r = [0, 1, 2].map(|k| f64::from(k == h.cards[1] / 2) / 3.)
                }
            }
            v["pred"] = obj!(
                "hands" => self.snapshot.hands,
                "range" => ranks(&b),
                "experts" => experts,
                "evidence" => info.evidence
            )
        }
        v
    }
    fn preview(&self, amount: i32) -> J {
        let g = &self.hand.g;
        let s = self.observer();
        let b = s.infer(g).belief;
        let mut actions = vec![];
        if g.call() == 0 {
            actions.push(CALL)
        }
        if g.can_raise() {
            let hi = g.high(0).min(g.current + 5 * g.pot() / 2);
            let lo = g.low();
            actions.extend([lo, hi]);
            if (lo..=hi).contains(&amount) {
                actions.push(amount)
            }
            for ratio in [0.1, 0.3, 0.5, 0.75, 1., 1.5, 2., 2.5] {
                let target = g.current + (ratio * g.pot() as f64).round_ties_even() as i32;
                if (lo..=hi).contains(&target) {
                    actions.push(target)
                }
            }
        }
        actions.sort();
        actions.dedup();
        let mut rows = vec![];
        for a in actions {
            let mut next = g.clone();
            let Ok(e) = next.apply(a) else { continue };
            if next.phase != Phase::Play {
                continue;
            }
            let mut row = vec![J::from(if a > 0 {
                format!("{} · {:.0}%", e.name(), 100. * e.ratio())
            } else {
                e.name()
            })];
            row.extend(s.forecast(&next, b).map(J::from));
            rows.push(J::from(row))
        }
        rows.into()
    }
    fn history(&self) -> Result<Vec<J>> {
        if Path::new(&self.log).exists() {
            records(&self.log)
        } else {
            Ok(vec![])
        }
    }
    fn tree_path(&self, id: &str) -> Result<String> {
        Ok(format!("{}.trees/{}.json", self.log, safe(id)?))
    }
    pub fn dispatch(&mut self, request: &str) -> Result<String> {
        let q = parse(request)?;
        let op = q["op"].s();
        let id = q["id"].s();
        match op {
            "state" => {}
            "act" => {
                let v = q["action"].n();
                if !matches!(q["action"], J::Number(_))
                    || v != q["action"].i() as f64
                    || self.hand.g.actor != 0
                {
                    return Err("Expected an integer move on your turn".into());
                }
                self.hand.play(v as i32, 0)?;
                self.run()?
            }
            "new" | "restart" => {
                let (stacks, dealer) = if op == "new" {
                    let stacks: Vec<_> = self.hand.result["final_stacks"]
                        .list()
                        .iter()
                        .map(J::i)
                        .collect();
                    if stacks.first().copied().unwrap_or(0) == 0 {
                        return Err("Restart to play again".into());
                    }
                    let dealer = self
                        .hand
                        .g
                        .order()
                        .find(|&i| stacks[i] > 0)
                        .ok_or("No dealer")?;
                    (stacks, dealer)
                } else {
                    (self.start.clone(), 0)
                };
                self.hand = Hand::new(
                    Deal::new(stacks, dealer, &mut self.rng),
                    &self.policies,
                    self.rng.next_u64(),
                )?;
                self.begin()?
            }
            "history" => {
                let archives: std::collections::HashSet<_> =
                    fs::read_dir(format!("{}.trees", self.log))
                        .into_iter()
                        .flatten()
                        .flatten()
                        .map(|e| e.file_name().to_string_lossy().to_string())
                        .collect();
                let mut hands = self.history()?;
                hands.reverse();
                for h in &mut hands {
                    let id = h["game_id"].s();
                    h["archive"] = (archives.contains(&format!("{id}.json"))
                        || archives.contains(&format!("{id}.json.gz")))
                    .into()
                }
                return Ok(J::from(hands).to_string());
            }
            "trees" => {
                let path = self.tree_path(id)?;
                if Path::new(&path).exists() {
                    return fs::read_to_string(path).map_err(err);
                }
                return json::read_text(Path::new(&format!("{path}.gz")));
            }
            "forecast" => {
                if self.human.is_none() || self.hand.g.phase != Phase::Play {
                    return Ok("[]".into());
                }
                return Ok(self.preview(q["amount"].i()).to_string());
            }
            "memory" => {
                let m = self.human.as_ref().ok_or("No predictor")?;
                let file = format!("{}/observer_games.jsonl", m.path);
                let rows = if Path::new(&file).exists() {
                    fs::read_to_string(file)
                        .map_err(err)?
                        .lines()
                        .map(parse)
                        .collect::<Result<Vec<_>>>()?
                } else {
                    vec![]
                };
                return Ok(obj!("summary"=>m.stats(),"records"=>rows).to_string());
            }
            "approve" => {
                let h = self
                    .history()?
                    .into_iter()
                    .find(|h| h["game_id"].s() == id)
                    .ok_or("Hand not found")?;
                if h["players"][0]["kind"].s() != "human" {
                    return Err("Only human seat 0 can import history".into());
                }
                let m = self.human.as_mut().ok_or("No predictor")?;
                let count = m.import(&self.models, &[redact(&h, 0, false)?])?;
                return Ok(J::from(if count == 0 { "Already added" } else { "Added" }).to_string());
            }
            _ => return Err("Unknown command".into()),
        }
        Ok(self.state().to_string())
    }
}
