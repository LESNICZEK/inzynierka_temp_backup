use crate::json::Fields;
use crate::{
    Result, err,
    game::*,
    json::{J, parse},
    model::*,
    safe,
};
use std::{
    collections::{BTreeMap, HashSet},
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
};
pub fn redact(record: &J, observer: usize, spectator: bool) -> Result<J> {
    let mut players = vec![];
    for p in record["players"].list() {
        if p["starting_stack"].i() > 0 {
            let mut p = p.clone();
            if let J::Object(m) = &mut p {
                m.remove("hole_cards");
            }
            players.push(p)
        }
    }
    if players.len() != 2 || !players.iter().any(|p| p["seat"].u() == observer) {
        return Err("Only a participating heads-up observer can import".into());
    }
    let o = &record["players"][observer];
    let i = players.iter().find(|p| p["seat"].u() != observer).unwrap()["seat"].u();
    let t = &record["players"][i];
    let shown = record["result"]["reason"].s() == "showdown";
    let mut j = obj!(
        "schema" => "leduc-observer/1",
        "players" => players,
        "observer" => obj!("seat" => observer,"name" => if spectator{"Spectator"}else{o["name"].s()},"role" => if spectator{"spectator"}else{"participant"},"private_card" => (!spectator).then(||o["hole_cards"].s())),
        "target" => obj!("seat" => i,"name" => t["name"].s(),"kind" => t["kind"].s(),"bot_type" => t["bot_type"].clone(),"private_card" => shown.then(||t["hole_cards"].s()),"revealed" => shown)
    );
    for key in [
        "game_id",
        "started_at",
        "finished_at",
        "variant",
        "dealer_button",
        "player_count",
        "board",
        "events",
        "result",
    ] {
        j[key] = record[key].clone()
    }
    Ok(j)
}
pub fn replay(r: &J, mut visit: impl FnMut(&Game, Event)) -> Result<Game> {
    let players: Vec<_> = r["players"]
        .list()
        .iter()
        .filter(|p| p["starting_stack"].i() > 0)
        .collect();
    let index = |i| players.iter().position(|p| p["seat"].u() == i);
    let dealer = index(r["dealer_button"].u())
        .or_else(|| {
            r["events"]
                .list()
                .iter()
                .find(|e| e["type"].s() == "action")
                .and_then(|e| index(e["player"].u()))
                .map(|i| (i + players.len() - 1) % players.len())
        })
        .or_else(|| {
            players
                .iter()
                .rposition(|p| p["seat"].u() < r["dealer_button"].u())
        })
        .unwrap_or(players.len().saturating_sub(1));
    let mut g = Game::new(
        players.iter().map(|p| p["starting_stack"].i()).collect(),
        dealer,
    )?;
    for e in r["events"].list() {
        if e["type"].s() == "board_revealed" {
            let b = rank(e["cards"][0].s());
            if g.phase == Phase::Play
                && g.events.is_empty()
                && g.stack.iter().filter(|&&s| s > 0).count() < 2
            {
                g.phase = Phase::Board
            }
            if b > 2 || g.phase != Phase::Board {
                return Err("Unexpected board".into());
            }
            g.reveal(b);
            continue;
        }
        if index(e["player"].u()) != Some(g.actor) {
            return Err("Unexpected actor".into());
        }
        let mut next = g.clone();
        let event = next.apply(Event::from(e))?;
        visit(&g, event);
        g = next
    }
    Ok(g)
}
#[derive(Clone, Default)]
pub struct Personal {
    pub hands: usize,
    pub arch: usize,
    pub model: Model,
    pub loss: Range,
    pub weight: f64,
    pub effective: f64,
    pub hidden: usize,
    pub entropy: f64,
}
impl Personal {
    pub fn blend(&self) -> Range {
        let n = self.hands as f64;
        let x = (n - 15.).max(0.);
        let own = x / (x + 45.);
        let arch = (1. - own) * n / (n + 10.);
        [1. - own - arch, arch, own]
    }
    pub fn stats(&self) -> J {
        let w = self.blend();
        obj!(
            "hand_count" => self.hands,
            "archetype" => EXPERTS[self.arch],
            "effective_hands" => self.effective,
            "evidence_weight" => self.weight,
            "unrevealed_hands" => self.hidden,
            "mean_unrevealed_entropy" => self.entropy,
            "weights" => obj!("population" => w[0],"archetype" => w[1],"personal" => w[2]),
            "expert_nll" => obj!("population" => self.loss[0],"Dominik" => self.loss[1],"heuristic" => self.loss[2])
        )
    }
    pub fn experts<'a>(&'a self, f: &'a Foundation) -> [Expert<'a>; 3] {
        [
            Expert::plain(&f[0]),
            Expert::plain(&f[self.arch]),
            Expert {
                base: &f[self.arch],
                own: Some(&self.model),
            },
        ]
    }
    pub fn learn(&mut self, f: &Foundation, r: &J) -> Result<()> {
        if r["schema"].s() != "leduc-observer/1" || r["players"].list().len() != 2 {
            return Err("Expected heads-up observer record".into());
        }
        let target = &r["target"];
        let seat = r["players"]
            .list()
            .iter()
            .position(|p| p["seat"] == target["seat"])
            .ok_or("Unknown target")?;
        let shown = target["revealed"].yes();
        let actual = rank(target["private_card"].s());
        if shown != (actual < 3) || shown != (r["result"]["reason"].s() == "showdown") {
            return Err("Inconsistent showdown".into());
        }
        let mut rows = vec![];
        let game = replay(r, |g, e| {
            if g.actor == seat {
                rows.push((Context::new(g), e))
            }
        })?;
        if !matches!(game.phase, Phase::Showdown | Phase::Fold) {
            return Err("Incomplete hand".into());
        }
        let observer = rank(r["observer"]["private_card"].s());
        let board = rank(r["board"].s());
        let mut prior = [0, 1, 2].map(|k| 2. - f64::from(k == observer) - f64::from(k == board));
        norm(&mut prior);
        let likelihood = |model: Expert| {
            let mut p = prior;
            for (c, e) in &rows {
                for (k, v) in p.iter_mut().enumerate() {
                    *v *= model.likelihood(c, k, *e)
                }
            }
            p
        };
        let decay = recency(1);
        let old = self.weight * decay;
        let w = if shown { 1. } else { 0.4 };
        self.weight = old + w;
        for (j, m) in f.iter().enumerate() {
            let nll = -likelihood(Expert::plain(m))
                .iter()
                .sum::<f64>()
                .max(1e-300)
                .ln();
            self.loss[j] = (self.loss[j] * old + nll * w) / self.weight
        }
        self.arch = if self.loss[1] <= self.loss[2] { 1 } else { 2 };
        let resp = if shown {
            [0, 1, 2].map(|k| f64::from(k == actual))
        } else {
            let mut p = likelihood(self.experts(f)[2]);
            norm(&mut p);
            let entropy = -p
                .iter()
                .filter(|&&v| v > 0.)
                .map(|v| v * v.ln())
                .sum::<f64>();
            self.hidden += 1;
            self.entropy += (entropy - self.entropy) / self.hidden as f64;
            p
        };
        self.model.hands += 1;
        self.hands += 1;
        self.effective = self.effective * decay + 1.;
        for (c, e) in rows {
            for (k, p) in resp.iter().enumerate() {
                self.model.add(&c, k, e, w * p)
            }
        }
        Ok(())
    }
}
#[derive(Default)]
pub struct Memory {
    pub targets: BTreeMap<String, Personal>,
    seen: HashSet<(String, usize)>,
    pub path: String,
    bytes: u64,
    foundation: String,
}
impl Memory {
    pub fn load(id: &str, foundation: &str, f: &Foundation) -> Result<Self> {
        let path = format!("PREDICTORS_MEMORY/{}", safe(id)?);
        let config = format!("{path}/config.json");
        let config = if Path::new(&config).exists() {
            J::read(&config)?
        } else {
            J::Null
        };
        let foundation = if config.null() {
            foundation
        } else {
            let original = config["foundation"].s();
            if original != foundation
                && fs::canonicalize(original).map_err(err)?
                    != fs::canonicalize(foundation).map_err(err)?
            {
                return Err("Predictor belongs to another foundation".into());
            }
            original
        };
        let mut m = Self {
            path,
            foundation: foundation.into(),
            ..Self::default()
        };
        let file = format!("{}/observer_games.jsonl", m.path);
        if Path::new(&file).exists() {
            let s = fs::read_to_string(file).map_err(err)?;
            m.bytes = s.len() as u64;
            for line in s.lines() {
                m.learn(f, &parse(line)?)?;
            }
        }
        Ok(m)
    }
    pub fn stats(&self) -> J {
        let mut targets = obj!();
        for (k, v) in &self.targets {
            targets[k] = v.stats()
        }
        obj!(
            "approved_hands" => self.seen.len(),
            "unique_game_ids" => self.seen.iter().map(|x|&x.0).collect::<HashSet<_>>().len(),
            "targets" => targets,
            "foundation" => self.foundation.as_str()
        )
    }
    pub fn learn(&mut self, f: &Foundation, r: &J) -> Result<bool> {
        let key = (r["game_id"].s().to_string(), r["target"]["seat"].u());
        if self.seen.contains(&key) {
            return Ok(false);
        }
        self.targets
            .entry(r["target"]["name"].s().into())
            .or_default()
            .learn(f, r)?;
        self.seen.insert(key);
        Ok(true)
    }
    pub fn import(&mut self, f: &Foundation, records: &[J]) -> Result<usize> {
        fs::create_dir_all(&self.path).map_err(err)?;
        let mut file = OpenOptions::new()
            .append(true)
            .read(true)
            .create(true)
            .open(format!("{}/observer_games.jsonl", self.path))
            .map_err(err)?;
        file.lock().map_err(err)?;
        if file.metadata().map_err(err)?.len() != self.bytes {
            return Err("Memory changed in another process. Reopen this predictor.".into());
        }
        let mut staged = Self {
            targets: self.targets.clone(),
            seen: self.seen.clone(),
            ..Self::default()
        };
        let mut data = String::new();
        let mut count = 0;
        for r in records {
            if staged.learn(f, r)? {
                data += &format!("{r}\n");
                count += 1
            }
        }
        fs::write(
            format!("{}/config.json", self.path),
            obj!("foundation"=>self.foundation.as_str()).to_string(),
        )
        .map_err(err)?;
        if let Err(e) = file
            .write_all(data.as_bytes())
            .and_then(|_| file.sync_data())
        {
            file.set_len(self.bytes).map_err(err)?;
            return Err(err(e));
        }
        self.targets = staged.targets;
        self.seen = staged.seen;
        self.bytes += data.len() as u64;
        fs::write(
            format!("{}/stats.json", self.path),
            self.stats().to_string(),
        )
        .map_err(err)?;
        Ok(count)
    }
}
impl Memory {
    pub fn has_id(&self, id: &str) -> bool {
        self.seen.iter().any(|(s, _)| s == id)
    }
}
