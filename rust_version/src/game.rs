use crate::json::Fields;
use crate::{Result, json::J};
pub const CARDS: [&str; 6] = ["Js", "Jh", "Qs", "Qh", "Ks", "Kh"];
pub const R: [&str; 3] = ["J", "Q", "K"];
pub fn rank(c: &str) -> usize {
    R.iter().position(|k| c.starts_with(k)).unwrap_or(3)
}
pub fn strength(k: usize, b: usize) -> &'static str {
    if b == 3 {
        "preflop"
    } else if k == b {
        "nuts"
    } else if k == 2 || k == 1 && b == 2 {
        "strong"
    } else {
        "weak"
    }
}
pub fn value(k: usize, b: usize) -> usize {
    if k == b { 3 } else { k }
}
pub const FOLD: i32 = -1;
pub const CALL: i32 = 0;
pub const ACTIONS: [&str; 5] = ["fold", "check", "call", "bet", "raise"];
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Phase {
    Play,
    Board,
    Fold,
    Showdown,
}
#[derive(Clone, Copy, Debug)]
pub struct Event {
    pub actor: usize,
    pub post: bool,
    pub kind: usize,
    pub target: i32,
    pub paid: i32,
    pub current: i32,
    pub pot: i32,
    pub all: bool,
}
impl Event {
    pub fn name(&self) -> String {
        let mut s = ACTIONS[self.kind].to_string();
        if self.target > 0 {
            s += &format!(" {}", self.target)
        }
        if self.all {
            s += " all-in"
        }
        s
    }
    pub fn ratio(&self) -> f64 {
        (self.target - self.current) as f64 / self.pot as f64
    }
    pub fn from(e: &J) -> i32 {
        match e["action"].s() {
            "fold" => FOLD,
            "check" | "call" => CALL,
            _ => e["to"].i(),
        }
    }
}
// A betting state never contains hole cards or a future board.
#[derive(Clone, Debug)]
pub struct Game {
    pub start: Vec<i32>,
    pub stack: Vec<i32>,
    pub bets: Vec<i32>,
    pub folded: Vec<bool>,
    pub dealer: usize,
    pub actor: usize,
    pub current: i32,
    pub increment: i32,
    pub board: usize,
    pub phase: Phase,
    pub events: Vec<Event>,
    need: u8,
    rights: u8,
}
impl Game {
    pub fn new(start: Vec<i32>, dealer: usize) -> Result<Self> {
        let n = start.len();
        if !(2..=3).contains(&n)
            || start.iter().any(|x| !(0..=10000000).contains(x))
            || start.iter().filter(|&&s| s > 0).count() < 2
            || start.get(dealer).copied().unwrap_or(0) == 0
        {
            return Err("Need two or three funded participants and a funded dealer".into());
        }
        let mut g = Game {
            stack: start.iter().map(|x| (x - 1).max(0)).collect(),
            folded: start.iter().map(|&x| x == 0).collect(),
            start,
            bets: vec![0; n],
            dealer,
            actor: dealer,
            current: 0,
            increment: 2,
            board: 3,
            phase: Phase::Play,
            events: vec![],
            need: 0,
            rights: 0,
        };
        g.need = g.wagerers();
        g.rights = g.need;
        g.advance(dealer);
        Ok(g)
    }
    pub fn seats(&self) -> std::ops::Range<usize> {
        0..self.start.len()
    }
    pub fn order(&self) -> impl Iterator<Item = usize> {
        let n = self.start.len();
        let d = self.dealer;
        (1..=n).map(move |i| (i + d) % n)
    }
    pub fn paid(&self, i: usize) -> i32 {
        self.start[i] - self.stack[i]
    }
    pub fn pot(&self) -> i32 {
        self.seats().map(|i| self.paid(i)).sum()
    }
    pub fn call(&self) -> i32 {
        self.current - self.bets[self.actor]
    }
    pub fn high(&self, i: usize) -> i32 {
        self.bets[i] + self.stack[i]
    }
    pub fn low(&self) -> i32 {
        (self.current + self.increment).min(self.high(self.actor))
    }
    fn wagerers(&self) -> u8 {
        self.seats()
            .filter(|&i| !self.folded[i] && self.stack[i] > 0)
            .map(|i| 1 << i)
            .sum()
    }
    pub fn can_raise(&self) -> bool {
        self.phase == Phase::Play
            && self.rights & (1 << self.actor) != 0
            && self.wagerers().count_ones() > 1
            && self.high(self.actor) > self.current
    }
    fn advance(&mut self, after: usize) {
        if self.folded.iter().filter(|&&x| !x).count() == 1 {
            self.phase = Phase::Fold
        } else if self.need == 0 {
            self.phase = if self.board == 3 {
                Phase::Board
            } else {
                Phase::Showdown
            }
        } else {
            self.actor = (1..=self.start.len())
                .map(|i| (i + after) % self.start.len())
                .find(|&i| self.need & (1 << i) != 0)
                .unwrap()
        }
    }
    pub fn reveal(&mut self, b: usize) {
        assert!(self.phase == Phase::Board && b < 3);
        self.board = b;
        self.need = self.wagerers();
        self.rights = self.need;
        if self.need.count_ones() < 2 {
            self.phase = Phase::Showdown;
            return;
        }
        self.phase = Phase::Play;
        self.current = 0;
        self.increment = 4;
        self.bets.fill(0);
        self.advance(self.dealer)
    }
    pub fn apply(&mut self, a: i32) -> Result<Event> {
        let i = self.actor;
        let call = self.call();
        if self.phase != Phase::Play
            || a < FOLD
            || a == FOLD && call == 0
            || a > 0 && (!self.can_raise() || !(self.low()..=self.high(i)).contains(&a))
        {
            return Err("Illegal action or raise target".into());
        }
        let paid = match a {
            FOLD => 0,
            CALL => call.min(self.stack[i]),
            _ => a - self.bets[i],
        };
        let kind = match a {
            FOLD => 0,
            CALL if call == 0 => 1,
            CALL => 2,
            _ if self.current == 0 => 3,
            _ => 4,
        };
        let e = Event {
            actor: i,
            kind,
            post: self.board != 3,
            target: a,
            paid,
            pot: self.pot(),
            current: self.current,
            all: paid > 0 && paid == self.stack[i],
        };
        self.stack[i] -= paid;
        self.bets[i] += paid;
        self.need &= !(1 << i);
        self.rights &= !(1 << i);
        if a == FOLD {
            self.folded[i] = true
        }
        if a > 0 {
            let others = self.wagerers() & !(1 << i);
            if a - self.current >= self.increment {
                self.increment = a - self.current;
                self.need = others;
                self.rights = others
            } else {
                self.need |= others
            }
            self.current = a
        }
        self.events.push(e);
        self.advance(i);
        Ok(e)
    }
    pub fn settle(&self, cards: &[usize], names: &[String]) -> J {
        let mut levels: Vec<_> = self
            .seats()
            .map(|i| self.paid(i))
            .filter(|&x| x > 0)
            .collect();
        levels.sort();
        levels.dedup();
        let mut last = 0;
        let mut stacks = self.stack.clone();
        let mut winners = vec![];
        let mut pots = vec![];
        for l in levels {
            let contributors: Vec<_> = self.seats().filter(|&i| self.paid(i) >= l).collect();
            let amount = (l - last) * contributors.len() as i32;
            let eligible: Vec<_> = self
                .order()
                .filter(|&i| !self.folded[i] && (self.phase == Phase::Fold || self.paid(i) >= l))
                .collect();
            let refund = contributors.len() == 1;
            let best = eligible.iter().map(|&i| value(cards[i], self.board)).max();
            let recipients = if refund {
                contributors.clone()
            } else {
                eligible
                    .iter()
                    .copied()
                    .filter(|&i| Some(value(cards[i], self.board)) == best)
                    .collect()
            };
            let count = recipients.len() as i32;
            let odd = amount % count;
            for (j, &i) in recipients.iter().enumerate() {
                stacks[i] += amount / count + i32::from((j as i32) < odd);
                if !refund {
                    winners.push(i)
                }
            }
            pots.push(obj!(
                "level" => l,
                "amount" => amount,
                "contributors" => contributors,
                "eligible_seats" => eligible,
                "winner_seats" => if refund{vec![]}else{recipients.clone()},
                "odd_chip_recipients" => recipients[..odd as usize].to_vec(),
                "kind" => if refund{"refund"}else if last==0{"main_pot"}else{"side_pot"}
            ));
            last = l
        }
        winners.sort();
        winners.dedup();
        obj!(
            "pot" => self.pot(),
            "reason" => if self.phase==Phase::Fold{"fold"}else{"showdown"},
            "winner_names" => winners.iter().map(|&i|names[i].clone()).collect::<Vec<_>>(),
            "winner_seats" => winners,
            "payoffs" => self.seats().map(|i|stacks[i]-self.start[i]).collect::<Vec<_>>(),
            "final_stacks" => stacks,
            "settlements" => pots
        )
    }
}
