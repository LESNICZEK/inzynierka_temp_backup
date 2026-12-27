use leduc::json::Fields;
use leduc::{almm::*, game::*, memory::*, model::*, *};
#[test]
fn hero_call() {
    let f = load(DEFAULT).unwrap();
    let mut p = Personal::default();
    let mut g = Game::new(vec![100, 100], 0).unwrap();
    for a in [3, 10, 0] {
        g.apply(a).unwrap();
    }
    g.reveal(0);
    for (n, line) in std::fs::read_to_string("tests/approved.jsonl")
        .unwrap()
        .lines()
        .enumerate()
    {
        p.learn(&f, &json::parse(line).unwrap()).unwrap();
        if let Some((_, bet, ev)) = [(40, 33, 4.87325), (41, 10, 3.08524), (67, 5, 1.80485)]
            .into_iter()
            .find(|x| x.0 == n + 1)
        {
            let s = Search::new(&f, &p, 1, "Qs", true);
            let d = s.decide(&g, "Qs", "Dominik");
            let (king, call_k, bluff_ev) = match n + 1 {
                40 => (0.87341049, 0.247991, 4.87325),
                41 => (0.87474371, 0.391527, -0.89118),
                _ => (0.88450112, 0.451297, -3.81051),
            };
            let b = s.infer(&g).belief;
            let mut next = g.clone();
            next.apply(33).unwrap();
            let pred = s.forecast(&next, b);
            assert!((ranks(&b)[2] - king).abs() < 1e-7);
            assert!((pred[2][2] - call_k).abs() < 1e-6);
            let mut full = Search::new(&f, &p, 1, "Qs", true);
            full.prune = false;
            let tree = full.decide(&g, "Qs", "Dominik").tree;
            let bluff = tree["children"]
                .list()
                .iter()
                .find(|c| c["move"].s() == "bet 33")
                .unwrap();
            assert!((bluff["value"].n() - 89. - bluff_ev).abs() < 1e-5);
            assert_eq!(d.action, bet);
            assert!((d.ev - ev).abs() < 0.00001)
        }
    }
    assert_eq!(p.hands, 67)
}
#[test]
fn matched_rotations() {
    use session::*;
    let f = load(DEFAULT).unwrap();
    let deals = json::J::read("tests/deals.json").unwrap();
    let mut policies = [
        Policy::new("ALMM", "almm").unwrap(),
        Policy::new("Tree", "tree:DominikOctober").unwrap(),
    ];
    let mut scores = vec![];
    for d in deals.list() {
        for i in 0..2 {
            let mut hand = Hand::new(Deal::read(d, 2).unwrap(), &policies, 42).unwrap();
            hand.run(&policies, &f, &Personal::default(), false)
                .unwrap();
            println!(
                "{:?}",
                hand.g.events.iter().map(|e| e.name()).collect::<Vec<_>>()
            );
            scores.push(hand.result["payoffs"][i].i());
            policies.swap(0, 1)
        }
    }
    assert_eq!(scores, [1, -11, 32, -3, 20, -3, 0, 0, 0, 0])
}
