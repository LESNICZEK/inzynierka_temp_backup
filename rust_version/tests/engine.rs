use leduc::json::Fields;
use leduc::{
    DEFAULT,
    almm::*,
    game::*,
    json::{J, parse},
    memory::*,
    model::*,
    session::*,
};

#[test]
fn short_raise_cannot_reopen() {
    let mut g = Game::new(vec![8, 100, 100], 0).unwrap();
    g.apply(6).unwrap();
    g.apply(CALL).unwrap();
    assert_eq!(g.low(), 7);
    g.apply(7).unwrap();
    assert!(!g.can_raise());
    assert!(g.apply(14).is_err());
    g.apply(CALL).unwrap();
    g.apply(CALL).unwrap();
    assert_eq!(g.phase, Phase::Board);
    g.reveal(0);
    assert_eq!(g.low(), 4);
}
#[test]
fn refund_and_side_pot() {
    let mut g = Game::new(vec![12, 5, 20], 2).unwrap();
    g.apply(11).unwrap();
    g.apply(CALL).unwrap();
    g.apply(CALL).unwrap();
    g.reveal(1);
    let j = g.settle(&[2, 1, 0], &["K".into(), "Q".into(), "J".into()]);
    assert_eq!(j["final_stacks"], J::from([14, 15, 8]));
    assert_eq!(j["settlements"][1]["kind"].s(), "side_pot");
    let mut g = Game::new(vec![100, 4], 1).unwrap();
    g.apply(90).unwrap();
    let c = Context::new(&g);
    assert_eq!(c.odds, 40);
    assert_eq!(c.price, 3. / 8.);
    g.apply(CALL).unwrap();
    g.reveal(2);
    let j = g.settle(&[1, 2], &["A".into(), "B".into()]);
    assert_eq!(j["payoffs"], J::from([-4, 4]));
    assert_eq!(j["settlements"][1]["amount"].i(), 87);
}
#[test]
fn hands_conserve_chips() {
    for n in [2, 3] {
        let policies: Vec<_> = (0..n)
            .map(|i| Policy::new(&i.to_string(), "heuristic").unwrap())
            .collect();
        for i in 0..250 {
            let mut h = Hand::new(Deal::spot(4, i, n), &policies, i as u64).unwrap();
            h.run(
                &policies,
                &Foundation::default(),
                &Personal::default(),
                false,
            )
            .unwrap();
            let j = h.record(&policies, false);
            assert_eq!(
                j["result"]["payoffs"].list().iter().map(J::i).sum::<i32>(),
                0
            );
            assert_eq!(replay(&j, |_, _| {}).unwrap().stack, h.g.stack);
            if n == 2 {
                let o = redact(&j, 0, false).unwrap();
                assert!(o["players"][1]["hole_cards"].null());
                if h.g.phase == Phase::Fold {
                    assert!(o["target"]["private_card"].null())
                }
                assert!(redact(&j, 0, true).unwrap()["observer"]["private_card"].null())
            }
        }
    }
}
#[test]
fn feasible_boards_and_pruning() {
    let f = load(DEFAULT).unwrap();
    let p = Personal::default();
    let mut s = Search::new(&f, &p, 1, "Qs", true);
    s.exact = true;
    let mut g = Game::new(vec![14, 15], 0).unwrap();
    let d = s.decide(&g, "Qs", "O");
    s.prune = false;
    let full = s.decide(&g, "Qs", "O");
    assert_eq!(d.action, full.action);
    assert!((d.ev - full.ev).abs() < 1e-8);
    g.apply(CALL).unwrap();
    g.apply(CALL).unwrap();
    let options = s.outcomes(&g, [[0., 1., 0.], [0.; 3], [0.; 3]], 2);
    assert_eq!(options.len(), 2);
    for (k, prob, _) in options {
        assert_ne!(k, 1);
        assert_eq!(prob, 0.5)
    }
}
#[test]
fn all_physical_deals_have_correct_terminal_ev() {
    let f = Foundation::default();
    let p = Personal::default();
    let names = ["A".into(), "B".into()];
    for (i, &own) in CARDS.iter().enumerate() {
        for j in 0..6 {
            for b in 0..6 {
                if i == j || i == b || j == b {
                    continue;
                }
                let mut g = Game::new(vec![11, 19], 1).unwrap();
                g.apply(10).unwrap();
                g.apply(CALL).unwrap();
                g.reveal(b / 2);
                let net = g.settle(&[i / 2, j / 2], &names)["payoffs"][0].n();
                let search = Search::new(&f, &p, 0, own, false);
                let mut belief = [[0.; 3]; 3];
                belief[0][j / 2] = 1.;
                assert_eq!(search.quality(&g, &belief), 11. + net)
            }
        }
    }
}
#[test]
fn unicode_log() {
    let j = parse(r#"{"who":"Dómi\u006eik \ud83c\udcc1","array":[null,2,true]}"#).unwrap();
    assert_eq!(j["who"].s(), "Dóminik 🃁");
    assert_eq!(parse(&j.to_string()).unwrap(), j);
    assert!(parse("{broken").is_err())
}
