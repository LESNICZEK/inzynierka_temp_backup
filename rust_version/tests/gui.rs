use leduc::json::Fields;
use leduc::{
    cli::Args,
    gui::App,
    json::{J, parse},
    session::stamp,
};
fn call(a: &mut App, s: &str) -> J {
    parse(&a.dispatch(s).unwrap()).unwrap()
}
#[test]
fn archived_history_and_memory() {
    let mut a = App::new(&Args(
        "gui --bots almm --bot-names ALMM --predictor ALMM --seed 41"
            .split_whitespace()
            .map(str::to_string)
            .collect(),
    ))
    .unwrap();
    let state = call(&mut a, r#"{"op":"state"}"#);
    assert!(state["players"][1]["hole_cards"].null());
    assert!(state["hide"].yes());
    assert!(a.dispatch(r#"{"op":"act","action":500}"#).is_err());
    assert!(
        !call(&mut a, r#"{"op":"forecast","amount":7}"#)
            .list()
            .is_empty()
    );
    let mem = call(&mut a, r#"{"op":"memory"}"#);
    assert!(mem["records"].list().len() >= 67);
    let log = call(&mut a, r#"{"op":"history"}"#);
    assert!(log.list().iter().any(|r| r["archive"].yes()));
    let tree = call(
        &mut a,
        r#"{"op":"trees","id":"87097bc1-9090-4d4b-95ef-345db94cbf1c"}"#,
    );
    assert_eq!(
        tree["trees"].list().last().unwrap()["selected"].s(),
        "bet 33"
    );
    assert!(a.dispatch(r#"{"op":"trees","id":"../x"}"#).is_err())
}
#[test]
fn isolated_gui_roundtrip() {
    let dir = format!("target/gui-test-{}", stamp());
    std::fs::create_dir_all(&dir).unwrap();
    let mut a = App::new(&Args(
        format!("gui --bots almm --seed 9 --stacks 22,22 --log {dir}/games.jsonl")
            .split_whitespace()
            .map(str::to_string)
            .collect(),
    ))
    .unwrap();
    let mut state = call(&mut a, r#"{"op":"state"}"#);
    while state["result"].null() {
        state = call(&mut a, r#"{"op":"act","action":0}"#)
    }
    let h = call(&mut a, r#"{"op":"history"}"#);
    assert_eq!(h.list().len(), 1);
    let trees = call(
        &mut a,
        &format!(r#"{{"op":"trees","id":{}}}"#, state["game_id"]),
    );
    assert!(
        trees["trees"][0]["children"]
            .list()
            .iter()
            .any(|c| c["played"].yes())
    );
    assert_ne!(
        state["game_id"],
        call(&mut a, r#"{"op":"restart"}"#)["game_id"]
    );
    std::fs::remove_dir_all(&dir).unwrap()
}
