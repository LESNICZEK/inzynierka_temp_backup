import math

from leduc import model_spec as spec
from leduc.game import Game
from leduc.observations import observer_record
from leduc.range.adapt import learn_hand, responsibilities
from leduc.range.model import CountModel


def observed(target="Js", shown=False, game_id="game"):
    game = Game([20, 20], dealer=0, hole_cards=["Qh", target], board="Kh",
                names=["Observer", "Target"])
    if shown:
        while not game.complete:
            game.apply({"action": "check_call"})
    else:
        game.apply({"action": "raise", "target": 2})
        game.apply({"action": "fold"})
    record = observer_record(game.server_record(), 0)
    record["game_id"] = game_id
    return record


def test_blend_table_and_personal_start():
    expected = {0: (1, 0, 0), 10: (0.5, 0.5, 0), 60: (1 / 14, 3 / 7, 0.5)}
    for count, values in expected.items():
        weights = spec.blend_weights(count)
        actual = (weights["population"], weights["archetype"], weights["personal"])
        assert all(math.isclose(one, two) for one, two in zip(actual, values))
    assert spec.blend_weights(15)["personal"] == 0
    assert spec.blend_weights(16)["personal"] > 0
    assert spec.blend_weights(61)["personal"] > .5


def test_recency_half_life_exact():
    assert [spec.recency_weight(age) for age in [0, 150, 300, 450]] == [1, 0.5, 0.25, 0.125]


def test_hidden_folds_have_soft_responsibilities_and_change_counts():
    record = observed("Js", False)
    model = CountModel()
    response, rows = responsibilities(model, record)
    assert math.isclose(sum(response.values()), 1)
    assert all(0 < value < 1 for value in response.values())
    data = {}
    learn_hand(data, experts(), record)
    for rank, probability in response.items():
        counts = data["model"].rank_counts("10", "()", rank)
        assert math.isclose(counts["bet"], 0.4 * probability)
    assert data["evidence_weight"] == 0.4
    assert data["hand_count"] == 1


def experts():
    return {name: CountModel() for name in ("population", "Dominik", "heuristic")}


def test_showdown_is_hard_label_and_import_order_deterministic():
    shown = observed("Ks", True, "b")
    hidden = observed("Js", False, "a")
    response, rows = responsibilities(CountModel(), shown)
    assert response == {"J": 0.0, "Q": 0.0, "K": 1.0}
    one, two = {}, {}
    for data in (one, two):
        foundation = experts()
        learn_hand(data, foundation, shown)
        assert data["evidence_weight"] == 1
        counts = data["model"].rank_counts("10", "()", "K")
        assert counts["check"] == 1
        assert data["model"].rank_counts("10", "()", "nuts")["check"] == 1
        learn_hand(data, foundation, hidden)
    assert one["model"].counts == two["model"].counts


def test_low_identification_retains_uncertainty():
    response, _ = responsibilities(CountModel(), observed())
    assert max(response.values()) < 0.95


def test_older_soft_labels_only_decay_and_foundation_stays_fixed():
    data = {}
    foundation = experts()
    learn_hand(data, foundation, observed())
    model = data["model"]
    old = model.rank_counts("10", "()", "J")["bet"]
    for i in range(150):
        learn_hand(data, foundation, observed("Ks", True, str(i)))
    assert math.isclose(model.rank_counts("10", "()", "J")["bet"], old / 2)
    assert all(not expert.counts for expert in foundation.values())
    assert data["weights"] == spec.blend_weights(151)


def test_archetype_follows_a_change_of_style_without_losing_personal_counts():
    foundation = experts()
    aggressive = observed()
    passive = observed("Ks", True)
    _, rows = responsibilities(CountModel(), aggressive)
    context = rows[0]["context"]
    for rank in "JQK":
        foundation["Dominik"].add(context, rank, "bet", weight=10)
        foundation["heuristic"].add(context, rank, "check", weight=10)

    data = {}
    for i in range(30):
        learn_hand(data, foundation, dict(aggressive, game_id=str(i)))
    assert data["archetype"] == "Dominik"
    for i in range(30, 60):
        learn_hand(data, foundation, dict(passive, game_id=str(i)))
    assert data["archetype"] == "heuristic"
    assert data["model"].rank_counts("10", "()", "J")["bet"] > 0


def test_hidden_postflop_labels_keep_mass_and_preflop_counts():
    game = Game([30, 30], dealer=0, hole_cards=["Kh", "Js"], board="Qh")
    for _ in range(3):
        game.apply({"action": "check_call"})
    game.apply({"action": "raise", "target": 4})
    game.apply({"action": "fold"})
    record = observer_record(game.server_record(), 0)
    data = {}
    learn_hand(data, experts(), record)
    model = data["model"]
    get_counts = model.rank_counts
    assert record["target"]["private_card"] is None
    for rank, label in zip("JQK", ["weak", "nuts", "strong"]):
        pre = get_counts("10", "()", rank)["check"]
        post = get_counts("10", "()", label)
        assert math.isclose(pre, post["check"])
        # Facing a bet adds two backoff levels in v4.
        assert math.isclose(pre, get_counts("12", "()", label)["fold"])
    mass = sum(get_counts("12", "()", label)["fold"] for label in ["weak", "nuts", "strong"])
    assert math.isclose(mass, spec.NON_SHOWDOWN_WEIGHT)
