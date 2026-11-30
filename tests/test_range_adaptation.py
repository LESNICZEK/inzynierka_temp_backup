import math

from leduc import model_spec as spec
from leduc.game import Game
from leduc.observations import observer_record
from leduc.range.adapt import fit_personal, responsibilities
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
    expected = {0: (1, 0, 0), 5: (0.5, 0.5, 0), 35: (0.0625, 0.4375, 0.5)}
    for count, values in expected.items():
        weights = spec.blend_weights(count)
        actual = (weights["population"], weights["archetype"], weights["personal"])
        assert all(math.isclose(one, two) for one, two in zip(actual, values))
    assert spec.blend_weights(10)["personal"] == 0
    assert spec.blend_weights(11)["personal"] > 0


def test_recency_half_life_exact():
    assert [spec.recency_weight(age) for age in [0, 30, 60, 90]] == [1, 0.5, 0.25, 0.125]


def test_hidden_folds_have_soft_responsibilities_and_change_counts():
    record = observed("Js", False)
    model = CountModel()
    response, rows = responsibilities(model, record)
    assert math.isclose(sum(response.values()), 1)
    assert all(0 < value < 1 for value in response.values())
    personal, diagnostics = fit_personal([record], model, max_iterations=3)
    empty = CountModel()
    assert personal.counts != empty.counts
    assert all(item["responsibilities"] != {"J": 1.0, "Q": 0.0, "K": 0.0}
               for item in diagnostics["hands"])
    assert len(diagnostics["likelihood_trace"]) >= 2


def test_showdown_is_hard_label_and_import_order_deterministic():
    shown = observed("Ks", True, "b")
    hidden = observed("Js", False, "a")
    response, _ = responsibilities(CountModel(), shown)
    assert response == {"J": 0.0, "Q": 0.0, "K": 1.0}
    one, _ = fit_personal([shown, hidden], CountModel(), max_iterations=2)
    two, _ = fit_personal([hidden, shown], CountModel(), max_iterations=2)
    assert one.counts == two.counts


def test_low_identification_retains_uncertainty():
    _, diagnostics = fit_personal([observed()], CountModel(), max_iterations=2)
    response = diagnostics["hands"][-1]["responsibilities"]
    assert max(response.values()) < 0.95
