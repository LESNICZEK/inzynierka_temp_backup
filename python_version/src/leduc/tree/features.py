import math
from copy import deepcopy

from .. import model_spec as spec
from ..game import DECK, Game, effective_dealer, hand_value
from ..observations import decision_view


def bucket(value, edges, final=None):
    for index, edge in enumerate(edges):
        if value <= edge:
            return str(edge).replace(".", "_")
    return final or f"{edges[-1]}+"


def stack_bucket(value):
    return bucket(value, spec.STACK_EDGES, "16+")


def raise_bucket(value):
    return bucket(value, spec.RAISE_TO_POT_EDGES, "2+")


def count_bucket(value, edges=(0, 1, 2)):
    if value <= 0:
        return "0"
    if value == 1:
        return "1"
    return "2+" if len(edges) == 3 else "3+"


def action_token(event, hero, opponents, bucket_name=spec.size_bucket):
    actor = "hero" if event["player"] == hero else f"opp{opponents.index(event['player']) + 1}"
    street = "preflop" if event["round"] == "Preflop" else "postflop"
    parts = [street, actor, event["action"]]
    if event["action"] in ("bet", "raise"):
        increment = event["to"] - event.get("current_bet_before", 0)
        ratio = increment / max(1, event["pot_before"])
        parts += [str(bool(event.get("all_in"))).lower(), bucket_name(ratio)]
    return ":".join(parts)


def histories(events, hero, opponents):
    tokens = [action_token(event, hero, opponents) for event in events
              if event.get("type") == "action"]
    preflop = [token for token in tokens if token.startswith("preflop:")]
    street = [token for token in tokens if token.startswith("postflop:")]
    if not street:
        street = preflop
    return {"history_full": "|".join(tokens) or "none",
            "preflop_line": "|".join(preflop) or "none",
            "street_line": "|".join(street) or "none",
            "history_last_2": "|".join(tokens[-2:]) or "none"}


def rank_weight(rank, raises):
    if raises == 0:
        return 1.0
    if raises == 1:
        return {"J": 0.7, "Q": 1.0, "K": 1.5}[rank]
    return {"J": 0.4, "Q": 1.0, "K": 2.0}[rank]


def heuristic_equity(hero_card, board, opponent_raises):
    known = {hero_card}
    if board:
        known.add(board)
    total = 0.0
    share = 0.0
    for opponent in DECK:
        if opponent in known:
            continue
        weight = rank_weight(opponent[0], opponent_raises)
        boards = [board] if board else [card for card in DECK
                                       if card not in known and card != opponent]
        for public in boards:
            hero_value = hand_value(hero_card, public)
            opponent_value = hand_value(opponent, public)
            result = 1.0 if hero_value > opponent_value else 0.0 if hero_value < opponent_value else 0.5
            share += weight * result
            total += weight
    return share / total


def aggressor(events, street, hero, opponents):
    aggressive = [event for event in events if event.get("type") == "action"
                  and event.get("action") in ("bet", "raise")
                  and ("preflop" if street == "preflop" else "postflop")
                  == ("preflop" if event["round"] == "Preflop" else "postflop")]
    if not aggressive:
        return "none"
    player = aggressive[-1]["player"]
    return "hero" if player == hero else "opponent"


def build_features(view):
    hero = view["seat"]
    order = view["order"]
    opponents = [seat for seat in order if seat != hero]
    events = view["events"]
    actions = [event for event in events if event.get("type") == "action"]
    preflop_actions = [event for event in actions if event["round"] == "Preflop"]
    street_actions = [event for event in actions
                      if (event["round"] == "Preflop") == (view["street"] == "preflop")]
    raises = [event for event in street_actions if event["action"] in ("bet", "raise")]
    opponent_raises = sum(event["action"] in ("bet", "raise")
                          for event in actions if event["player"] != hero)
    opponent_prior_raises = sum(event["action"] in ("bet", "raise")
                                for event in actions if event["player"] == opponents[0])
    pot = max(1, view["pot"])
    hero_stack = view["stacks"][hero]
    live_opponents = [seat for seat in opponents if not view["folded"][seat]]
    effective = min([hero_stack] + [view["stacks"][seat] for seat in live_opponents])
    to_call = view["to_call"]
    current = view["current_bet"]
    max_raise = view["max_raise_to"]
    max_increment = max_raise - current
    min_increment = view["raise_increment"]
    last_raise = view["raise_increment"]
    call_price = to_call / max(1, pot + to_call)
    bet_to_pot = to_call / pot
    spr = effective / pot
    equity = heuristic_equity(view["private_card"], view["board"], opponent_prior_raises)
    position = "first" if order.index(hero) == 0 else "last"
    raise_count = len(raises)
    if not to_call:
        bet_level = "not_facing_bet"
    else:
        bet_level = ["opening_bet", "2-bet", "3-bet"][raise_count] if raise_count < 3 else "4-bet_plus"
    preflop_pot = pot if view["street"] == "preflop" else max(
        [event["pot_after"] for event in preflop_actions] or [len(view["participants"])])
    numeric = {
        "pot": pot, "hero_stack": hero_stack,
        "opp1_stack": view["stacks"][opponents[0]], "opp2_stack": 0,
        "spr": spr, "bet_to_pot": bet_to_pot, "call_price": call_price,
        "preflop_pot": preflop_pot, "equity": equity,
        "opponent_raises": opponent_raises, "num_opponents": len(opponents),
        "effective_stack": effective, "effective_stack_to_pot": spr,
        "hero_stack_to_pot": hero_stack / pot,
        "opp1_stack_to_pot": view["stacks"][opponents[0]] / pot,
        "opp2_stack_to_pot": 0, "opponent_bet_fraction": bet_to_pot,
        "pot_odds": call_price, "min_raise_increment": min_increment,
        "max_raise_increment": max_increment,
        "min_raise_increment_to_pot": min_increment / pot,
        "max_raise_increment_to_pot": max_increment / pot,
        "raise_count_this_street": raise_count,
        "preflop_action_count": len(preflop_actions),
        "dealer_distance": order.index(hero), "last_raise_size": last_raise,
        "last_raise_size_to_pot": last_raise / pot, "ante": 1,
    }
    board_rank = view["board"][0] if view["board"] else "none"
    strength = spec.hand_strength(view["private_card"][0], board_rank)
    categorical = {
        "street": view["street"], "private_rank": view["private_card"][0],
        "board_rank": board_rank,
        "position": position, "bet_level": bet_level,
        "last_aggressor": aggressor(events, view["street"], hero, opponents),
        "preflop_aggressor": aggressor(events, "preflop", hero, opponents),
        "preflop_closer": "none" if view["street"] == "preflop" or not preflop_actions
        else "hero" if preflop_actions[-1]["player"] == hero else "opponent",
        "num_active": sum(not folded for folded in view["folded"]),
        "made_pair": strength == "nuts", "hand_strength": strength,
        "opp1_position": "first" if order.index(opponents[0]) == 0 else "last",
        "opp2_position": "none", "spr_bucket": stack_bucket(spr),
        "equity_bucket": bucket(equity, spec.EQUITY_EDGES, ".8-1"),
        "call_price_bucket": bucket(call_price, spec.CALL_PRICE_EDGES, ".67+"),
        "bet_to_pot_bucket": "zero" if not bet_to_pot else bucket(
            bet_to_pot, spec.BET_TO_POT_EDGES, "2+"),
        "hero_stack_to_pot_bucket": stack_bucket(hero_stack / pot),
        "opp1_stack_to_pot_bucket": stack_bucket(view["stacks"][opponents[0]] / pot),
        "opp2_stack_to_pot_bucket": "none", "pot_bucket": bucket(pot, spec.POT_EDGES, "128+"),
        "min_raise_to_pot_bucket": raise_bucket(min_increment / pot),
        "max_raise_to_pot_bucket": raise_bucket(max_increment / pot),
        "opponent_raises_bucket": count_bucket(opponent_raises),
        "raise_count_street_bucket": str(raise_count) if raise_count < 3 else "3+",
        "preflop_actions_bucket": (["0-1", "2-3", "4-5"][len(preflop_actions) // 2]
                                   if len(preflop_actions) < 6 else "6+"),
        "num_opponents_bucket": str(len(opponents)),
        "can_fold": to_call > 0, "can_raise": "raise" in view["legal_actions"],
        "dealer_distance_bucket": str(order.index(hero)) if order.index(hero) < 3 else "3+",
        "last_raise_to_pot_bucket": raise_bucket(last_raise / pot),
    }
    categorical.update(histories(events, hero, opponents))
    row = {name: str(categorical[name]) for name in
           spec.ORIGINAL_CATEGORICAL + spec.HISTORY_FEATURES}
    row.update({name: float(numeric[name]) for name in spec.ORIGINAL_NUMERIC})
    if not all(math.isfinite(row[name]) for name in spec.ORIGINAL_NUMERIC):
        raise ValueError("Non-finite feature")
    return row


def extract_record_rows(record, target_seat=None):
    if record.get("player_count") != 2:
        raise ValueError("Tree training accepts initially heads-up records only")
    players = sorted([player for player in record["players"]
                      if player.get("participated", True)], key=lambda player: player["seat"])
    seat_map = {player["seat"]: index for index, player in enumerate(players)}
    target_seat = seat_map.get(target_seat)
    game = Game([player["starting_stack"] for player in players],
                dealer=seat_map[effective_dealer(record, players)],
                hole_cards=[player["hole_cards"] for player in players],
                board=record.get("board") or next(
                    card for card in DECK
                    if card not in [player["hole_cards"] for player in players]),
                names=[player["name"] for player in players])
    rows = []
    for original in record["events"]:
        event = deepcopy(original)
        if "player" in event:
            event["player"] = seat_map[event["player"]]
        if event.get("type") != "action":
            continue
        if target_seat is None or event["player"] == target_seat:
            view = decision_view(game)
            row = build_features(view)
            action = event["action"]
            row["target"] = {"fold": "fold", "check": "continue", "call": "continue",
                             "check_call": "continue", "bet": "raise", "raise": "raise"}[action]
            row["game_id"] = record["game_id"]
            if action in ("bet", "raise"):
                ratio = ((event["to"] - game.current_bet) / max(1, event["pot_before"]))
                all_in = event.get("all_in", event["stacks_after"][event["player"]] == 0)
                row["size_target"] = spec.size_outcome(ratio, all_in)
                row["size_ratio"] = ratio
            rows.append(row)
        if event["action"] == "fold":
            game.apply({"action": "fold"})
        elif event["action"] in ("check", "call", "check_call"):
            game.apply({"action": "check_call"})
        else:
            game.apply({"action": "raise", "target": event["to"]})
    return rows
