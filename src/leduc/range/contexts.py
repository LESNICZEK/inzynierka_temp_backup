from copy import deepcopy

from ..game import DECK, Game, clockwise, effective_dealer
from ..model_spec import RANGE_CALL_EDGES, RANGE_SPR_EDGES, size_bucket
from ..observations import decision_view
from ..tree.features import action_token

NON_HISTORY = ["street", "board_rank", "position", "facing",
               "call_to_pot_bucket", "spr_bucket", "raise_count",
               "last_aggressor", "preflop_aggressor", "preflop_closer", "can_raise"]
BACKOFF_FIELDS = [
    NON_HISTORY + ["history_full"], NON_HISTORY + ["history_last_3"],
    NON_HISTORY + ["history_last_2"], NON_HISTORY + ["history_last_1"], NON_HISTORY,
    ["street", "board_rank", "position", "facing", "raise_count", "call_to_pot_bucket"],
    ["street", "board_rank", "facing", "raise_count"],
    ["street", "position", "facing"], ["street", "facing"], ["street"], [],
]


def relative_histories(events, target, observer):
    tokens = [action_token(event, target, [observer]).replace("hero", "target").replace(
        "opp1", "observer") for event in events if event.get("type") == "action"]
    return {"history_full": "|".join(tokens) or "none",
            "history_last_3": "|".join(tokens[-3:]) or "none",
            "history_last_2": "|".join(tokens[-2:]) or "none",
            "history_last_1": "|".join(tokens[-1:]) or "none"}


def range_bucket(value, edges, labels, final):
    for edge, label in zip(edges, labels):
        if value <= edge:
            return label
    return final


def build_context(view, target, observer):
    events = view["events"]
    actions = [event for event in events if event.get("type") == "action"]
    preflop = [event for event in actions if event["round"] == "Preflop"]
    street = view["street"]
    current = [event for event in preflop if street == "preflop"] if street == "preflop" else [
        event for event in actions if event["round"] != "Preflop"]
    raises = [event for event in current if event["action"] in ("bet", "raise")]
    pot = max(1, view["pot"])
    to_call = view["to_call"]
    effective = min(view["stacks"][target], view["stacks"][observer])
    aggressive = [event for event in current if event["action"] in ("bet", "raise")]
    pre_aggressive = [event for event in preflop if event["action"] in ("bet", "raise")]
    def actor(events, none="none"):
        if not events:
            return none
        return "target" if events[-1]["player"] == target else "observer"
    context = {
        "street": street, "board_rank": view["board"][0] if view["board"] else "none",
        "position": "first" if view["order"].index(target) == 0 else "last",
        "facing": "yes" if to_call else "no",
        "call_to_pot_bucket": "zero" if not to_call else range_bucket(
            to_call / pot, RANGE_CALL_EDGES, ["(0,.25]", "(.25,.5]", "(.5,1]"], ">1"),
        "spr_bucket": range_bucket(effective / pot, RANGE_SPR_EDGES,
                                   ["0-1", "1-2", "2-4", "4-8"], "8+"),
        "raise_count": str(len(raises)) if len(raises) < 3 else "3+",
        "last_aggressor": actor(aggressive), "preflop_aggressor": actor(pre_aggressive),
        "preflop_closer": actor(preflop) if street == "postflop" else "none",
        "can_raise": "raise" in view["legal_actions"],
        "pot": view["pot"], "target_stack": view["stacks"][target],
        "observer_stack": view["stacks"][observer], "to_call": to_call,
        "current_bet": view["current_bet"], "min_raise_to": view["min_raise_to"],
        "max_raise_to": view["max_raise_to"],
    }
    context.update(relative_histories(events, target, observer))
    return context


def context_keys(context):
    return [tuple((field, context[field]) for field in fields) for fields in BACKOFF_FIELDS]


def legal_range_actions(view):
    actions = []
    if "fold" in view["legal_actions"]:
        actions.append("fold")
    actions.append("call" if view["to_call"] else "check")
    if "raise" in view["legal_actions"]:
        actions += ["raise"] if view["current_bet"] else ["bet"]
    return actions


def extract_server_contexts(record, target_seat, observer_seat):
    players = sorted([player for player in record["players"]
                      if player.get("participated", True)], key=lambda player: player["seat"])
    seats = {player["seat"]: index for index, player in enumerate(players)}
    target = seats[target_seat]
    observer = seats[observer_seat]
    game = Game([player["starting_stack"] for player in players],
                dealer=seats[effective_dealer(record, players)],
                hole_cards=[player["hole_cards"] for player in players],
                board=record.get("board") or next(card for card in DECK if card not in [
                    player["hole_cards"] for player in players]))
    rows = []
    for event in record["events"]:
        if event.get("type") != "action":
            continue
        view = decision_view(game)
        if view["seat"] == target:
            sized_event = deepcopy(event)
            sized_event["current_bet_before"] = view["current_bet"]
            sized_event["all_in"] = event.get(
                "all_in", event["stacks_after"][event["player"]] == 0 and event["paid"] > 0)
            rows.append({"context": build_context(view, target, observer),
                         "legal_actions": legal_range_actions(view),
                         "action": event["action"], "event": sized_event,
                         "rank": players[target]["hole_cards"][0]})
        if event["action"] == "fold":
            game.apply({"action": "fold"})
        elif event["action"] in ("check", "call", "check_call"):
            game.apply({"action": "check_call"})
        else:
            game.apply({"action": "raise", "target": event["to"]})
    return rows


def observer_contexts(record):
    target = record["target"]["seat"]
    observer = record["observer"]["seat"]
    participants = sorted(record["players"], key=lambda player: player["seat"])
    order = clockwise([target, observer], record["dealer_button"])
    stacks = [0] * (max(target, observer) + 1)
    bets = [0] * len(stacks)
    folded = [False] * len(stacks)
    for player in participants:
        stacks[player["seat"]] = player["starting_stack"] - 1
    events = []
    rows = []
    for event in record["events"]:
        if event.get("type") != "action":
            continue
        seat = event["player"]
        before = event.get("bets_before", bets)
        current = max(before)
        to_call = max(0, current - before[seat])
        legal = ["check_call"]
        if to_call:
            legal.insert(0, "fold")
        maximum = before[seat] + event["stacks_before"][seat]
        if maximum > current:
            legal.append("raise")
        view = {"events": list(events), "street": "preflop" if event["round"] == "Preflop" else "postflop",
                "board": record["board"] if event["round"] != "Preflop" else None,
                "pot": event["pot_before"], "stacks": event["stacks_before"],
                "order": order, "to_call": to_call, "legal_actions": legal,
                "current_bet": current, "min_raise_to": None,
                "max_raise_to": maximum}
        if seat == target:
            sized_event = deepcopy(event)
            sized_event["current_bet_before"] = current
            sized_event["all_in"] = event.get(
                "all_in", event["stacks_after"][seat] == 0 and event["paid"] > 0)
            rows.append({"context": build_context(view, target, observer),
                         "legal_actions": legal_range_actions(view),
                         "action": event["action"], "event": sized_event})
        events.append(event)
        bets = event["bets_after"]
        stacks = event["stacks_after"]
        if event["action"] == "fold":
            folded[seat] = True
    return rows
