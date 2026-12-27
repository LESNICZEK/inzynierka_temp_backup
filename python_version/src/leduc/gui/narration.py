from ..game import clockwise, effective_dealer


def card_text(card):
    if not card:
        return "?"
    suits = {"s": "♠", "h": "♥"}
    return card[0] + suits[card[1]]


def deal_lines(record):
    players = [player for player in record["players"] if player.get("participated", True)]
    dealer = effective_dealer(record, players)
    order = clockwise([player["seat"] for player in players], dealer)
    positions = {seat: "button" if index == 0 else f"button−{index}"
                 for index, seat in enumerate(reversed(order))}
    return [f"{player['name']} is dealt in on the {positions[player['seat']]}."
            for player in sorted(players, key=lambda player: order.index(player["seat"]))]


def event_line(event, record=None):
    return action_text(event) + search_time(event)


def search_time(item):
    if "search_ns" not in item:
        return ""
    return f'  ·  Search {item["search_ns"] / 1e9:.4f} s'


def action_text(event):
    if event.get("type") == "board_revealed":
        return "Public card: " + card_text(event["cards"][0]) + "."
    name = event["player_name"]
    action = event["action"]
    all_in = " (all-in)" if event.get("all_in") else ""
    if action == "check":
        return f"{name} checks."
    if action == "fold":
        return f"{name} folds."
    if action == "call":
        return f"{name} calls {event['paid']}{all_in}."
    if action == "bet":
        return f"{name} bets {event['to']}{all_in}."
    return f"{name} raises to {event['to']}{all_in}."


def result_lines(record):
    result = record["result"]
    lines = []
    for settlement in result.get("settlements", []):
        names = [record["players"][seat]["name"] for seat in settlement["winner_seats"]]
        if settlement["kind"] == "refund":
            seat = settlement["contributors"][0]
            lines.append(f"{record['players'][seat]['name']} receives a {settlement['amount']} refund.")
        elif names:
            lines.append(f"{' and '.join(names)} win {settlement['amount']} "
                         f"({settlement['kind'].replace('_', ' ')}).")
    if not result.get("settlements"):
        lines.append(f"{', '.join(result['winner_names'])} win {result['pot']}.")
    return lines


def record_state(record, event_count):
    players = record["players"]
    participants = [player for player in players if player.get("participated", True)]
    seats = [player["seat"] for player in participants]
    dealer = effective_dealer(record, participants)
    stacks = [0] * len(players)
    bets = [0] * len(players)
    folded = [False] * len(players)
    for player in players:
        seat = player["seat"]
        stacks[seat] = player["starting_stack"] - (1 if player in participants else 0)
    state = {"pot": len(participants), "board": None, "dealer": dealer,
             "order": clockwise(seats, dealer), "stacks": stacks,
             "street_bets": bets, "folded": folded, "actor": None,
             "street": "preflop", "participants": seats}
    for event in record["events"][:event_count]:
        if event.get("type") == "board_revealed":
            state["board"] = event["cards"][0]
            state["street"] = "postflop"
            state["street_bets"] = [0] * len(players)
            continue
        seat = event["player"]
        state["stacks"] = list(event["stacks_after"])
        state["street_bets"] = list(event["bets_after"])
        state["pot"] = event["pot_after"]
        state["street"] = "preflop" if event["round"] == "Preflop" else "postflop"
        folded[seat] = event["action"] == "fold"
    actions = [event for event in record["events"][:event_count]
               if event.get("type") == "action"]
    following = [event for event in record["events"][event_count:]
                 if event.get("type") == "action"]
    state["actor"] = following[0]["player"] if following else None
    state["last_event"] = actions[-1] if actions else None
    return state
