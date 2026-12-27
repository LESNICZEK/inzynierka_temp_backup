from copy import deepcopy


def public_state(game, copy_events=True):
    return {
        "game_id": game.game_id, "dealer": game.dealer, "actor": game.actor,
        "street": game.street, "board": game.board, "pot": game.pot,
        "stacks": list(game.stacks), "street_bets": list(game.street_bets),
        "contributions": list(game.contributed), "folded": list(game.folded),
        "participants": list(game.participants), "order": list(game.order),
        "events": deepcopy(game.events) if copy_events else game.events,
        "player_count": game.player_count,
    }


def hand_start_view(game, seat, copy_events=True):
    view = public_state(game, copy_events)
    view.update({"seat": seat, "nickname": game.names[seat],
                 "private_card": game.hole_cards[seat]})
    return view


def decision_view(game, copy_events=True):
    if game.complete or game.actor is None:
        raise ValueError("There is no decision to observe")
    seat = game.actor
    view = hand_start_view(game, seat, copy_events)
    view.update({
        "legal_actions": game.legal_actions(),
        "to_call": game.to_call(),
        "min_raise_to": game.min_raise_to(seat),
        "max_raise_to": game.max_raise_to(seat),
        "current_bet": game.current_bet,
        "raise_increment": game.raise_increment,
    })
    return view


def result_view(record, seat):
    player = next(player for player in record["players"] if player["seat"] == seat)
    return {"game_id": record["game_id"], "seat": seat,
            "nickname": player["name"], "final_stack": player["final_stack"],
            "net": player["net"], "result": deepcopy(record["result"]),
            "events": deepcopy(record["events"]), "board": record["board"]}


def redacted_record(record, observer_seat, target_seat, observer_card, role):
    if not record.get("finished_at") or not record.get("result"):
        raise ValueError("Only completed hands can be redacted")
    players = [player for player in record.get("players", [])
               if player.get("participated")]
    if record.get("player_count") != 2 or len(players) != 2:
        raise ValueError("Observer conversion currently supports exactly two players")
    seats = [player["seat"] for player in players]
    if observer_seat not in seats or target_seat not in seats or observer_seat == target_seat:
        raise ValueError("Observer and target must be different participants")
    observer = next(player for player in players if player["seat"] == observer_seat)
    target = next(player for player in players if player["seat"] == target_seat)
    showdown = record["result"].get("reason") == "showdown"
    shown = showdown and not target.get("folded", False)
    public_players = []
    for player in players:
        public_players.append({key: deepcopy(player[key]) for key in [
            "seat", "name", "kind", "bot_type", "starting_stack", "final_stack",
            "net", "folded", "contributed", "paid_out",
        ]})
    return {
        "schema": "leduc-observer/1", "game_id": record["game_id"],
        "started_at": record["started_at"], "finished_at": record["finished_at"],
        "variant": record["variant"], "dealer_button": record["dealer_button"],
        "player_count": 2, "players": public_players,
        "observer": {"seat": observer["seat"], "name": "Spectator" if role == "spectator"
                     else observer["name"], "private_card": observer_card, "role": role},
        "target": {"seat": target["seat"], "name": target["name"],
                   "kind": target["kind"], "bot_type": target["bot_type"],
                   "private_card": target["hole_cards"] if shown else None,
                   "revealed": shown},
        "board": record.get("board"), "events": deepcopy(record["events"]),
        "result": deepcopy(record["result"]),
    }


def observer_record(record, observer_seat):
    players = [player for player in record.get("players", [])
               if player.get("participated")]
    if len(players) != 2 or observer_seat not in [player["seat"] for player in players]:
        raise ValueError("Observer did not participate")
    observer = next(player for player in players if player["seat"] == observer_seat)
    target = next(player for player in players if player["seat"] != observer_seat)
    return redacted_record(record, observer_seat, target["seat"],
                           observer["hole_cards"], "participant")


def spectator_record(record, target_seat):
    players = [player for player in record.get("players", [])
               if player.get("participated")]
    if len(players) != 2 or target_seat not in [player["seat"] for player in players]:
        raise ValueError("Target did not participate")
    observer = next(player for player in players if player["seat"] != target_seat)
    return redacted_record(record, observer["seat"], target_seat, None, "spectator")
