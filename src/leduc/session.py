from .observations import decision_view, hand_start_view, result_view


def play_hand(game, players, writer=None, on_update=None, on_decision=None,
              max_actions=500):
    for seat in game.participants:
        players[seat].start_hand(hand_start_view(game, seat))
    actions = 0
    while not game.complete:
        if actions >= max_actions:
            raise RuntimeError("Action guard stopped an unfinished hand")
        view = decision_view(game)
        if on_decision:
            on_decision(view)
        action = players[game.actor].choose_action(view)
        game.apply(action)
        actions += 1
        if on_update:
            on_update(game)
    record = game.server_record()
    for seat in game.participants:
        players[seat].end_hand(result_view(record, seat))
    if writer:
        writer(record)
    return record
