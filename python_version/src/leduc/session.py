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
        player = players[game.actor]
        action = player.choose_action(view)
        seq = len(game.events)
        game.apply(action)
        # apply() may also append a board reveal.
        if hasattr(player, "search_ns"):
            game.events[seq].update(search_ns=player.search_ns,
                                    search_seconds=f"{player.search_ns / 1e9:.4f}")
        actions += 1
        if on_update:
            on_update(game)
    record = game.server_record()
    for seat in game.participants:
        players[seat].end_hand(result_view(record, seat))
    if writer:
        writer(record)
    return record
