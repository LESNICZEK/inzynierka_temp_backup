# Interface choices

## Decision explorer

| Considered layout | Strength | Cost |
|---|---|---|
| Compact outline with details only below selection | More branches fit on screen | Comparing a call and a raise requires repeated selection |
| Separate multi-line block for every node | Room for a whole explanation | Long paths separate siblings and make numeric comparison harder |
| Expandable table with explicit actor and aligned values | The decision, chance, EV and range are visible together | Very deep trees need horizontal scrolling |

The third layout keeps the original expandable tree. In the example archived hand, a reply reads “Dominik · call” followed by the next node, conditional chance, two EVs, pot, rank percentages and subtree size. A selected row has a tinted background. Green and red numbers retain explicit signs. Best and played have separate symbols. Pruned rows display a ceiling. Arrow keys move through visible branches. The sticky header and the detail area remain visible as the tree scrolls.

The table keeps action controls next to the felt and the feed below it. The prediction pane stays in place when hidden. The human can inspect action replies by hovering or focusing a range control. The history view separates the searchable list, replayed stacks and event prefix. Only completed server hands appear there.

## Manual desktop checks

1. Open a two-seat game with separate disposable predictor IDs. Check that the opposing card stays hidden until showdown and that a folded card stays hidden. Toggle predictions, preview a price and submit a legal bet.
2. Open History and filter for 87097bc1. Inspect the final ALMM decision. Expand bet 33 and select the call. The archived chance is 22.23%. Test Parent, Root and keyboard selection.
3. Scrub replay, play and pause, move between hands and inspect the timing labels. Approve a disposable observation twice and inspect its redacted record in memory.
4. Confirm the layout at 1360×850 and at the minimum window width. Check keyboard focus, table overflow and legibility under display scaling.
