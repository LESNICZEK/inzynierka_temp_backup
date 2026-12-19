# Bayesian range prediction (Leduc)

## The idea

We do not know the opponent’s private card. Keep a probability for each possible
card, then update those probabilities when the opponent acts. An action that is
more common with a rank makes that rank more likely.

**In one sentence:** *Start with the cards that could be dealt, then let each
observed action move probability toward the ranks that tend to take that action
in the same situation.*

## The Bayes update

For a candidate opponent card (c), public situation (x), and observed action
(a):

\[
P(c\mid a,x)=\frac{P(a\mid c,x)P(c\mid x)}
{\sum_{c'}P(a\mid c',x)P(c'\mid x)}.
\]

- (P(c\mid x)): prior chance of the card, after removing cards we can see
  (our card and the board).
- (P(a\mid c,x)): how often this rank takes this action in a similar
  situation, learned from hands.
- The bottom line rescales the results so all candidate-card probabilities sum
  to 1.

### Tiny example

Suppose we hold a Jack and there is no board yet. Leduc has two of each rank,
so the opponent’s remaining-card prior is J/Q/K = 1/5, 2/5, 2/5. Say a bet has
learned likelihoods of 0.2 / 0.5 / 0.8 for J / Q / K. Then:

\[
J:0.2\cdot0.2=0.04,\quad
Q:0.4\cdot0.5=0.20,\quad
K:0.4\cdot0.8=0.32.
\]

Normalize by (0.56): after the bet, the range is about **J 7%, Q 36%, K 57%**.
Those likelihoods are illustrative; the real ones come from the trained model.

## Where action likelihoods come from

The model counts actions by **rank + situation**: street, board rank, position,
whether facing a bet, raise count, and recent action history. It gradually backs
off from the full situation to simpler ones when exact examples are scarce.
Counts are smoothed with a prior (\(\alpha=4\)), so a rare or unseen situation
does not produce a probability of zero:

\[
P(a\mid c,x)=\frac{N(a,c,x)+\alpha P_{\text{coarser}}(a\mid c,x)}
{N(c,x)+\alpha}.
\]

For a bet or raise, it also applies the likelihood of its size, conditioned on
that aggressive action. Across a hand, evidence compounds:

\[
P(c\mid a_1,\ldots,a_t,x_{1:t})\propto
P(c)\prod_{i=1}^{t}P(a_i\mid c,x_i)P(\text{size}_i\mid a_i,c,x_i).
\]

After each action, normalize again. Finally, add the probabilities of the two
physical cards of each rank to show the J/Q/K range. A revealed board card is
removed; a fold ends the live updates because later actions give no new evidence
about that folded hand.

## Population and personal knowledge

The live system can blend three ranges: a general **population** model, the
closest foundation model (**archetype**), and a model adapted from explicitly
approved observations of this opponent (**personal**):

\[
P_{\text{shown}}(c)=w_{pop}P_{pop}(c)+w_{arch}P_{arch}(c)+w_{personal}P_{personal}(c),
\quad \sum w=1.
\]

With little personal data, population/archetype carry more weight. As approved
hands accumulate, personal weight grows. If a target card was not shown at
showdown, training treats its rank as unknown and distributes soft probability
across candidates; it does not pretend a folded card was observed.

## What to say about the result

“The range is a probability distribution over the opponent’s possible ranks,
updated from legal information and learned action frequencies. It is not a
known hand or a guarantee: sparse examples and changing behavior can make it
uncertain.”
