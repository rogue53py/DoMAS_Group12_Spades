#!/usr/bin/env python3
"""Why does the heuristic beat the learned agents? Two measurements, using the game of evaluate.py.

1. Mistakes when playing last in a trick (when the agent knows everything about the trick):
   - overtake: the teammate is winning the trick and the agent beats the teammate's card anyway, although
     it had a card that does not (this wastes a high card, because the trick was already won by the team);
   - missed win: an opponent is winning, the agent holds a card that wins the trick, but plays another card.
   The heuristic never makes these mistakes, by construction.

2. Missing information in the input of the GRU agents. The input contains the cards on the table as a
   set (16 one-hot inputs) and the agent's own position in the trick, but not the ORDER in which the
   cards were played. So the agent cannot see which suit was led or which player played which card.
   For every decision with cards on the table, we check whether another order of the same cards would
   change which player is currently winning the trick (teammate vs. opponent).

Usage:
  python analyse_heuristic.py --games 5000
  python analyse_heuristic.py --games 5000 --models models/retrained      (retrained ToM0 team model)
"""
import argparse
import itertools
import json
import os

import numpy as np

import evaluate as ev


class Recorder:
    """Wraps an agent and records the two mistakes when it plays last in a trick."""

    def __init__(self, agent, counts):
        self.agent, self.c = agent, counts

    def __getattr__(self, name):
        return getattr(self.agent, name)

    def act(self, st, legal):
        card = self.agent.act(st, legal)
        if st.table:
            self.c["decisions_with_table"] += 1
            self.c["ambiguous"] += int(ambiguous(st, self.agent.seat))
        if len(st.table) == 3:
            led = st.led
            win_seat = ev.trick_winner(st.table, led)
            win_card = dict(st.table)[win_seat]
            if win_seat == (self.agent.seat + 2) % 4:                # teammate is winning
                if not all(ev.beats(c, win_card, led) for c in legal):   # skip forced overtakes
                    self.c["teammate_winning"] += 1
                    self.c["overtake"] += int(ev.beats(card, win_card, led))
            else:                                                    # an opponent is winning
                if any(ev.beats(c, win_card, led) for c in legal):
                    self.c["can_win"] += 1
                    self.c["missed_win"] += int(not ev.beats(card, win_card, led))
        return card


def ambiguous(st, seat):
    """True if the agent's input (cards on the table as a set + own position) does not determine whether
    the teammate or an opponent is currently winning the trick."""
    cards = [c for _, c in st.table]
    seats = [s for s, _ in st.table]                  # seats are known from the own position
    outcomes = set()
    for perm in itertools.permutations(cards):
        table = list(zip(seats, perm))
        w = ev.trick_winner(table, ev.suit(perm[0]))
        outcomes.add(w == (seat + 2) % 4)
    return len(outcomes) > 1


def measure(spec, opponent, deals, seed):
    rng = np.random.default_rng(seed)
    c = dict(decisions_with_table=0, ambiguous=0, teammate_winning=0, overtake=0, can_win=0, missed_win=0)
    A = [Recorder(ev.make_agent(spec, rng), c) for _ in range(2)]
    B = [ev.make_agent(opponent, rng) for _ in range(2)]
    for _ in range(deals):
        hands, leader = ev.new_deal(rng)
        for swap in (0, 1):
            sa, sb = ((0, 2), (1, 3)) if swap == 0 else ((1, 3), (0, 2))
            agents = [None] * 4
            agents[sa[0]], agents[sa[1]] = A
            agents[sb[0]], agents[sb[1]] = B
            ev.play_deal([list(h) for h in hands], leader, agents)
    return dict(
        overtake_rate=c["overtake"] / max(1, c["teammate_winning"]),
        missed_win_rate=c["missed_win"] / max(1, c["can_win"]),
        ambiguous_rate=c["ambiguous"] / max(1, c["decisions_with_table"]),
        counts=c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=5000, help="deals, each played twice")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", default="models", help="folder with spades_model_ToM0_team.pth")
    ap.add_argument("--out", default="results/heuristic_analysis.json")
    args = ap.parse_args()
    t0 = "tom0:" + os.path.join(args.models, "spades_model_ToM0_team.pth")
    res = {}
    agents = [("heuristic", "heuristic"), ("ToM0", t0), ("random", "random")]
    tt = os.path.join(args.models, "spades_model_ToM0_team_trick.pth")
    if os.path.exists(tt):
        agents.insert(2, ("ToM0+trick", "tom0trick:" + tt))
    for name, spec in agents:
        r = measure(spec, t0, args.games, args.seed)
        res[name] = r
        print(f"{name:10s} overtakes teammate: {r['overtake_rate'] * 100:5.1f}%   "
              f"misses a possible win: {r['missed_win_rate'] * 100:5.1f}%   "
              f"(last position, against ToM0)")
    print(f"\nInput of the GRU agents: in {res['ToM0']['ambiguous_rate'] * 100:.1f}% of the decisions with cards on "
          f"the table, the order of the cards (not in the input) decides whether the teammate or an opponent is winning.")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(games=args.games, seed=args.seed, models=args.models, results=res), f, indent=1)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
