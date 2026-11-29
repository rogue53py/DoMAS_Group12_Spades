#!/usr/bin/env python3
"""Training of the team models (ToM0, ToM1 and ToM2 in the team setting).

The original training code for the team models was not kept. This script rebuilds it from the
notebook (legacy/Spades_game.ipynb) and the method section of the report:
  - same game, card encoding, GRU model (hidden size 64 + linear layer, 16 outputs), masking,
    sampling, Adam with learning rate 0.001 and one update per game;
  - team reward (tA - tB) / 4 for every decision of the learning team (report, Section 3.3);
  - teammates sit opposite each other: seats 0 + 2 (learning team) vs seats 1 + 3;
  - every player gets its OWN position in the trick as input (the notebook gave the opponents the
    position of player 0; evaluate.py uses the own position in team mode, so we train with that).

Stages (each 300,000 games by default, as in the report):
  tom0        ToM0 team model (52 inputs). First against random players, then twice against a
              frozen copy of itself (iterated self-play, Section 3.2).
  tom1_coop   ToM1 decision model (68 = 52 + prediction of the teammate's next card).
  tom1_comp   ToM1 decision model (68 = 52 + prediction of the next opponent's card).
              Both use the frozen ToM1 prediction model of the notebook (opponent_prediction_model_revised.pth).
  tom2_coop   ToM2 (public model 36, belief model 68, decision model 68), selected player = teammate.
  tom2_comp   ToM2, selected player = next opponent (the setting of the notebook).
              As in the notebook, the public model predicts the other following player from public
              information, the belief model predicts the selected player, both trained with
              cross-entropy while the decision model is trained with the team reward. ToM2 is used when
              the agent plays 1st or 2nd in a trick; otherwise the frozen ToM0 team model decides.
  ToM1 and ToM2 agents play as a team against two frozen ToM0 team agents.
  tom0_trick  Extra check (not in the original experiment): ToM0 with 5 extra inputs, the led suit and
              whether the teammate is currently winning the trick (57 inputs). Trained like tom0.

Usage:
  python train_team.py --stage tom0
  python train_team.py --stage tom1_coop      (needs models/retrained/spades_model_ToM0_team.pth)
  python train_team.py --stage all
  python train_team.py --stage tom0_trick     (extra check, independent of the other stages)
Output goes to models/retrained/ so the original models are never overwritten.
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SPADE = 3
OUT = os.path.join("models", "retrained")
PRED_MODEL = os.path.join("models", "opponent_prediction_model_revised.pth")


class ToM0(nn.Module):
    """Same model as in the notebook: GRU (hidden 64) + linear layer with one output per card."""

    def __init__(self, input_size, hidden_size=64, num_cards=16):
        super().__init__()
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_cards)

    def forward(self, x, hidden=None):
        output, hidden = self.gru(x, hidden)
        return self.fc(output[:, -1, :]), hidden


# ----------------------------------------------------------------------------- game helpers
# card index = rank * 4 + suit (as in the notebook), suits H D C S, ranks J Q K A
def suit(c):
    return c % 4


def rank(c):
    return c // 4


def onehot(cards):
    v = np.zeros(16, dtype=np.float32)
    v[list(cards)] = 1
    return v


def trick_winner(table):
    """table: list of (seat, card) in play order."""
    led = suit(table[0][1])
    spades = [(s, c) for s, c in table if suit(c) == SPADE]
    cands = spades or [(s, c) for s, c in table if suit(c) == led]
    return max(cands, key=lambda sc: rank(sc[1]))[0]


def legal_cards(hand, table):
    if table:
        follow = [c for c in hand if suit(c) == suit(table[0][1])]
        if follow:
            return follow
    return list(hand)


def t(x):
    return torch.tensor(np.asarray(x, dtype=np.float32)).view(1, 1, -1)


def masked(logits, allowed):
    """Adds -inf to the logits of cards that are not allowed (as in the notebook)."""
    allowed = np.asarray(allowed, dtype=bool)
    if not allowed.any():
        allowed[:] = True
    return logits + torch.tensor(np.where(allowed, 0.0, -np.inf), dtype=torch.float32)


def load(path, n_in):
    m = ToM0(n_in)
    m.load_state_dict(torch.load(path))
    m.eval()
    for p in m.parameters():
        p.requires_grad = False
    return m


# ----------------------------------------------------------------------------- players
class Random:
    def start(self, seat):
        pass

    def act(self, g, seat, legal):
        return legal[np.random.randint(len(legal))], None


def trick_info(g, seat):
    """5 extra inputs of the 'trick' variant: led suit (4, zeros when leading) and whether the teammate
    is currently winning the trick (1). The basic input does not contain these, because the cards on
    the table are given as a set, without the order in which they were played."""
    led = np.zeros(4, dtype=np.float32)
    mate = np.zeros(1, dtype=np.float32)
    if g.table:
        led[suit(g.table[0][1])] = 1
        mate[0] = float(trick_winner(g.table) == (seat + 2) % 4)
    return np.concatenate([led, mate])


class GRUPlayer:
    """ToM0 (52 inputs) or ToM1 (68 inputs). `target` is the relative seat whose next card is predicted
    (2 = teammate, 1 = next opponent); None for ToM0. trick=True adds the 5 trick inputs (ToM0: 57).
    Hidden states are kept over the game."""

    def __init__(self, model, learn=False, pred=None, target=None, trick=False):
        self.model, self.learn, self.pred, self.target, self.trick = model, learn, pred, target, trick

    def start(self, seat):
        self.seat, self.h = seat, None
        self.pred_h = {1: None, 2: None, 3: None}

    def _predict(self, g, actor):
        """Prediction model of the notebook: input = own hand, table, history, relative seat of the actor."""
        rel = (actor - self.seat) % 4
        x = np.concatenate([onehot(g.hands[self.seat]), g.tablehot(), g.histhot(), np.eye(4, dtype=np.float32)[rel]])
        with torch.no_grad():
            logits, self.pred_h[rel] = self.pred(t(x), self.pred_h[rel])
        seen = g.histhot() + g.tablehot() + onehot(g.hands[self.seat])
        return rel, torch.softmax(masked(logits, seen == 0), -1).numpy().reshape(-1)

    def watch(self, g, actor):
        # the prediction model also sees the players that play before us (hidden state advances)
        if self.pred is not None and actor != self.seat and self.seat not in [s for s, _ in g.table]:
            self._predict(g, actor)

    def act(self, g, seat, legal):
        x = [onehot(g.hands[seat]), g.tablehot(), g.histhot(), np.eye(4, dtype=np.float32)[g.position(seat)]]
        if self.pred is not None:
            extra = np.zeros(16, dtype=np.float32)              # zeros if the target already played
            for actor in g.order[g.position(seat) + 1:]:
                rel, probs = self._predict(g, actor)
                if rel == self.target:
                    extra = probs
            x.append(extra)
        if self.trick:
            x.append(trick_info(g, seat))
        x = t(np.concatenate(x))
        if self.learn:
            logits, self.h = self.model(x, self.h)
        else:
            with torch.no_grad():
                logits, self.h = self.model(x, self.h)
        dist = torch.distributions.Categorical(logits=masked(logits, onehot(legal) == 1))
        a = dist.sample()
        return int(a.item()), (dist.log_prob(a) if self.learn else None)


class ToM2Player:
    """ToM2 as in the notebook: public model -> belief model -> decision model, only when the agent plays
    1st or 2nd; otherwise the frozen ToM0 backup decides. `selected` = relative seat whose card the belief
    model predicts; the public model predicts the other following player."""

    def __init__(self, main, public, belief, backup, selected, opts):
        self.main, self.public, self.belief, self.backup = main, public, belief, backup
        self.selected, self.other = selected, 3 - selected          # 2 -> 1, 1 -> 2
        self.opts = opts                                            # optimizers of public / belief model

    def start(self, seat):
        self.seat = seat
        self.h = self.h_pub = self.h_bel = self.h_backup = None
        self.pending = {}                                            # seat -> (logits, model name)

    def watch(self, g, actor):
        pass

    def act(self, g, seat, legal):
        pos = g.position(seat)
        hand = onehot(g.hands[seat])
        base = [hand, g.tablehot(), g.histhot(), np.eye(4, dtype=np.float32)[pos]]
        if pos >= 2:                                                 # not tom2ready: backup model
            with torch.no_grad():
                logits, self.h_backup = self.backup(t(np.concatenate(base)), self.h_backup)
            a = torch.distributions.Categorical(logits=masked(logits, onehot(legal) == 1)).sample()
            return int(a.item()), None
        me = np.eye(4, dtype=np.float32)[0]
        lp, self.h_pub = self.public(t(np.concatenate([g.tablehot(), g.histhot(), me])), self.h_pub)
        self.h_pub = self.h_pub.detach()
        lp = masked(lp, (g.histhot() + g.tablehot()) == 0)
        p_pub = torch.softmax(lp, -1).detach().numpy().reshape(-1)
        lb, self.h_bel = self.belief(t(np.concatenate([hand, g.tablehot(), g.histhot(), p_pub, me])), self.h_bel)
        self.h_bel = self.h_bel.detach()
        lb = masked(lb, (g.histhot() + g.tablehot() + hand) == 0)
        p_bel = torch.softmax(lb, -1).detach().numpy().reshape(-1)
        self.pending[(seat + self.other) % 4] = (lp, "public")
        self.pending[(seat + self.selected) % 4] = (lb, "belief")
        logits, self.h = self.main(t(np.concatenate(base + [p_bel])), self.h)
        dist = torch.distributions.Categorical(logits=masked(logits, onehot(legal) == 1))
        a = dist.sample()
        return int(a.item()), dist.log_prob(a)

    def saw_play(self, actor, card):
        """Cross-entropy update of the public / belief model when the predicted player has played."""
        if actor in self.pending:
            logits, name = self.pending.pop(actor)
            loss = F.cross_entropy(logits, torch.tensor([card]))
            opt = self.opts[name]
            opt.zero_grad()
            loss.backward()
            opt.step()


# ----------------------------------------------------------------------------- one game
class Game:
    def __init__(self, players):
        self.players = players                  # 4 player objects, index = seat

    def position(self, seat):
        return self.order.index(seat)

    def tablehot(self):
        return onehot([c for _, c in self.table])

    def histhot(self):
        return onehot(self.hist)

    def play(self):
        deck = np.random.permutation(16)
        self.hands = [list(map(int, deck[4 * i:4 * i + 4])) for i in range(4)]
        for s, p in enumerate(self.players):
            p.start(s)
        leader = np.random.randint(4)
        self.hist, tricks, logprobs = [], [0, 0, 0, 0], []
        for _ in range(4):
            self.order = [(leader + i) % 4 for i in range(4)]
            self.table = []
            for seat in self.order:
                for s, p in enumerate(self.players):
                    if s != seat and hasattr(p, "watch"):
                        p.watch(self, seat)
                legal = legal_cards(self.hands[seat], self.table)
                card, lp = self.players[seat].act(self, seat, legal)
                if lp is not None:
                    logprobs.append(lp)
                self.hands[seat].remove(card)
                self.table.append((seat, card))
                for p in self.players:
                    if hasattr(p, "saw_play"):
                        p.saw_play(seat, card)
            leader = trick_winner(self.table)
            tricks[leader] += 1
            self.hist += [c for _, c in self.table]
        return tricks, logprobs


def train(name, make_players, learner, n_games, log_every=10000):
    """REINFORCE as in the notebook: loss = -sum(log_prob * reward), one Adam step per game.
    Reward for every decision of the learning team (seats 0 and 2): (tA - tB) / 4."""
    opt = torch.optim.Adam(learner.parameters(), lr=0.001)
    scores, t0 = [], time.time()
    for n in range(1, n_games + 1):
        players = make_players()
        tricks, logprobs = Game(players).play()
        ta = tricks[0] + tricks[2]
        reward = (ta - (4 - ta)) / 4
        if logprobs:
            loss = -torch.stack(logprobs).sum() * reward
            opt.zero_grad()
            loss.backward()
            opt.step()
        scores.append(1.0 if ta > 2 else 0.5 if ta == 2 else 0.0)
        if n % log_every == 0:
            print(f"[{name}] {n} games  score (last {log_every}): {np.mean(scores[-log_every:]) * 100:.1f}%"
                  f"  ({time.time() - t0:.0f}s)", flush=True)


# ----------------------------------------------------------------------------- stages
def stage_tom0(n, trick=False):
    n_in = 57 if trick else 52
    name = "tom0_trick" if trick else "tom0"
    model = ToM0(n_in)
    rnd = Random()
    # 1/3 of the games against random players, then twice against a frozen copy of itself
    k = n // 3
    train(f"{name} vs random", lambda: [GRUPlayer(model, True, trick=trick), rnd,
                                        GRUPlayer(model, True, trick=trick), rnd], model, k)
    for r in (1, 2):
        frozen = ToM0(n_in)
        frozen.load_state_dict(model.state_dict())
        frozen.eval()
        train(f"{name} vs self (round {r})",
              lambda: [GRUPlayer(model, True, trick=trick), GRUPlayer(frozen, trick=trick),
                       GRUPlayer(model, True, trick=trick), GRUPlayer(frozen, trick=trick)], model, k)
    fname = "spades_model_ToM0_team_trick.pth" if trick else "spades_model_ToM0_team.pth"
    torch.save(model.state_dict(), os.path.join(OUT, fname))


def stage_tom1(n, direction):
    target = 2 if direction == "coop" else 1
    tom0 = load(os.path.join(OUT, "spades_model_ToM0_team.pth"), 52)
    pred = load(PRED_MODEL, 52)
    model = ToM0(68)

    def players():
        return [GRUPlayer(model, True, pred, target), GRUPlayer(tom0),
                GRUPlayer(model, True, pred, target), GRUPlayer(tom0)]

    train(f"tom1_{direction}", players, model, n)
    torch.save(model.state_dict(), os.path.join(OUT, f"spades_model_ToM1_team_{direction}.pth"))


def stage_tom2(n, direction):
    selected = 2 if direction == "coop" else 1
    tom0 = load(os.path.join(OUT, "spades_model_ToM0_team.pth"), 52)
    main, public, belief = ToM0(68), ToM0(36), ToM0(68)
    opts = {"public": torch.optim.Adam(public.parameters(), lr=0.001),
            "belief": torch.optim.Adam(belief.parameters(), lr=0.001)}

    def players():
        return [ToM2Player(main, public, belief, tom0, selected, opts), GRUPlayer(tom0),
                ToM2Player(main, public, belief, tom0, selected, opts), GRUPlayer(tom0)]

    train(f"tom2_{direction}", players, main, n)
    torch.save(main.state_dict(), os.path.join(OUT, f"spades_model_ToM2_team_{direction}_base.pth"))
    torch.save(public.state_dict(), os.path.join(OUT, f"spades_model_ToM2_2_team_{direction}.pth"))
    torch.save(belief.state_dict(), os.path.join(OUT, f"spades_model_ToM2_1_team_{direction}.pth"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True,
                    choices=["tom0", "tom1_coop", "tom1_comp", "tom2_coop", "tom2_comp", "tom0_trick", "all"])
    ap.add_argument("--games", type=int, default=300000, help="games per model (default 300,000)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    os.makedirs(OUT, exist_ok=True)
    stages = ["tom0", "tom1_coop", "tom1_comp", "tom2_coop", "tom2_comp"] if args.stage == "all" else [args.stage]
    for s in stages:
        if s == "tom0":
            stage_tom0(args.games)
        elif s == "tom0_trick":
            stage_tom0(args.games, trick=True)
        elif s.startswith("tom1"):
            stage_tom1(args.games, s.split("_")[1])
        else:
            stage_tom2(args.games, s.split("_")[1])


if __name__ == "__main__":
    main()
