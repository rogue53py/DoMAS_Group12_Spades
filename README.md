# Theory of Mind in a Simplified Team-Based Card Game

DMAS project, group 12 (RUG): Jesper de Voogd, Thom Boerboom and Diego Regnerus.

## The game
We play a mini version of Spades:
- 4 players, 2 teams, teammates sit opposite (seats 0+2 vs 1+3)
- 16 cards (J, Q, K, A of each suit), 4 cards each so 4 tricks per game
- spades are trump, you have to follow suit, no bidding

## Agents
All agents are GRUs (hidden size 64 + linear layer to 16 outputs, one per card), trained with policy gradient (REINFORCE).
- **ToM0**: only looks at the game state
- **ToM1**: also gets a prediction of the next card of one other player (teammate or next opponent)
- **ToM2**: two step prediction, first a public model (only public info), then a belief model that also uses our own hand

## What is where
- `legacy/Spades_game.ipynb` - our original notebook (game, individual setting, ToM1 prediction model and ToM2 experiment)
- `train_team.py` - training of all team models, saves them in `models/retrained/`
- `evaluate.py` - plays the trained models against each other (no training, only needs numpy)
- `analyse_heuristic.py` - checks why the heuristic beats our agents
- `models/retrained/` - the models we use in the report
- `models/` - models from our first version
- `results/`
  - `suite_retrained.txt` / `.json` - all team results in the report (Tables 2-4 and section 4.4)
  - `heuristic_analysis.json` - Table 5 (mistakes) + how often the agent can't see who is winning
  - `suite.txt`, `suite_tom2.txt` - results of the first version

## Models in the report (`models/retrained/`)

| File | Inputs | What it is |
|---|---|---|
| `spades_model_ToM0_team.pth` | 52 | ToM0, also the opponent of all ToM agents |
| `spades_model_ToM0_team_trick.pth` | 57 | ToM0 + led suit (4) + "is my teammate winning" (1) |
| `spades_model_ToM1_team_coop.pth` / `_comp.pth` | 68 | ToM1, prediction for teammate / next opponent (uses `models/opponent_prediction_model_revised.pth`) |
| `spades_model_ToM2_2_team_coop.pth` / `_comp.pth` | 36 | ToM2 public model |
| `spades_model_ToM2_1_team_coop.pth` / `_comp.pth` | 68 | ToM2 belief model |
| `spades_model_ToM2_team_coop_base.pth` / `_comp_base.pth` | 68 | ToM2 decision model |

ToM2 is only used when the agent plays 1st or 2nd in a trick, otherwise ToM0 decides.

Input of ToM0 (52): hand 16 + cards on table 16 + cards from earlier tricks 16 + position in the trick 4.

## Getting the numbers from the report
No training needed, takes a few minutes:
```
pip install -r requirements.txt
python evaluate.py --suite retrained --games 5000 > results/suite_retrained.txt
python analyse_heuristic.py --games 5000 --models models/retrained
```
Every deal is played twice with the teams swapped, so 5000 deals = 10,000 games. Score = win 1, draw 0.5, loss 0, with a 95% confidence interval.

Old results (first version):
```
python evaluate.py --suite --games 5000 > results/suite.txt
python evaluate.py --suite tom2 --games 5000 > results/suite_tom2.txt
```

Single game-up, for example:
```
python evaluate.py --mode team --a tom0:models/retrained/spades_model_ToM0_team.pth --b heuristic --games 5000
```
Agent options: `random`, `heuristic`, `tom0`, `tom0trick`, `tom1`, `tom1coop`, `tom1comp`, `tom2` (+ `:coop` for the cooperative ToM2) and `tom1zero` / `tom2zero` (same agent but with the predictions set to zero).

## Training it yourself
We lost the training code for the team models during the project, so we rebuilt it in `train_team.py` from the notebook and our report (same game, same GRU, Adam lr 0.001, 300,000 games per model, team reward (tA - tB) / 4). Run `tom0` first, the rest needs it:
```
python train_team.py --stage tom0
python train_team.py --stage tom1_coop
python train_team.py --stage tom1_comp
python train_team.py --stage tom2_coop
python train_team.py --stage tom2_comp
python train_team.py --stage tom0_trick
```
Takes about 1 to 2 hours in total (you can run the stages in separate terminals).

Small difference with the notebook: every player now gets its own position in the trick as input (in the notebook the opponents got the position of player 0).
