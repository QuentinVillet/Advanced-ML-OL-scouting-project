# OL scouting: player roles, team style and a fit score

Advanced Machine Learning project (CentraleSupélec, 2026). Unsupervised learning on FBref 2024/25 data (Big 5 leagues) to describe how players and teams play, and to recommend players who fit a team's style. As a die-hard Olympique Lyonnais fan, I use Lyon as the case study.

## Method in short
1. **Player roles**: per-90 stats relative to the player's team, then a Gaussian mixture (GMM) per position (MF, FW, DF). The number of roles and the cluster shape are chosen with BIC (midfielders are fixed to 5 roles, see the comment in the code).
2. **Team style**: 9 style ratios (possession, pass length, verticality, pressing height, crossing...), relative to the league average.
3. **Fit score**: distance to a target player + 0.5 × distance between his team's style and the recruiting team's style. Lower = better fit.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Download the dataset "Football Players Stats (2024-2025)" by Hubert Sidorowicz on Kaggle, and save the full CSV as `data/players_2024_25.csv`.

## Run
Open `run_script.py` and change the settings at the top:
```python
TEAM = "Lyon"                 # the team we recruit for (e.g. "Marseille", "Arsenal", "Paris S-G")
PLAYERS = [                   # players to find replacements for (part of the name is enough)
    "Tanner Tessmann",        # midfielder
    "Alexandre Lacazette",    # forward
    "Nicolás Tagliafico",     # defender
]
MAX_AGE = 30                  # oldest age in the shortlist
TOP = 10                      # shortlist length
TEAM_WEIGHT = 0.5             # how much team style counts (0 = ignore it)
```
Then run:
```bash
python run_script.py
```
If you get `ModuleNotFoundError` (e.g. another environment like conda is also active), call the venv's Python directly:
```bash
.venv/bin/python run_script.py
```
If the team name is wrong, the script prints the list of valid team names.

## What it prints
- The 5 teams closest in style to `TEAM`
- For each position: the best models by BIC, the role profiles, and the role probabilities of `TEAM`'s players
- For each name in `PLAYERS`: a shortlist of similar players from teams that play like `TEAM`

Example (Lyon, replacing Lacazette): Isak (Newcastle), Jonathan David (Lille), Oyarzabal (Real Sociedad), Embolo (Monaco), Vitor Roque (Betis).

It also saves `roles_MF.csv`, `roles_FW.csv` and `roles_DF.csv` with every player's role probabilities.

## Files
- `run_script.py`: the final pipeline
- `notebooks/`: the exploration, including the failed attempts described in the report
- `requirements.txt`: the Python packages
