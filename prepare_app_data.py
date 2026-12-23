"""
Runs the models once and saves small files for the web app, so the app opens fast
and the raw Kaggle CSV does not need to be online.

Run it again if the model changes:  python prepare_app_data.py
"""

import pandas as pd
import run_script as rs

# The GMM only gives role numbers, so I name each role with the stat where it is the highest.
# The order matters: a role that already has a name is skipped.
ROLE_NAMES = {
    "MF": [("Runner", "xG"), ("Hub", "PrgP"), ("Ball winner", "Int"), ("Carrier", "PrgC"), ("Elite creator", "xAG")],
    "FW": [("Target man", "Won"), ("Poacher", "box_share"), ("Wide creator", "shot_dist"),
           ("Direct dribbler", "Att_stats_possession"), ("Physical box striker", "Won"), ("All-round 9", "xG")],
    "DF": [("Attacking full back", "Crs"), ("Centre back", "Clr"), ("Defensive full back", "TklW")],
}


def name_roles(X, role, pos):
    profiles = X.groupby(role).mean()
    names = {}
    for name, stat in ROLE_NAMES[pos]:
        left = profiles.drop(index=list(names))
        if len(left) > 0:
            names[left[stat].idxmax()] = name
    for r in profiles.index:                      # more roles than names
        names.setdefault(r, f"Role {r}")
    return names


df = rs.load_data()
rs.team_style(df).to_csv("app_data/team_style.csv")

for pos in rs.COUNTS:
    X, info = rs.player_features(df, pos)
    X_scaled, proba, bic, cov, k = rs.fit_roles(X, pos)

    names = name_roles(X, proba.idxmax(axis=1), pos)
    proba = proba.rename(columns=names)

    info.to_csv(f"app_data/info_{pos}.csv", index=False)
    X.to_csv(f"app_data/features_{pos}.csv", index=False)
    proba.to_csv(f"app_data/proba_{pos}.csv", index=False)

    print(f"{pos}: {len(X)} players, GMM {cov} k={k}")
    print(proba.idxmax(axis=1).value_counts().to_string(), "\n")
