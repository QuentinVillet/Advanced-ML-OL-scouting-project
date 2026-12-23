import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

TEAM = "Lyon"                       # the team we recruit for (exact FBref name, e.g. "Marseille", "Arsenal")
PLAYERS = [                         # players to find replacements for (part of the name is enough, this is an example with Lyon players)
    "Tanner Tessmann",              # midfielder
    "Alexandre Lacazette",          # forward
    "Nicolás Tagliafico",           # defender
]
MAX_AGE = 30                        # oldest age in the shortlist. From real life it seems players 30 or older do not perform as well
MAX_VALUE = 25                      # most we can spend on a player, in million euros (None = no limit)
TOP = 10                            # shortlist length
TEAM_WEIGHT = 0.5                   # how much team style counts (0 = ignore it) I went with 50% as first number not 100% if its the best.

DATA_PATH = "data/players_2024_25.csv"
VALUES_PATH = "app_data/market_values.csv"   # Transfermarkt values, made by market_values.py
MIN_MINUTES = 900

# Per-90 counts, divided by the player's team average (1.0 = team average).
COUNTS = {
    "MF": ["xG", "xAG", "PPA", "PrgC", "PrgP", "Touches", "TklW", "Int", "Recov"],
    "FW": ["xG", "Sh", "xAG", "Att Pen", "Att_stats_possession", "PrgR", "Won", "Recov"],
    "DF": ["Clr", "Blocks_stats_defense", "Won", "TklW", "Int", "Recov", "PrgP", "PrgC", "Crs", "Touches"],
}
# Rates added on top (already per shot / per touch / per pass, so not divided by 90s).
# Chosen after a correlation check per position (pairs above ~0.8 dropped).
RATES = {
    "MF": ["Cmp%_rel"],
    "FW": ["shot_dist", "box_share"],
    "DF": ["pass_length"],
}

# Model per position: (covariance type, k). None = keep the lowest BIC with k >= 3.
# MF: BIC prefers k=4 by 28 points, but k=4 merges hubs and ball winners (353 players), two roles scouts clearly separate, so I keep k=5.
MODEL_CHOICE = {"MF": ("tied", 5), "FW": None, "DF": None}


def load_data():
    df = pd.read_csv(DATA_PATH).copy()
    df["Pos_main"] = df["Pos"].str.split(",").str[0]

    # market value in million euros (empty if the player was not found on Transfermarkt)
    values = pd.read_csv(VALUES_PATH)[["Player", "Born", "value_m"]]
    df = df.merge(values, on=["Player", "Born"], how="left")
    return df


def player_features(df, pos):
    """Style features for one position: team-relative per-90 counts + rates."""
    cols = COUNTS[pos]
    players = df[(df["Pos_main"] == pos) & (df["Min"] >= MIN_MINUTES)].copy()

    # per 90, then divided by the team's per 90
    team_p90 = df.groupby("Squad")[cols].sum().div(df.groupby("Squad")["90s"].sum(), axis=0)
    X = players[cols].div(players["90s"], axis=0)
    X = X / team_p90.loc[players["Squad"]].values

    team_cmp = df[df["Min"] >= MIN_MINUTES].groupby("Squad")["Cmp%"].mean()
    if "Cmp%_rel" in RATES[pos]:
        X["Cmp%_rel"] = (players["Cmp%"] - players["Squad"].map(team_cmp)).values
    if "shot_dist" in RATES[pos]:
        X["shot_dist"] = players["Dist"].values
    if "box_share" in RATES[pos]:
        X["box_share"] = (players["Att Pen"] / players["Touches"]).values
    if "pass_length" in RATES[pos]:
        X["pass_length"] = (players["TotDist"] / players["Cmp"]).values

    info = players[["Player", "Squad", "Comp", "Age", "Pos", "Min", "value_m"]]
    keep = X.notna().all(axis=1).values          # e.g. a forward with no shots has no shot_dist
    return X[keep].reset_index(drop=True), info[keep].reset_index(drop=True)


def team_style(df):
    """Team style ratios, divided by the league average (1.0 = league average)."""
    cols = ["90s", "Touches", "Cmp", "Att", "TotDist", "PrgDist", "PrgP", "PrgC",
            "Att 3rd_stats_possession", "Att Pen", "Tkl", "Att 3rd", "Crs", "Att_stats_possession"]
    team = df.groupby("Squad")[cols].sum()
    league = df.groupby("Squad")["Comp"].first()

    T = pd.DataFrame(index=team.index)
    T["possession"] = team["Touches"] / team["90s"]
    T["pass_length"] = team["TotDist"] / team["Cmp"]
    T["verticality"] = team["PrgDist"] / team["TotDist"]
    T["pass_vs_carry"] = team["PrgP"] / team["PrgC"]
    T["att_third_share"] = team["Att 3rd_stats_possession"] / team["Touches"]
    T["box_share"] = team["Att Pen"] / team["Touches"]
    T["high_press"] = team["Att 3rd"] / team["Tkl"]
    T["crossing"] = team["Crs"] / team["Att"]
    T["dribbling"] = team["Att_stats_possession"] / team["90s"]

    return T / T.groupby(league).transform("mean")


def bic_table(X_scaled):
    """BIC for every (covariance type, k). Lower = better."""
    rows = []
    for cov in ["full", "tied", "diag", "spherical"]:
        for k in range(3, 9):          # k=2 only splits attackers vs defenders, too coarse
            gm = GaussianMixture(n_components=k, covariance_type=cov, n_init=10, random_state=42)
            gm.fit(X_scaled)
            rows.append([cov, k, gm.bic(X_scaled)])
    return pd.DataFrame(rows, columns=["cov", "k", "bic"]).sort_values("bic")


def fit_roles(X, pos):
    """Scale, pick the GMM (BIC or MODEL_CHOICE), return scaled data, role probabilities and BIC table."""
    X_scaled = StandardScaler().fit_transform(X)
    bic = bic_table(X_scaled)

    if MODEL_CHOICE[pos] is None:
        cov, k = bic.iloc[0]["cov"], int(bic.iloc[0]["k"])
    else:
        cov, k = MODEL_CHOICE[pos]

    gm = GaussianMixture(n_components=k, covariance_type=cov, n_init=10, random_state=42).fit(X_scaled)
    proba = pd.DataFrame(gm.predict_proba(X_scaled))
    return X_scaled, proba, bic, cov, k


def team_distance(T, team):
    """Distance from every team's style to one team's style."""
    T_scaled = StandardScaler().fit_transform(T)
    target = T_scaled[T.index == team][0]
    return pd.Series(np.linalg.norm(T_scaled - target, axis=1), index=T.index)

def recommend(i, X_scaled, info, proba, team_dist, team=TEAM, max_age=MAX_AGE, max_value=MAX_VALUE,
              top=TOP, team_weight=TEAM_WEIGHT):
    """Players similar to player i, from teams that play like the recruiting team. Lower score = better fit."""
    role = proba.loc[i].idxmax()

    out = info.copy()
    out["p_role"] = proba[role]
    out["player_dist"] = np.linalg.norm(X_scaled - X_scaled[i], axis=1)
    out["team_dist"] = info["Squad"].map(team_dist)
    out["score"] = (out["player_dist"] / out["player_dist"].median()
                    + team_weight * out["team_dist"] / out["team_dist"].median())

    # can play the role, not already in the team, young enough, not the player himself
    keep = (out["p_role"] >= 0.3) & (out["Squad"] != team) & (out["Age"] <= max_age) & (out.index != i)
    if max_value is not None:
        keep = keep & (out["value_m"] <= max_value)      # players without a value are left out too
    return out[keep].sort_values("score").head(top).round(2)

def main():
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    df = load_data()
    T = team_style(df)
    if TEAM not in T.index:
        print(f"'{TEAM}' not found. Team names:", ", ".join(sorted(T.index)))
        return

    team_dist = team_distance(T, TEAM)
    print(f"Teams closest in style to {TEAM}:")
    print(team_dist.sort_values().iloc[1:6].round(2).to_string(), "\n")

    for pos in COUNTS:
        X, info = player_features(df, pos)
        X_scaled, proba, bic, cov, k = fit_roles(X, pos)
        info["role"] = proba.values.argmax(axis=1)

        print(f"===== {pos}: {len(X)} players, GMM {cov} k={k}")
        print("Best models by BIC:")
        print(bic.head(3).round(1).to_string(index=False))
        print("\nRole profiles (1.0 = team average):")
        print(X.assign(role=info["role"]).groupby("role").mean().round(2))

        print(f"\n{TEAM} players (role probabilities):")
        mine = info["Squad"] == TEAM
        print(pd.concat([info.loc[mine, ["Player"]], proba[mine].round(2)], axis=1).to_string(index=False), "\n")

        pd.concat([info, proba.add_prefix("p_role_")], axis=1).to_csv(f"roles_{pos}.csv", index=False)

        # replacements for the players listed in PLAYERS who play this position
        for name in PLAYERS:
            match = info.index[info["Player"].str.contains(name, case=False, regex=False)]
            if len(match) == 0:
                continue
            i = match[0]
            print(f"Players similar to {info.loc[i, 'Player']} ({info.loc[i, 'Squad']}, role {info.loc[i, 'role']}), "
                  f"from teams that play like {TEAM}:")
            print(recommend(i, X_scaled, info, proba, team_dist).to_string(), "\n")

    # warn about names that were not found in any position (most likely do not play enough minutes)
    all_names = pd.concat([player_features(df, pos)[1]["Player"] for pos in COUNTS])
    for name in PLAYERS:
        if not all_names.str.contains(name, case=False, regex=False).any():
            print(f"Note: '{name}' not found (needs {MIN_MINUTES}+ minutes as MF, FW or DF).")


if __name__ == "__main__":
    main()
