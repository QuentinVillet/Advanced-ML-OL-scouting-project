"""
Adds Transfermarkt market values to the FBref players. Run it once:  python market_values.py

Needs two files from the Kaggle dataset "Football Data from Transfermarkt" (davidcariboo/player-scores)
in data/: players.csv and player_valuations.csv. Saves app_data/market_values.csv.
"""

import unicodedata

import pandas as pd

VALUE_DATE = "2025-07-01"      # value at the end of the 2024/25 season, same period as the stats
FIXES = {"Obite N'Dicka": "Evan Ndicka", "Max Kilman": "Maximilian Kilman",
         "Illia Zabarnyi": "Ilya Zabarnyi", "Álex Grimaldo": "Alejandro Grimaldo",
         "Valentino Livramento": "Tino Livramento", "Nicolás Paz": "Nico Paz",
         "Enrico Del Prato": "Enrico Delprato", "Daniel Parejo": "Dani Parejo"}

def clean(name):
    """Lower case, no accents, no hyphens, so both websites write the names the same way."""
    name = str(name).lower().replace("-", " ").replace("'", "").replace("’", "").replace(".", "")
    for a, b in [("ø", "o"), ("ł", "l"), ("đ", "d"), ("ı", "i"), ("æ", "ae"), ("ß", "ss"), ("ð", "d"), ("þ", "th")]:
        name = name.replace(a, b)
    return unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()


def find_player(name, squad, candidates):
    """Best match for one FBref player among the Transfermarkt players born the same year (or None)."""
    words = set(clean(FIXES.get(name, name)).split())
    same = candidates[candidates["words"] == words]
    if same.empty:             # e.g. "Abner" and "Abner Vinícius": one name is inside the other
        same = candidates[[len(w) > 0 and (w <= words or words <= w) for w in candidates["words"]]]
    if len(same) > 1:          # several players: keep the one at the same club
        words = [w for w in clean(squad).split() if len(w) > 3 and w != "real"]
        same = same[[any(w in club for w in words) for club in same["club"]]]
    return same.iloc[0] if len(same) == 1 else None


def main():
    fbref = pd.read_csv("data/players_2024_25.csv", usecols=["Player", "Born", "Squad", "Pos", "Min"])
    fbref = fbref[~fbref["Pos"].str.startswith("GK", na=False)]
    players = pd.read_csv("data/players.csv", usecols=["player_id", "name", "date_of_birth"])
    values = pd.read_csv("data/player_valuations.csv",
                         usecols=["player_id", "date", "market_value_in_eur", "current_club_name"])

    # last known value of each player before VALUE_DATE (and not older than 2 years)
    values["date"] = pd.to_datetime(values["date"])
    end = pd.Timestamp(VALUE_DATE)
    values = values[(values["date"] <= end) & (values["date"] >= end - pd.DateOffset(years=2))]
    values = values.sort_values("date").groupby("player_id").last()

    tm = players.merge(values, left_on="player_id", right_index=True)
    tm["born"] = pd.to_datetime(tm["date_of_birth"], errors="coerce").dt.year
    tm["words"] = [set(clean(n).split()) for n in tm["name"]]
    tm["club"] = tm["current_club_name"].fillna("").map(clean)
    by_year = dict(list(tm.groupby("born")))

    rows = []
    for p in fbref.itertuples():
        match = find_player(p.Player, p.Squad, by_year[p.Born]) if p.Born in by_year else None
        if match is not None:
            rows.append([p.Player, p.Born, match["name"], match["market_value_in_eur"] / 1e6])
    out = pd.DataFrame(rows, columns=["Player", "Born", "tm_name", "value_m"]).drop_duplicates(["Player", "Born"])
    out.to_csv("app_data/market_values.csv", index=False)

    # check how many players we found, only the ones used in the models matter
    used = fbref[fbref["Min"] >= 900].merge(out, on=["Player", "Born"], how="left")
    print(f"Found a value for {used['value_m'].notna().sum()} of {len(used)} players with 900+ minutes")
    print("Matched with a different name (check a few):")
    changed = used[used["tm_name"].notna() & (used["Player"].map(clean) != used["tm_name"].fillna("").map(clean))]
    print(changed[["Player", "Squad", "Born", "tm_name", "value_m"]].to_string(index=False))
    print("\nNot found (add them to FIXES if you need them):")
    print(used[used["value_m"].isna()].sort_values("Min", ascending=False)[["Player", "Squad", "Born"]].head(25).to_string(index=False))


if __name__ == "__main__":
    main()
