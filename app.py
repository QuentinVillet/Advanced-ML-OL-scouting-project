"""
Web app for the scouting project: pick a team and a player, get 5 players who could replace him.
Run it with:  streamlit run app.py      (after python prepare_app_data.py)
"""

from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler

from run_script import recommend, team_distance

POSITIONS = {"FW": "Forward", "MF": "Midfielder", "DF": "Defender"}
STATS = {
    "xG": "expected goals", "xAG": "expected assists", "PPA": "passes into the box",
    "PrgC": "progressive carries", "PrgP": "progressive passes", "PrgR": "progressive passes received",
    "Touches": "touches", "TklW": "tackles won", "Int": "interceptions", "Recov": "ball recoveries",
    "Cmp%_rel": "pass accuracy", "Sh": "shots", "Att Pen": "touches in the box",
    "Att_stats_possession": "dribbles attempted", "Won": "aerial duels won", "shot_dist": "shot distance",
    "box_share": "share of touches in the box", "Clr": "clearances", "Blocks_stats_defense": "blocks",
    "Crs": "crosses", "pass_length": "pass length",
}

st.set_page_config(page_title="OL Scouting", page_icon="⚽", layout="wide")
st.html(Path("style.css"))


# ---------------- data ----------------
@st.cache_data
def load_app_data():
    data = {}
    for pos in POSITIONS:
        info = pd.read_csv(f"app_data/info_{pos}.csv")
        X = pd.read_csv(f"app_data/features_{pos}.csv")
        proba = pd.read_csv(f"app_data/proba_{pos}.csv")
        X_scaled = StandardScaler().fit_transform(X)
        data[pos] = (info, X, X_scaled, proba)
    styles = pd.read_csv("app_data/team_style.csv", index_col="Squad")
    logos = pd.read_csv("app_data/logos.csv", index_col="Squad")["logo"]
    return data, styles, logos


try:
    data, styles, logos = load_app_data()
except FileNotFoundError:
    st.error("The app data is missing. Run `python prepare_app_data.py` first.")
    st.stop()

all_info = pd.concat([data[pos][0] for pos in POSITIONS])
leagues = all_info.groupby("Squad")["Comp"].first().str.split(" ", n=1).str[1]   # "fr Ligue 1" -> "Ligue 1"


# ---------------- small helpers ----------------
def crest(team, size):
    if team in logos.index:
        return f'<img class="crest" src="{logos[team]}" alt="" style="width:{size}px;height:{size}px">'
    return f'<span class="crest no-logo" style="width:{size}px;height:{size}px">{escape(team[:2])}</span>'


def ordinal(n):
    if n % 100 in (11, 12, 13):
        return f"{n}th"
    return f"{n}" + {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def euros(value):
    if pd.isna(value):
        return "Unknown"
    return f"€{value:.1f}M".replace(".0M", "M")


def why_he_fits(target, player, stats):
    """Compare two players in scaled units: what they share and the biggest difference."""
    gap = pd.Series(player - target, index=stats)
    target = pd.Series(target, index=stats)
    player = pd.Series(player, index=stats)

    # stats where both are clearly above (or both clearly below) the average for the position
    both = pd.concat([target.abs(), player.abs()], axis=1).min(axis=1)
    shared = both[(target * player > 0) & (both >= 0.5) & (gap.abs() < 0.75)].sort_values(ascending=False).index[:3]
    high = [STATS[s] for s in shared if target[s] > 0]
    low = [STATS[s] for s in shared if target[s] < 0]
    if len(shared) > 0:
        good = "Both " + ", ".join(word + " on " + " and ".join(names) for word, names in [("high", high), ("low", low)] if names)
    else:
        good = "Closest on " + " and ".join(STATS[s] for s in gap.abs().sort_values().index[:2])

    s = gap.abs().idxmax()
    if abs(gap[s]) < 0.75:
        return good, "No big difference in their stats"
    return good, ("Higher" if gap[s] > 0 else "Lower") + " on " + STATS[s]


# ---------------- choices ----------------
st.html("""<header class="top"><h1>OL Scouting</h1>
<p>Find a replacement who plays the same way, in a team that plays like yours.</p>
<span>Big 5 leagues, 2024/25</span></header>""")

c1, c2, c3, c4, c5 = st.columns([3, 3, 2, 2, 2], gap="medium")

teams = sorted(styles.index)
team = c1.selectbox("Team", teams, index=teams.index("Lyon"), format_func=lambda t: f"{t} ({leagues[t]})")

options = [(pos, i) for pos in POSITIONS for i in data[pos][0].index[data[pos][0]["Squad"] == team]]
names = [data[pos][0].loc[i, "Player"] for pos, i in options]
start = names.index("Tanner Tessmann") if "Tanner Tessmann" in names else 0
pos, i = c2.selectbox("Player to replace", options, index=start,
                      format_func=lambda o: f"{data[o[0]][0].loc[o[1], 'Player']} ({o[0]})")

max_age = c3.slider("Maximum age", 18, 38, 27)
max_value = c4.select_slider("Maximum value", [1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100, None], value=25,
                             format_func=lambda v: "No limit" if v is None else f"€{v}M",
                             help="Transfermarkt value in summer 2025. The real transfer fee can be higher or lower.")
weight = c5.slider("Style importance", 0.0, 1.0, 0.5, 0.1,
                   help="0 = only compare the players. 1 = the team's style counts as much as the player's.")

# ---------------- the model ----------------
info, X, X_scaled, proba = data[pos]
team_dist = team_distance(styles, team)
team_rank = team_dist.drop(team).rank(method="first").astype(int)
top5 = recommend(i, X_scaled, info, proba, team_dist, team=team, max_age=max_age, max_value=max_value,
                 top=5, team_weight=weight)

# score 0 = same player in the same team, 1 + weight = a typical player in a typical team
top5["fit"] = (100 * (1 - top5["score"] / (1 + weight))).clip(lower=0).round().astype(int)

# ---------------- the player ----------------
me = info.loc[i]
roles = proba.loc[i].sort_values(ascending=False)
role_text = " / ".join(f"{r} {p:.0%}" for r, p in roles.items() if p >= 0.1)
closest = "".join(f'<li>{crest(t, 38)}<span>{escape(t)}</span></li>' for t in team_rank.sort_values().index[:5])

st.html(f"""<section class="player">
  <div class="who">{crest(team, 84)}
    <div><h2>{escape(me["Player"])}</h2>
      <p>{escape(team)}, {leagues[team]}</p>
      <p class="role">{role_text}</p></div>
  </div>
  <dl><div><dt>Position</dt><dd>{POSITIONS[pos]}</dd></div>
      <div><dt>Age</dt><dd>{me["Age"]:.0f}</dd></div>
      <div><dt>Value</dt><dd>{euros(me["value_m"])}</dd></div>
      <div><dt>Minutes</dt><dd>{me["Min"]:,.0f}</dd></div></dl>
  <div class="similar"><h3>Teams that play most like {escape(team)}</h3><ul>{closest}</ul></div>
</section>""")

# ---------------- the shortlist ----------------
if top5.empty:
    st.info("No player matches. Try a higher maximum age or value.")
    st.stop()

rows = ""
for n, (j, p) in enumerate(top5.iterrows(), start=1):
    good, watch = why_he_fits(X_scaled[i], X_scaled[j], X.columns)
    rows += f"""<tr>
      <td class="rank">{n}</td>
      <td class="name">{crest(p["Squad"], 44)}<div><b>{escape(p["Player"])}</b>
          <span>{escape(p["Squad"])}, {leagues[p["Squad"]]}</span></div></td>
      <td class="num" data-label="Age">{p["Age"]:.0f}</td>
      <td class="num" data-label="Value">{euros(p["value_m"])}</td>
      <td class="num" data-label="Minutes">{p["Min"]:,.0f}</td>
      <td class="fit" data-label="Fit"><b>{p["fit"]}</b><i><u style="width:{p["fit"]}%"></u></i></td>
      <td class="why"><p>{good}.</p>
          <p>{escape(p["Squad"])}: {ordinal(team_rank[p["Squad"]])} closest style to {escape(team)} out of {len(team_rank)} teams.</p>
          <p class="watch">{watch}.</p></td>
    </tr>"""

st.html(f"""<section class="shortlist"><h2>Top {len(top5)} to replace {escape(me["Player"])}</h2>
<table><thead><tr><th>#</th><th>Player</th><th class="num">Age</th><th class="num">Value</th><th class="num">Minutes</th>
<th>Fit</th><th>Why he fits, and the main difference</th></tr></thead><tbody>{rows}</tbody></table></section>""")

# ---------------- compare two players ----------------
st.html('<h2 class="compare-title">Compare their stats</h2>')
j = st.radio("Compare with", list(top5.index), format_func=lambda x: info.loc[x, "Player"],
             horizontal=True, label_visibility="collapsed")

percentiles = (X.rank(pct=True) * 100).round()
bars = ""
for stat in X.columns:
    a, b = percentiles.loc[i, stat], percentiles.loc[j, stat]
    label = STATS[stat][0].upper() + STATS[stat][1:]
    bars += f"""<div class="stat"><span>{label}</span>
      <div class="line"><i style="left:{min(a, b)}%;width:{abs(a - b)}%"></i>
        <em class="a" style="left:{a}%"></em><em class="b" style="left:{b}%"></em></div>
      <span class="a">{a:.0f}</span><span class="b">{b:.0f}</span></div>"""

st.html(f"""<section class="compare">
<p class="legend"><span class="a">{escape(me["Player"])}</span><span class="b">{escape(info.loc[j, "Player"])}</span></p>
{bars}
<p class="note">Percentile among the {len(X)} {POSITIONS[pos].lower()}s with 900+ minutes. 90 means higher than 90% of them.
Stats are relative to each player's own team.</p></section>""")

# ---------------- explanations ----------------
with st.expander("How the fit is calculated, and what it does not know"):
    st.markdown(f"""
**Fit** mixes two distances: how different the player's stats are, and how different his team's style is
(it counts {weight:.1f} times as much). 100 would be the same player in the same team, 0 is a typical
{POSITIONS[pos].lower()} in a typical team. Only players with at least a 30% chance of playing the same role are kept.

**Roles** come from a Gaussian mixture model, so a player can be a mix of several roles.

**Value** is the Transfermarkt value in summer 2025, not the price the club would ask. With a limit, players
without a known value are left out.

**Not in the data:** preferred foot and side (a left back can be replaced by a right back here), wages, contract length, injuries, and anything after the 2024/25 season.
""")
st.html('<p class="footer">Stats: FBref via Kaggle. Values: Transfermarkt via Kaggle. Crests belong to their clubs. Student project, not affiliated with any club.</p>')
