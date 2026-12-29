"""Live scores, player stat lines and a line tracker. Source: ESPN's unofficial feed."""
import json
import urllib.request

import pandas as pd
import streamlit as st

BASE = "https://site.api.espn.com/apis/site/v2/sports"
SPORTS = {"NFL": "football/nfl", "NBA": "basketball/nba"}


@st.cache_data(ttl=10, show_spinner=False)
def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def player_lines(summary):
    """{player: {stat name: text value}} from a game's box score."""
    players = {}
    for side in summary.get("boxscore", {}).get("players", []):
        team = side["team"]["abbreviation"]
        for group in side["statistics"]:
            labels = group.get("labels") or group.get("names") or []
            prefix = f"{group['name'].title()} " if group.get("name") else ""
            for a in group.get("athletes", []):
                if a.get("stats"):
                    name = f"{a['athlete']['displayName']} ({team})"
                    players.setdefault(name, {}).update(
                        {prefix + label: value for label, value in zip(labels, a["stats"])})
    return players


def number(text):
    """'3-7' and '21/30' count the made value."""
    try:
        return float(str(text).replace("/", "-").split("-")[0])
    except ValueError:
        return None


def elapsed(status, sport):
    """Share of regulation time played, from 0 to 1."""
    if status["type"]["state"] == "post":
        return 1.0
    length = 900 if sport == "NFL" else 720
    played = (status.get("period", 1) - 1) * length + length - status.get("clock", length)
    return min(max(played / (4 * length), 0.0), 1.0)


def rates(stats):
    """Turn made-attempted stats such as 3-7 or 21/30 into percentages."""
    out = {}
    for label, text in stats.items():
        parts = str(text).replace("/", "-").split("-")
        if ("FG" in label or "3PT" in label or "FT" in label or "C/ATT" in label) and len(parts) == 2:
            made, tried = number(parts[0]), number(parts[1])
            if made is not None and tried:
                out[label] = f"{made / tried:.0%}"
    return out


def play_feed(summary, sport):
    """Every play so far, newest first."""
    if sport == "NBA":
        plays = summary.get("plays", [])
    else:
        drives = summary.get("drives", {})
        everything = drives.get("previous", []) + ([drives["current"]] if drives.get("current") else [])
        # The current drive can also appear in the previous list, so de-duplicate by play id
        plays = list({p["id"]: p for d in everything for p in d.get("plays", [])}.values())
    return pd.DataFrame([{
        "Quarter": p.get("period", {}).get("number"),
        "Clock": p.get("clock", {}).get("displayValue"),
        "Play": p.get("text", ""),
        "Score (away-home)": f"{p.get('awayScore', '')}-{p.get('homeScore', '')}",
        "Scoring": "✅" if p.get("scoringPlay") else "",
    } for p in reversed(plays)])


def box_score(summary):
    """One table per team (and per stat category in the NFL)."""
    for side in summary.get("boxscore", {}).get("players", []):
        st.write(f"**{side['team']['abbreviation']}**")
        for group in side["statistics"]:
            labels = group.get("labels") or group.get("names") or []
            rows = [{"Player": a["athlete"]["displayName"], **dict(zip(labels, a["stats"]))}
                    for a in group.get("athletes", []) if a.get("stats")]
            if rows:
                if group.get("name"):
                    st.caption(group["name"].title())
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


@st.fragment(run_every="15s")
def live(sport):
    try:
        events = get(f"{BASE}/{SPORTS[sport]}/scoreboard").get("events", [])
    except Exception as error:
        st.warning(f"Live scores are unavailable: {error}")
        return
    if not events:
        st.info("No games on the scoreboard right now.")
        return

    games = {}
    for e in events:
        teams = {c["homeAway"]: c for c in e["competitions"][0]["competitors"]}
        away, home = teams["away"], teams["home"]
        games[e["id"]] = (f"{away['team']['abbreviation']} {away.get('score', 0)} at "
                          f"{home['team']['abbreviation']} {home.get('score', 0)}",
                          e["status"]["type"]["shortDetail"], e["status"]["type"]["state"],
                          elapsed(e["status"], sport))

    st.dataframe(pd.DataFrame([{"Game": g, "Status": s} for g, s, _, _ in games.values()]),
                 hide_index=True, width="stretch")
    # Labels use matchup names only, so the selection survives score changes
    game = st.selectbox("Game to follow", list(games), key=f"game_{sport}",
                        format_func=lambda i: next(e["shortName"] for e in events if e["id"] == i))
    score, status, state, done = games[game]
    st.subheader(score)
    st.caption(f"{status}. Refreshes every 15 seconds.")
    if state == "pre":
        st.info("Player stats appear once the game starts.")
        return

    try:
        summary = get(f"{BASE}/{SPORTS[sport]}/summary?event={game}")
        players = player_lines(summary)
        feed = play_feed(summary, sport)
    except Exception as error:
        st.warning(f"Box score unavailable: {error}")
        return
    plays_col, box_col = st.columns([3, 2])
    with plays_col:
        st.write("**Play by play**")
        if feed.empty:
            st.info("No plays posted yet.")
        else:
            st.info(feed.iloc[0]["Play"])  # most recent play
            st.dataframe(feed, hide_index=True, width="stretch", height=600)
    with box_col:
        st.write("**Box score**")
        with st.container(height=690):
            box_score(summary)

    st.write("**Player stats**")
    if not players:
        st.info("No player stats yet.")
        return
    name = st.selectbox("Player", sorted(players), index=None, key=f"player_{sport}_{game}")
    if name is None:
        return
    stats = players[name]
    st.dataframe(pd.DataFrame([stats]), hide_index=True, width="stretch")

    percentages = rates(stats)
    if percentages:
        for col, (label, value) in zip(st.columns(len(percentages)), percentages.items()):
            col.metric(f"{label} %", value)

    st.write("**Track a line**")
    stat = st.selectbox("Stat", list(stats), key=f"stat_{sport}_{game}_{name}")
    line = st.number_input("Line", min_value=0.0, step=0.5, key=f"line_{sport}_{game}_{name}_{stat}")
    value = number(stats[stat])
    if value is None or line == 0:
        return
    st.progress(min(max(value / line, 0.0), 1.0), text=f"{value / line:.0%} of the line")
    a, b = st.columns(2)
    a.metric("Game played", f"{done:.0%}")
    if state == "in" and done >= 0.15:
        b.metric("On pace for", f"{value / done:.1f}", f"{value / done - line:+.1f} vs line")
    if value > line:
        st.success(f"{value:g} of {line:g}: over the line.")
    elif state == "post":
        st.error(f"Final: {value:g}, {'even with' if value == line else 'under'} the {line:g} line.")
    else:
        st.info(f"{value:g} so far, {line - value:g} from the line.")


st.set_page_config(layout="wide")
st.title("Live games")
live(st.radio("Sport", list(SPORTS), horizontal=True))
