"""Team picks: spread, total and winner leans from season scoring. Source: ESPN's unofficial feed."""
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import pandas as pd
import streamlit as st

from college import poll
from lineups import show_lineups
from line_check import basketball_day

BASE = "https://site.api.espn.com/apis/site/v2/sports"
NOW = datetime.now(timezone.utc)
FOOTBALL_YEAR, HOOPS_YEAR = NOW.year - (NOW.month < 7), NOW.year + (NOW.month >= 9)
# path, season, home advantage in points, gap from the line needed to call a lean, scoreboard filter
SPORTS = {
    "NFL": ("football/nfl", FOOTBALL_YEAR, 1.5, 3, ""),
    "NBA": ("basketball/nba", HOOPS_YEAR, 2.5, 4, ""),
    "College football": ("football/college-football", FOOTBALL_YEAR, 2.5, 4, "?groups=80&limit=300"),
    "College basketball": ("basketball/mens-college-basketball", HOOPS_YEAR, 3.0, 4, "?groups=50&limit=500"),
}


@st.cache_data(ttl=900, show_spinner=False)
def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response)


def results(path, team_id, season):
    """(points for, points against) for each finished game, oldest first."""
    games = []
    for kind in (2, 3):  # regular season, then postseason
        data = get(f"{BASE}/{path}/teams/{team_id}/schedule?season={season}&seasontype={kind}")
        for event in data.get("events", []):
            comp = event["competitions"][0]
            if not comp["status"]["type"]["completed"]:
                continue
            sides = {str(c["team"]["id"]): c for c in comp["competitors"]}
            mine = sides.pop(str(team_id))
            other = next(iter(sides.values()))
            games.append((float(mine["score"]["value"]), float(other["score"]["value"]), event["date"][:10],
                          other["team"].get("abbreviation", "?"), mine["homeAway"], event["id"],
                          (other.get("curatedRank") or {}).get("current")))
    table = pd.DataFrame(games, columns=["for", "against", "date", "opponent", "site", "id", "opp_rank"])
    return table.sort_values("date", ignore_index=True)


def record(games):
    wins = int((games["for"] > games["against"]).sum())
    return f"{wins}-{len(games) - wins}"


def profile(games, game_day):
    """Situation numbers for one team."""
    won = (games["for"] > games["against"]).tolist()
    streak = 0
    for result in reversed(won):
        if result != won[-1]:
            break
        streak += 1
    margin = games["for"] - games["against"]
    return {"Home record": record(games[games["site"] == "home"]),
            "Road record": record(games[games["site"] == "away"]),
            "Streak": f"{'W' if won[-1] else 'L'}{streak}",
            "Avg margin": f"{margin.mean():+.1f}",
            "Last 5 margin": f"{margin.tail(5).mean():+.1f}",
            "Games decided by 7 or fewer": record(games[margin.abs() <= 7]),
            "Days since last game": str((game_day - pd.Timestamp(games["date"].iloc[-1])).days)}


IMPORTANT = re.compile(r"injur|\bout\b|doubtful|questionable|suspend|suspension|ruled|sidelined|surgery|"
                       r"bench|starter|starting|will start|\brest|return|opt[s -]?out|transfer|coach|fired|"
                       r"illness|weather|postpone", re.IGNORECASE)


@st.cache_data(ttl=1800, show_spinner="Checking team news...")
def team_news(team, league):
    """Headlines from the past 4 days as (important, date, title, link), important and newest first."""
    query = urllib.parse.quote(f'"{team}" {league} when:4d')
    request = urllib.request.Request(f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en",
                                     headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=10) as response:
        items = ET.fromstring(response.read()).findall("./channel/item")
    news = [(bool(IMPORTANT.search(i.findtext("title"))), parsedate_to_datetime(i.findtext("pubDate")),
             i.findtext("title"), i.findtext("link")) for i in items]
    return sorted(news, reverse=True)[:8]


def box_scores(path, abbr, games, now):
    """Every game with its score, plus the full box score for whichever one is chosen."""
    table = games.iloc[::-1]
    if table.empty:
        st.write("No finished games.")
        return
    extra = {}
    if now is not None:  # college only; ESPN uses 99 for unranked
        extra = {"Opp rank then": ["-" if pd.isna(r) else "NR" if r > 25 else str(int(r)) for r in table["opp_rank"]],
                 "Opp AP rank now": [str(now.get(t, "NR")) for t in table["opponent"]]}
    st.dataframe(pd.DataFrame({
        "Date": table["date"], "Opponent": table["opponent"], **extra, "Site": table["site"],
        "Result": ["W" if f > a else "L" if f < a else "T" for f, a in zip(table["for"], table["against"])],
        "Score": [f"{f:.0f}-{a:.0f}" for f, a in zip(table["for"], table["against"])]}),
        hide_index=True, width="stretch")
    labels = {g.id: f"{g.date} vs {g.opponent}" for g in table.itertuples()}
    chosen = st.selectbox("Open a box score", list(labels), format_func=labels.get, key=f"box_{abbr}")
    try:
        box = get(f"{BASE}/{path}/summary?event={chosen}")["boxscore"]
    except Exception as error:
        st.warning(f"Box score unavailable: {error}")
        return

    columns = {}
    for side in box.get("teams", []):
        columns[side["team"]["abbreviation"]] = {
            x.get("label") or x.get("name"): x.get("displayValue") for x in side.get("statistics", [])}
    if columns:
        st.write("**Team totals**")
        st.dataframe(pd.DataFrame(columns), width="stretch")
    for side in box.get("players", []):
        st.write(f"**{side['team']['abbreviation']} players**")
        for group in side["statistics"]:
            names = group.get("labels") or group.get("names") or []
            rows = [{"Player": a["athlete"]["displayName"], **dict(zip(names, a["stats"]))}
                    for a in group.get("athletes", []) if a.get("stats")]
            if rows:
                if group.get("name"):
                    st.caption(group["name"].title())
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def project(home, away, advantage):
    """Blend each offense with the other defense; recent games count a third."""
    def form(games):
        points = games[["for", "against"]]
        return (2 * points.mean() + points.tail(5).mean()) / 3
    h, a = form(home), form(away)
    home_points = (h["for"] + a["against"]) / 2 + advantage / 2
    away_points = (a["for"] + h["against"]) / 2 - advantage / 2
    return home_points, away_points


def favorite_margin(odds, home_abbr):
    """The line as expected home margin, from text such as 'KC -3.5'."""
    words = str(odds.get("details") or "").split()
    if words == ["EVEN"]:
        return 0.0
    if len(words) == 2:
        try:
            return -float(words[1]) if words[0] == home_abbr else float(words[1])
        except ValueError:
            return None
    return None


def save(game, market, pick, line, rating):
    st.session_state.setdefault("bets", []).append(
        {"Player": game, "Opponent": "", "Stat": market, "Pick": pick, "Line": line,
         "Rating": rating, "Result": "Pending"})


st.title("Team picks")
sport = st.radio("Sport", list(SPORTS), horizontal=True)
path, season, advantage, needed, query = SPORTS[sport]
try:
    if path.startswith("basketball"):
        events = basketball_day(path.split("/")[1], query.replace("?", "&"))[1]
    else:
        events = get(f"{BASE}/{path}/scoreboard{query}").get("events", [])
except Exception as error:
    st.error(f"Games could not be loaded: {error}")
    events = []
events = {e["id"]: e for e in events if e["status"]["type"]["state"] == "pre"}
if not events:
    st.info("No upcoming games on the scoreboard.")
    st.stop()
event = events[st.selectbox("Game", list(events), format_func=lambda i: events[i]["name"])]
comp = event["competitions"][0]
teams = {c["homeAway"]: c["team"] for c in comp["competitors"]}
home, away = teams["home"], teams["away"]
try:
    home_games, away_games = (results(path, t["id"], season) for t in (home, away))
except Exception as error:
    st.error(f"Team results could not be loaded: {error}")
    st.stop()

now = poll(path) if sport.startswith("College") else None
st.dataframe(pd.DataFrame([
    {**({} if now is None else {"AP rank": str(now.get(t["abbreviation"], "NR"))}), "Team": t["displayName"], "Games": len(g), "Wins": int((g["for"] > g["against"]).sum()),
     "Scored": round(g["for"].mean(), 1), "Allowed": round(g["against"].mean(), 1),
     "Last 5 scored": round(g["for"].tail(5).mean(), 1), "Last 5 allowed": round(g["against"].tail(5).mean(), 1)}
    for t, g in ((away, away_games), (home, home_games))]), hide_index=True, width="stretch")

if len(home_games) and len(away_games):
    st.subheader("Matchup details")
    day = pd.Timestamp(event["date"][:10])
    left, right = profile(away_games, day), profile(home_games, day)
    st.dataframe(pd.DataFrame({"": list(left), away["abbreviation"]: list(left.values()),
                               home["abbreviation"]: list(right.values())}), hide_index=True, width="stretch")

    meetings = home_games[home_games["opponent"] == away["abbreviation"]]
    st.write("**Head to head this season**")
    if meetings.empty:
        st.write("They have not played yet.")
    for m in meetings.itertuples():
        st.write(f"{m.date}: {home['abbreviation']} {m[1]:.0f}, {away['abbreviation']} {m.against:.0f}")

    shared = sorted(set(home_games["opponent"]) & set(away_games["opponent"]))
    st.write("**Common opponents (average margin)**")
    if shared:
        def versus(games, club):
            g = games[games["opponent"] == club]
            return round((g["for"] - g["against"]).mean(), 1)
        st.dataframe(pd.DataFrame([{"Opponent": c, away["abbreviation"]: versus(away_games, c),
                                    home["abbreviation"]: versus(home_games, c)} for c in shared]),
                     hide_index=True, width="stretch")
    else:
        st.write("None yet.")

show_lineups(path, [away["abbreviation"], home["abbreviation"]])

st.subheader("News that could affect this game")
for tab, team in zip(st.tabs([away["displayName"], home["displayName"]]), (away, home)):
    with tab:
        try:
            news = team_news(team["displayName"], sport.lower())
        except Exception as error:
            st.warning(f"News could not be loaded: {error}")
            continue
        if not news:
            st.write("No recent headlines found.")
        for important, when, title, link in news:
            safe = title.replace("[", "(").replace("]", ")").replace("$", "\\$")
            st.markdown(f"- {'⚠️ ' if important else ''}[{safe}]({link}) ({when:%b %d})")
st.caption("⚠️ marks headlines mentioning injuries, lineups, coaching or similar. It is a keyword match, "
           "so open the story to check. News does not change the projection or leans.")

st.subheader("Box scores this season")
for tab, team, played in zip(st.tabs([away["abbreviation"], home["abbreviation"]]), (away, home),
                             (away_games, home_games)):
    with tab:
        box_scores(path, f"{event['id']}_{team['abbreviation']}", played, now)

if min(len(home_games), len(away_games)) < 5:
    st.info("At least five finished games per team are needed for picks.")
    st.stop()
neutral = comp.get("neutralSite", False)
home_points, away_points = project(home_games, away_games, 0 if neutral else advantage)
margin, total = home_points - away_points, home_points + away_points
st.subheader(f"Projected: {away['abbreviation']} {away_points:.0f}, {home['abbreviation']} {home_points:.0f}")

odds = (comp.get("odds") or [{}])[0] or {}
game = f"{away['abbreviation']} at {home['abbreviation']}"
line = favorite_margin(odds, home["abbreviation"])
picks = [("Winner", home["abbreviation"] if margin > 0 else away["abbreviation"], f"by {abs(margin):.1f}",
          "Lean" if abs(margin) >= needed else "Close", None)]
if line is not None:
    gap = margin - line
    side, number = (home, -line) if gap > 0 else (away, line)
    picks.append(("Spread", f"{side['abbreviation']} {number:+g}", f"{abs(gap):.1f} points from the line",
                  "Lean" if abs(gap) >= needed else "No clear edge", number))
if odds.get("overUnder") is not None:
    gap = total - odds["overUnder"]
    picks.append(("Total", f"{'Over' if gap > 0 else 'Under'} {odds['overUnder']:g}",
                  f"{abs(gap):.1f} points from the line", "Lean" if abs(gap) >= needed else "No clear edge",
                  odds["overUnder"]))
for market, pick, detail, rating, number in picks:
    a, b = st.columns([4, 1])
    a.write(f"**{market}: {pick}** · {rating} ({detail})")
    b.button("Save", key=f"{event['id']}_{market}", on_click=save, args=(game, market, pick, number, rating))
if len(picks) == 1:
    st.caption("Spread and total are not posted for this game yet.")

if sport in ("NFL", "NBA"):
    st.write("**Players listed as out**")
    try:
        report = {str(t.get("id")): t["injuries"] for t in get(f"{BASE}/{path}/injuries")["injuries"]}
        for team in (away, home):
            out = [i["athlete"]["displayName"] for i in report.get(str(team["id"]), []) if i.get("status") == "Out"]
            st.write(f"{team['abbreviation']}: {', '.join(out) or 'none listed'}")
    except Exception:
        st.write("Injury list unavailable.")
st.caption("A simple scoring average. It does not adjust for injuries, rest, weather or strength of schedule "
           "(a big gap in college), and it has not been tested against past lines.")
