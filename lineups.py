"""Expected starters, taken from each team's most recent game. Source: ESPN's unofficial feed."""
import json
import unicodedata
import urllib.request

import pandas as pd
import streamlit as st

from line_check import basketball_day

BASE = "https://site.api.espn.com/apis/site/v2/sports"
ESPN_NAMES = {"LA": "LAR", "WAS": "WSH"}  # nflverse spellings that differ from ESPN


@st.cache_data(ttl=900, show_spinner=False)
def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.nba.com/"})
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response)


# NBA.com team codes that ESPN spells differently
NBA_CODES = {"GSW": "GS", "NYK": "NY", "SAS": "SA", "NOP": "NO", "UTA": "UTAH", "WAS": "WSH"}


def name_key(name):
    """Compare names across sites without accents, punctuation or suffixes."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    words = "".join(c for c in plain if c.isalnum() or c == " ").split()
    return " ".join(w for w in words if w not in ("jr", "sr", "ii", "iii", "iv"))


def official_nba(abbr):
    """(note, starters) from NBA.com's daily lineups, or None if not posted for this team."""
    day = basketball_day("nba")[0]
    data = get(f"https://stats.nba.com/js/data/leaders/00_daily_lineups_{day:%Y%m%d}.json")
    for game in data.get("games", []):
        for side in (game.get("homeTeam", {}), game.get("awayTeam", {})):
            code = side.get("teamAbbreviation")
            if NBA_CODES.get(code, code) != abbr:
                continue
            players = side.get("players", [])
            five = {p["playerName"]: p for p in players if p.get("position")}
            if len(five) != 5:
                return None
            confirmed = all(p.get("lineupStatus") == "Confirmed" for p in five.values())
            out = sorted({p["playerName"] for p in players if p.get("rosterStatus") == "Inactive"})
            note = f"NBA.com: {'CONFIRMED' if confirmed else 'Expected'} for {day:%b %d}."
            if out:
                note += f" Inactive: {', '.join(out)}."
            return note, [(p["position"], name) for name, p in five.items()]
    return None


def likely_starters(path, abbr):
    """(source note, [(role, player name)]) for one team."""
    if path == "basketball/nba":
        try:
            official = official_nba(abbr)
            if official:
                return official
        except Exception:
            pass  # fall back to the last game's starters
    if path == "football/nfl":
        abbr = ESPN_NAMES.get(abbr, abbr)
    listing = get(f"{BASE}/{path}/teams?limit=1000")["sports"][0]["leagues"][0]["teams"]
    team = next(t["team"]["id"] for t in listing if t["team"]["abbreviation"] == abbr)
    finished = []
    for kind in (2, 3):
        for e in get(f"{BASE}/{path}/teams/{team}/schedule?seasontype={kind}").get("events", []):
            if e["competitions"][0]["status"]["type"]["completed"]:
                finished.append((e["date"], e["id"]))
    date, game = max(finished)
    sides = get(f"{BASE}/{path}/summary?event={game}")["boxscore"]["players"]
    groups = next(s["statistics"] for s in sides if str(s["team"]["id"]) == str(team))

    if path.startswith("basketball"):
        return f"Starters from the game on {date[:10]}.", [((a["athlete"].get("position") or {}).get("abbreviation", ""),
                            a["athlete"]["displayName"])
                           for a in groups[0]["athletes"] if a.get("starter")]

    def leaders(category, count, skip=()):
        """Players with the most attempts, carries or catches."""
        group = next((g for g in groups if g.get("name") == category), None)
        if not group:
            return []
        def volume(a):
            first = str(a["stats"][0]).split("/")[-1]
            return float(first) if first.replace(".", "").isdigit() else 0
        players = sorted(group["athletes"], key=volume, reverse=True)
        return [a["athlete"]["displayName"] for a in players if a["athlete"]["displayName"] not in skip][:count]

    qb = leaders("passing", 1)
    rb = leaders("rushing", 1, qb)
    catchers = leaders("receiving", 3, rb)
    return f"Leaders from the game on {date[:10]}.", ([("QB", n) for n in qb] + [("RB", n) for n in rb] + [("WR/TE", n) for n in catchers])


def show_lineups(path, teams):
    st.subheader("Expected starters")
    injuries = {}
    if path in ("football/nfl", "basketball/nba"):
        try:
            injuries = {i["athlete"]["displayName"]: i.get("status")
                        for t in get(f"{BASE}/{path}/injuries")["injuries"] for i in t["injuries"]}
        except Exception:
            st.caption("Injury list unavailable.")
    for column, abbr in zip(st.columns(len(teams)), teams):
        with column:
            st.write(f"**{abbr}**")
            try:
                note, players = likely_starters(path, abbr)
                st.dataframe(pd.DataFrame([{"Pos": role, "Player": name, "Status": injuries.get(name, "")}
                                           for role, name in players]), hide_index=True, width="stretch")
                st.caption(note)
            except Exception:
                st.write("Lineup unavailable.")
    st.caption("Not confirmed unless it says so. Check news before game time.")


ORDER = {"PG": 0, "G": 0.5, "SG": 1, "SF": 2, "F": 2.5, "PF": 3, "C": 4}


def show_matchups(path, team, opp, searched, season_games):
    """Pair the two expected starting fives by position.

    season_games: this season's box scores with athlete_display_name, pos, points, rebounds, assists.
    """
    st.subheader("Projected matchups")
    info = season_games.groupby("athlete_display_name").agg(
        pos=("pos", "last"), pts=("points", "mean"), reb=("rebounds", "mean"), ast=("assists", "mean"))
    injuries = {}
    if path == "basketball/nba":
        try:
            injuries = {i["athlete"]["displayName"]: i.get("status")
                        for t in get(f"{BASE}/{path}/injuries")["injuries"] for i in t["injuries"]}
        except Exception:
            st.caption("Injury list unavailable.")
    fives, notes = [], []
    info.index = [name_key(n) for n in info.index]
    info = info[~info.index.duplicated()]
    for abbr in (team, opp):
        try:
            note, players = likely_starters(path, abbr)
            notes.append(f"**{abbr}:** {note}")
        except Exception:
            st.write(f"Lineup unavailable for {abbr}.")
            return

        def smallest_first(player):
            role, name = player
            if name_key(name) not in info.index:
                return (ORDER.get(role, 2.5), 0)
            row = info.loc[name_key(name)]
            return (ORDER.get(row["pos"], 2.5), row["reb"] - row["ast"])

        fives.append(sorted(players, key=smallest_first))

    def describe(player):
        role, name = player
        row = info.loc[name_key(name)] if name_key(name) in info.index else None
        status = f" ({injuries[name]})" if name in injuries else ""
        star = "★ " if name_key(name) == name_key(searched) else ""
        line = "-" if row is None else f"{row['pts']:.1f} / {row['reb']:.1f} / {row['ast']:.1f}"
        return (role if row is None else row["pos"]), star + name + status, line

    rows = []
    for mine, theirs in zip(*fives):
        pos, name, line = describe(mine)
        their_pos, guard, guard_line = describe(theirs)
        rows.append({"Pos": pos, team: name, f"{team} PTS/REB/AST": line,
                     f"Likely guarded by ({opp})": guard, "Their pos": their_pos,
                     f"{opp} PTS/REB/AST": guard_line})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    for note in notes:
        st.caption(note)
    if name_key(searched) not in [name_key(n) for _, n in fives[0]]:
        st.caption(f"{searched} is not in the {team} starting five shown.")
    st.caption("Pairings are estimated by position. Teams switch, "
               "cross-match and change lineups, so this is not a confirmed defensive assignment.")
