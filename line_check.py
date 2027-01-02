"""Shared prop line checker used by the NFL and NBA pages."""
import re
from zoneinfo import ZoneInfo
from datetime import datetime, timedelta
import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

import altair as alt
import pandas as pd
import streamlit as st


def tile(column, label, values, line, side):
    """A colored hit-rate card."""
    if values.empty:
        big, small, color = "-", "no games", "#6b7280"
    else:
        hits = int((values > line).sum() if side == "Over" else (values < line).sum())
        rate = hits / len(values)
        big, small = f"{rate:.0%}", f"{hits} of {len(values)}"
        color = "#15803d" if rate >= 0.6 else "#b45309" if rate >= 0.45 else "#b91c1c"
    column.markdown(
        f"<div style='background:{color};color:white;border-radius:12px;padding:10px;text-align:center;"
        f"margin-bottom:8px'><div style='font-size:.8rem'>{label}</div>"
        f"<div style='font-size:1.6rem;font-weight:700'>{big}</div>"
        f"<div style='font-size:.75rem'>{small}</div></div>", unsafe_allow_html=True)


def full_log(games, usable, stat, line, opp, opp_column, when, season, key, charted):
    """Every game in the chosen group with its box score."""
    st.write("**Box scores**")
    choice = st.radio("Games to list", ["Games in the chart", f"All vs {opp}", "All this season", "All since 2016"],
                      horizontal=True, key=f"log_{key}")
    if choice == "Games in the chart":
        chosen = charted
    elif choice == f"All vs {opp}":
        chosen = games[games[opp_column] == opp]
    elif choice == "All this season":
        chosen = games[games["season"] == season]
    else:
        chosen = games
    if chosen.empty:
        st.info("No games to show.")
        return

    log = chosen[[*when, opp_column]].rename(columns={"season": "Season", "week": "Week", "game_date": "Date",
                                                     opp_column: "Opponent"})
    log[stat] = chosen["Value"]
    log["Result"] = ["Over" if v > line else "Under" if v < line else "Push" for v in chosen["Value"]]
    for column, label in [("home_away", "Home/Away"), ("minutes", "Minutes"), ("Snap %", "Snap %"), ("Routes", "Routes"),
                          ("field_goals_made", "FGM"), ("field_goals_attempted", "FGA"),
                          ("attempts", "Pass attempts"), ("targets", "Targets")]:
        if column in chosen:
            log[label] = chosen[column]
    # Every single stat the player has recorded in these games
    for label, parts in usable.items():
        if len(parts) == 1 and label not in log and chosen[parts[0]].fillna(0).any():
            log[label] = chosen[parts[0]]
    st.caption(f"{len(log)} games, newest first.")
    st.dataframe(log, hide_index=True, width="stretch")


def verdict(games, parts, line, side, season, opp, opp_column, peers, game_column, notes, key):
    """A rough rating of the bet from past results, the matchup and the odds offered."""
    st.subheader("Is this a good bet?")
    kind = st.radio("Odds format", ["American", "Multiplier", "Percent"], horizontal=True, key=f"kind_{key}")
    if kind == "American":
        odds = st.number_input("Odds offered, such as -110 or 120", value=-110, step=5, key=f"odds_{key}")
        if -100 < odds < 100:
            st.info("American odds are -100 or lower, or +100 or higher.")
            return
        needed = -odds / (-odds + 100) if odds < 0 else 100 / (odds + 100)
    elif kind == "Multiplier":
        payout = st.number_input("Total payout per 1 staked, such as 1.89", min_value=1.01, value=1.89,
                                 step=0.01, key=f"multi_{key}")
        needed = 1 / payout
    else:
        percent = st.number_input("Implied chance shown for your pick, such as 55", min_value=1.0,
                                  max_value=99.0, value=52.4, step=0.5, key=f"pct_{key}")
        needed = percent / 100
    current = games[games["season"] == season]
    if len(current) < 8:
        st.info("Not enough games this season to rate this bet (at least 8 needed).")
        return

    # What this opponent gives up in this stat to the player's position (1 = the most)
    totals = peers.groupby([opp_column, game_column])[parts].sum().sum(axis=1)
    ranks = totals.groupby(level=0).mean().rank(ascending=False, method="min")
    similar = current[current[opp_column].map(ranks).sub(ranks.get(opp, float("nan"))).abs() <= 6]

    rows, total, weight_sum = [], 0.0, 0.0
    for label, sample, weight in [("This season", current, 0.30), ("Last 10", current.head(10), 0.25),
                                  ("Last 5", current.head(5), 0.15), ("Similar defenses", similar, 0.20),
                                  (f"Against {opp}", games[games[opp_column] == opp], 0.10)]:
        if sample.empty:
            continue
        hits = int((sample["Value"] > line).sum() if side == "Over" else (sample["Value"] < line).sum())
        rate = (hits + 2.5) / (len(sample) + 5)  # small samples are pulled toward 50%
        total, weight_sum = total + weight * rate, weight_sum + weight
        rows.append({"Factor": label, "Hit": f"{hits} of {len(sample)}"})
    estimate = total / weight_sum

    if opp in ranks.index and len(ranks) > 1:
        ease = 1 - 2 * (ranks[opp] - 1) / (len(ranks) - 1)  # +1 gives up the most, -1 the least
        estimate += 0.05 * ease * (1 if side == "Over" else -1)
        rows.append({"Factor": "Opponent rank in this stat", "Hit": f"#{ranks[opp]:.0f} of {len(ranks)} (1 = most)"})

    edge = estimate - needed
    st.session_state[f"rating_{key}"] = "Good" if edge >= 0.05 else "No edge" if edge > -0.02 else "Poor"
    if edge >= 0.05:
        st.success("**Leans good.** The past data clears what these odds require.")
    elif edge > -0.02:
        st.warning("**No clear edge.** This is close to what the odds already require.")
    else:
        st.error("**Leans poor.** The past data falls short of what these odds require.")
    a, b = st.columns(2)
    a.metric("Rough estimate", f"{estimate:.0%}")
    b.metric("Needed to break even", f"{needed:.0%}")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    for note in notes:
        st.warning(note)
    st.caption("This is a rule of thumb that has not been tested against past betting results. "
               "Sportsbooks often know things it does not.")


def line_checker(games, stats, season, opp, opp_column, when, key, peers, game_column, notes):
    """games: one row per game played. stats: {label: [columns to add up]}. when: columns giving game order."""
    usable = {label: cols for label, cols in stats.items() if set(cols) <= set(games.columns)}
    with st.container(border=True):
        stat = st.radio("Market", list(usable), horizontal=True, key=f"stat_{key}")
        a, b = st.columns(2)
        line = b.number_input("Line", min_value=0.0, step=0.5, key=f"line_{key}_{stat}")
        side = a.radio("Pick", ["Over", "Under"], horizontal=True, key=f"side_{key}")
    if not line:
        st.info("Enter a line above 0, such as 24.5.")
        return

    # Filters apply to every card and chart below
    if "home_away" in games.columns:
        where = st.radio("Location", ["All", "Home", "Away"], horizontal=True, key=f"where_{key}")
        if where != "All":
            games = games[games["home_away"].astype(str).str.lower() == where.lower()]
    if "minutes" in games.columns:
        floor = st.slider("Only games with at least this many minutes", 0, 40, 0, key=f"min_{key}")
        games = games[games["minutes"] >= floor]

    games = games.sort_values(when, ascending=False)
    games = games.assign(Value=games[usable[stat]].fillna(0).sum(axis=1))
    if games.empty:
        st.info("No games found for this player.")
        return
    current = games[games["season"] == season]
    samples = {"Last 5": current.head(5), "Last 10": current.head(10), "Last 20": games.head(20),
               "Season": current, f"vs {opp}": games[games[opp_column] == opp], "Since 2016": games}
    values = games["Value"]
    hit = values > line if side == "Over" else values < line
    streak = int(hit.astype(int).cumprod().sum())  # newest game first
    recent = current if len(current) else games
    projection = (0.5 * recent["Value"].head(5).mean() + 0.3 * games["Value"].head(20).mean()
                  + 0.2 * recent["Value"].mean())
    a, b = st.columns(2)
    a.metric(f"Current {side.lower()} streak", f"{streak} games")
    b.metric("Simple projection", f"{projection:.1f}", f"{projection - line:+.1f} vs line", delta_color="off")
    columns = st.columns(3) + st.columns(3)
    for column, (label, sample) in zip(columns, samples.items()):
        tile(column, label, sample["Value"], line, side)

    st.session_state.pop(f"rating_{key}", None)
    verdict(games, usable[stat], line, side, season, opp, opp_column, peers, game_column, notes, key)

    name = next((games[c].iloc[0] for c in ("player_display_name", "athlete_display_name")
                 if c in games and len(games)), "Player")
    if st.button("Save this pick to the bet tracker", key=f"save_{key}"):
        st.session_state.setdefault("bets", []).append(
            {"Player": name, "Opponent": opp, "Stat": stat, "Pick": side, "Line": line,
             "Rating": st.session_state.get(f"rating_{key}", "Not rated"), "Result": "Pending"})
        st.success("Saved. Open the Tracker page.")

    st.write("**Other lines**")
    step = 5 if line >= 40 else 1
    ladder = [line + n * step for n in (-3, -2, -1, 0, 1, 2, 3) if line + n * step > 0]
    st.dataframe(pd.DataFrame([
        {"Line": v, **{label: f"{(s['Value'] > v).mean():.0%}" if side == "Over" else f"{(s['Value'] < v).mean():.0%}"
                       for label, s in samples.items() if len(s)}} for v in ladder]),
        hide_index=True, width="stretch")

    view = st.radio("Chart", list(samples), index=1, horizontal=True, key=f"view_{key}")
    shown = samples[view].head(30).iloc[::-1]  # oldest on the left
    if shown.empty:
        st.info("No games in this sample.")
        full_log(games, usable, stat, line, opp, opp_column, when, season, key, shown)
        return
    data = pd.DataFrame({
        "Game": range(len(shown)),
        "Opponent": shown[opp_column].to_numpy(),
        "When": shown[when].astype(str).agg(" · ".join, axis=1).to_numpy(),
        stat: shown["Value"].to_numpy(),
    })
    data["Result"] = ["Push" if v == line else "Hit" if (v > line) == (side == "Over") else "Miss"
                      for v in data[stat]]
    names = dict(enumerate(data["Opponent"]))
    x = alt.X("Game:O", title=None, axis=alt.Axis(labelExpr=f"{ {str(k): str(v) for k, v in names.items()} }[datum.value]"))
    bars = alt.Chart(data).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=x, y=alt.Y(f"{stat}:Q", title=stat),
        color=alt.Color("Result:N", legend=None,
                        scale=alt.Scale(domain=["Hit", "Miss", "Push"], range=["#22c55e", "#ef4444", "#9ca3af"])),
        tooltip=["When", "Opponent", stat, "Result"])
    rule = alt.Chart(pd.DataFrame({"line": [line]})).mark_rule(strokeDash=[6, 4], size=2, color="#9ca3af").encode(y="line:Q")
    st.altair_chart(bars + rule, width="stretch")
    full_log(games, usable, stat, line, opp, opp_column, when, season, key, shown.iloc[::-1])
    a, b, c = st.columns(3)
    a.metric("Average", f"{shown['Value'].mean():.1f}")
    b.metric("Median", f"{shown['Value'].median():.1f}")
    c.metric("Line", f"{line:g}")
    st.caption("Past results, not the chance of hitting next game. Games the player missed are not counted.")


def without_teammates(everyone, pid, team, season, stats, cols, key):
    """Averages in games where the chosen teammates did not play.

    cols: names of the player id, player name, team and game columns in `everyone`.
    """
    id_col, name_col, team_col, game_col = cols
    since = st.slider("Include seasons from", 2016, season, season, key=f"wo_since_{key}")
    squad = everyone[(everyone[team_col] == team) & (everyone["season"] >= since)]
    mine = squad[squad[id_col] == pid]
    if mine.empty:
        st.info("No games for this player with his current team in these seasons.")
        return

    others = squad[squad[id_col] != pid]
    names = others.drop_duplicates(id_col, keep="last").set_index(id_col)[name_col].to_dict()
    played = others.groupby(id_col).size()
    picked = st.multiselect("Teammates who are inactive", sorted(names, key=lambda i: -played[i]),
                            format_func=names.get, key=f"wo_{key}")
    if not picked:
        st.info("Choose one or more teammates.")
        return

    # Only count seasons in which every chosen teammate played for this team
    for mate in picked:
        mine = mine[mine["season"].isin(others.loc[others[id_col] == mate, "season"])]
    active = others[others[id_col].isin(picked)]
    someone_played = pd.MultiIndex.from_frame(mine[["season", game_col]]).isin(
        pd.MultiIndex.from_frame(active[["season", game_col]]))

    rows = []
    for label, games in [("All selected out", mine[~someone_played]),
                         ("At least one played", mine[someone_played]), ("All games", mine)]:
        row = {"Sample": label, "Games": len(games)}
        for stat, parts in stats.items():
            if set(parts) <= set(mine.columns) and mine[parts].fillna(0).to_numpy().any():
                row[stat] = round(games[parts].fillna(0).sum(axis=1).mean(), 1) if len(games) else None
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    out_games = mine[~someone_played]
    if out_games.empty:
        st.info("The player has no games with all of those teammates out.")
    else:
        st.write("**Game log with all selected teammates out**")
        date = "game_date" if "game_date" in out_games else "week"
        opponent = "opponent_team_abbreviation" if "opponent_team_abbreviation" in out_games else "opponent_team"
        log = out_games.sort_values(["season", date], ascending=False)
        table = log[[c for c in ("season", date, opponent, "minutes", "Snap %", "Routes") if c in log]].rename(
            columns={"season": "Season", "game_date": "Date", "week": "Week", opponent: "Opponent",
                     "minutes": "Minutes"})
        for stat, parts in stats.items():
            if stat in rows[0]:  # same stats as the averages above
                table[stat] = log[parts].fillna(0).sum(axis=1)
        st.dataframe(table, hide_index=True, width="stretch")
    st.caption("A teammate counts as out if he has no box score for that game. "
               "After a mid-season trade, games before he arrived also count as out.")


def american(price):
    """Decimal odds to American odds."""
    return f"+{(price - 1) * 100:.0f}" if price >= 2 else f"-{100 / (price - 1):.0f}"


def price_board(payloads):
    """Best price per side across sportsbooks, with value and arbitrage flags."""
    quotes = {}
    for payload in payloads:
        for book in payload.get("bookmakers", []):
            for market in book["markets"]:
                sides = {}
                for o in market["outcomes"]:
                    sides.setdefault((o["description"], o.get("point")), {})[o["name"]] = o["price"]
                for (name, line), price in sides.items():
                    if line is not None and {"Over", "Under"} <= price.keys():
                        quotes.setdefault((name, market["key"], line), []).append(
                            (book["title"], price["Over"], price["Under"]))
    rows = []
    for (name, market, line), books in quotes.items():
        # Consensus chance of the over, with each book's margin removed
        fair = sum((1 / o) / (1 / o + 1 / u) for _, o, u in books) / len(books)
        over = max(books, key=lambda b: b[1])
        under = max(books, key=lambda b: b[2])
        rows.append({
            "Player": name, "Market": market.replace("player_", "").replace("_", " "), "Line": line,
            "Best over": american(over[1]), "Over book": over[0],
            "Best under": american(under[2]), "Under book": under[0],
            "Over value %": round(100 * (fair * over[1] - 1), 1),
            "Under value %": round(100 * ((1 - fair) * under[2] - 1), 1),
            "Arbitrage": "Yes" if 1 / over[1] + 1 / under[2] < 1 else "",
            "Books": len(books),
        })
    if not rows:
        return
    st.write("**Best price by sportsbook**")
    table = pd.DataFrame(rows)
    fewest = st.slider("Minimum sportsbooks quoting the line", 1, 6, 3, key="min_books")
    table = table[table["Books"] >= fewest]
    st.dataframe(table.sort_values(["Over value %", "Under value %"], ascending=False),
                 hide_index=True, width="stretch")
    st.caption("Value compares the best price with the average of the books listed. Odds move quickly, "
               "so confirm a price before relying on it.")



@st.cache_data(ttl=1800, show_spinner="Looking for today's popular bets...")
def betting_headlines(sport):
    """Past day's articles on public betting and popular props, newest first, from Google News."""
    found = {}
    for topic in ("public betting percentages", "most bet player props", "popular player props today"):
        query = urllib.parse.quote(f"{sport} {topic} when:1d")
        request = urllib.request.Request(f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en",
                                         headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=10) as response:
            for item in ET.fromstring(response.read()).findall("./channel/item")[:10]:
                title = item.findtext("title")
                found[title] = (parsedate_to_datetime(item.findtext("pubDate")), title, item.findtext("link"))
    return sorted(found.values(), reverse=True)[:15]


def summarize_bets(headlines, players):
    """Players named most often, and headlines that state a specific pick."""
    titles = [title for _, title, _ in headlines]
    counts = {}
    for name in set(players):
        pattern = re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)
        mentions = sum(bool(pattern.search(t)) for t in titles)
        if mentions:
            counts[name] = mentions
    pick = re.compile(r"\b(over|under)\s+\d+(\.\d+)?|\b\d+\+|anytime (td|touchdown)", re.IGNORECASE)
    return sorted(counts.items(), key=lambda c: (-c[1], c[0]))[:8], [t for t in titles if pick.search(t)]


def popular_bets(sport, players):
    st.caption(f"{sport} articles from the past day. Open one to see which bets it reports as popular. "
               "Some are writers' picks rather than what people are actually betting.")
    try:
        headlines = betting_headlines(sport)
    except Exception as error:
        st.warning(f"Headlines could not be loaded: {error}")
        return
    if not headlines:
        st.info("Nothing posted in the past day.")
        return
    named, picks = summarize_bets(headlines, players)
    st.subheader("Today's summary")
    if named:
        st.write("**Most mentioned players:** " + ", ".join(f"{name} ({n})" for name, n in named))
    if picks:
        st.write("**Picks named in headlines:**")
        for title in picks[:8]:
            st.write("- " + title.replace("$", "\\$"))
    if not named and not picks:
        st.write("Today's headlines don't name specific players or picks. Open the articles below.")
    st.caption("Built from headlines only, so it misses picks inside the articles. A mention is not a "
               "recommendation, and the pick may say to avoid it.")
    st.subheader("Articles")
    for _, title, link in headlines:
        safe = title.replace("[", "(").replace("]", ")").replace("$", "\\$")
        st.markdown(f"- [{safe}]({link})")
    st.caption("Popular does not mean likely to win.")


def games_view(games, rows, score_column):
    """games: list of (away, home, note). rows: player matchup dicts with 'Team' and 'Matchup rank'."""
    table = pd.DataFrame(rows)
    for away, home, note in games:
        with st.expander(f"{away} at {home}  ·  {note}"):
            if table.empty:
                st.write("No players to show.")
                continue
            here = table[table["Team"].isin([away, home])]
            if here.empty:
                st.write("No players to show. The game may already be finished.")
                continue
            best = here.sort_values(["Matchup rank", score_column], ascending=[True, False]).head(8)
            st.dataframe(best, hide_index=True, width="stretch")


@st.cache_data(ttl=300, show_spinner=False)
def basketball_day(league, extra=""):
    """(date, events) for the earliest day that still has an unfinished game, by Eastern time.

    league: "nba" or "mens-college-basketball". Yesterday is checked so late games are not skipped.
    """
    today = datetime.now(ZoneInfo("America/New_York")).date()
    for offset in range(-1, 8):
        day = today + timedelta(days=offset)
        url = (f"https://site.api.espn.com/apis/site/v2/sports/basketball/{league}/scoreboard"
               f"?dates={day:%Y%m%d}{extra}")
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=15) as response:
            events = json.load(response).get("events", [])
        if any(e["status"]["type"]["state"] != "post" for e in events):
            return day, events
    return today, []
