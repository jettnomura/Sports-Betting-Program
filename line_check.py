"""Shared prop line checker used by the NFL and NBA pages."""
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


def line_checker(games, stats, season, opp, opp_column, when, key):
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

    games = games.sort_values(when, ascending=False)
    games = games.assign(Value=games[usable[stat]].fillna(0).sum(axis=1))
    if games.empty:
        st.info("No games found for this player.")
        return
    current = games[games["season"] == season]
    samples = {"Last 5": current.head(5), "Last 10": current.head(10), "Last 20": games.head(20),
               "Season": current, f"vs {opp}": games[games[opp_column] == opp], "Since 2016": games}
    columns = st.columns(3) + st.columns(3)
    for column, (label, sample) in zip(columns, samples.items()):
        tile(column, label, sample["Value"], line, side)

    view = st.radio("Chart", list(samples), index=1, horizontal=True, key=f"view_{key}")
    shown = samples[view].head(30).iloc[::-1]  # oldest on the left
    if shown.empty:
        st.info("No games in this sample.")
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
        table = log[[c for c in ("season", date, opponent, "minutes") if c in log]].rename(
            columns={"season": "Season", "game_date": "Date", "week": "Week", opponent: "Opponent",
                     "minutes": "Minutes"})
        for stat, parts in stats.items():
            if stat in rows[0]:  # same stats as the averages above
                table[stat] = log[parts].fillna(0).sum(axis=1)
        st.dataframe(table, hide_index=True, width="stretch")
    st.caption("A teammate counts as out if he has no box score for that game. "
               "After a mid-season trade, games before he arrived also count as out.")
