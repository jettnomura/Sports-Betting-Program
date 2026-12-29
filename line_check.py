"""Shared prop line checker used by the NFL and NBA pages."""
import pandas as pd
import streamlit as st


def line_checker(games, stats, season, opp, opp_column, when, key):
    """games: one row per game played. stats: {label: [columns to add up]}. when: columns giving game order."""
    usable = {label: cols for label, cols in stats.items() if set(cols) <= set(games.columns)}
    a, b = st.columns(2)
    stat = a.selectbox("Stat", list(usable), key=f"stat_{key}")
    line = b.number_input("Prop line", min_value=0.0, step=0.5, key=f"line_{key}_{stat}")
    if not line:
        st.info("Enter a line above 0, such as 24.5.")
        return

    games = games.sort_values(when, ascending=False)
    games = games.assign(Value=games[usable[stat]].fillna(0).sum(axis=1))
    current = games[games["season"] == season]
    rows = []
    for label, sample in [("Last 5 games", current.head(5)), ("Last 10 games", current.head(10)),
                          ("This season", current), (f"Against {opp}", games[games[opp_column] == opp]),
                          ("Since 2016", games)]:
        total = len(sample)
        if not total:
            continue
        over, under = int((sample["Value"] > line).sum()), int((sample["Value"] < line).sum())
        rows.append({"Sample": label, "Games": total, "Over": over, "Under": under, "Push": total - over - under,
                     "Over %": round(100 * over / total, 1), "Under %": round(100 * under / total, 1),
                     "Average": round(sample["Value"].mean(), 1)})
    if not rows:
        st.info("No games found for this player.")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.write("**Last 15 games**")
    recent = games.head(15)[[*when, opp_column, "Value"]].rename(columns={opp_column: "Opponent", "Value": stat})
    recent["Result"] = recent[stat].map(lambda v: "✅ Over" if v > line else "❌ Under" if v < line else "Push")
    st.dataframe(recent, hide_index=True, width="stretch")
    st.caption("Past results only. Games the player missed are not counted.")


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
    if not (~someone_played).any():
        st.info("The player has no games with all of those teammates out.")
    st.caption("A teammate counts as out if he has no box score for that game. "
               "After a mid-season trade, games before he arrived also count as out.")
