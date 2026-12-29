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
