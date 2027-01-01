"""Bet tracker page. Picks last for the visit; download the file to keep them."""
import pandas as pd
import streamlit as st

st.title("Bet tracker")
upload = st.file_uploader("Load a saved tracker file", type="csv")
if upload and st.session_state.get("loaded") != upload.file_id:
    st.session_state["bets"] = pd.read_csv(upload).fillna("").to_dict("records")
    st.session_state["loaded"] = upload.file_id

bets = st.session_state.get("bets", [])
if not bets:
    st.info("Save a pick from a player's Prop line tab, or load your file.")
else:
    table = st.data_editor(pd.DataFrame(bets), hide_index=True, num_rows="dynamic", key=f"edit_{len(bets)}",
                           column_config={"Result": st.column_config.SelectboxColumn(
                               options=["Pending", "Win", "Loss", "Push"])})
    done = table[table["Result"].isin(["Win", "Loss"])]
    if len(done):
        st.write("**Record by rating**")
        record = done.groupby("Rating")["Result"].agg(
            Picks="size", Wins=lambda r: (r == "Win").sum())
        record["Win %"] = (100 * record["Wins"] / record["Picks"]).round(1)
        st.dataframe(record)
    st.download_button("Download tracker", table.to_csv(index=False), "my_bets.csv", "text/csv")
    st.caption("Download after editing: closing or refreshing the page clears the picks.")
