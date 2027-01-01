"""One app for both sports. Run: streamlit run app.py"""
import streamlit as st

page = st.navigation([
    st.Page("nfl_matchup.py", title="NFL", icon="🏈", default=True),
    st.Page("nba_matchup.py", title="NBA", icon="🏀"),
    st.Page("live.py", title="Live", icon="🔴"),
    st.Page("tracker.py", title="Tracker", icon="📒"),
], position="top")
page.run()
