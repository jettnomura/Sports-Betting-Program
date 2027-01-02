"""One app for both sports. Run: streamlit run app.py"""
import streamlit as st

from college import basketball, football

page = st.navigation([
    st.Page("nfl_matchup.py", title="NFL", icon="🏈", default=True),
    st.Page("nba_matchup.py", title="NBA", icon="🏀"),
    st.Page(football, title="College FB", url_path="cfb", icon="🎓"),
    st.Page(basketball, title="College BB", url_path="cbb", icon="🎓"),
    st.Page("team_picks.py", title="Team picks", icon="🏟️"),
    st.Page("live.py", title="Live", icon="🔴"),
    st.Page("tracker.py", title="Tracker", icon="📒"),
], position="top")
page.run()
