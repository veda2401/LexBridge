"""Streamlit UI. Run: streamlit run src/lexbridge/ui/app.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402

st.set_page_config(page_title="LexBridge", layout="wide", initial_sidebar_state="collapsed")

# Custom CSS for full-screen immersive view without any clutter or extra scrollbars
st.markdown("""
<style>
  #MainMenu, header, footer { display: none !important; height: 0 !important; }
  div[data-testid="stToolbar"] { display: none !important; }
  div[data-testid="stDecoration"] { display: none !important; }
  div[data-testid="stStatusWidget"] { display: none !important; }
  .stApp {
    background-color: #F7F4EE !important;
  }
  .block-container {
    padding-top: 0rem !important;
    padding-bottom: 0rem !important;
    padding-left: 0rem !important;
    padding-right: 0rem !important;
    max-width: 100% !important;
  }
  iframe {
    border: none !important;
    width: 100% !important;
    display: block;
  }
</style>
""", unsafe_allow_html=True)

# Render LexBridge Platform as the sole full-screen UI
web_file = Path(__file__).resolve().parent.parent / "web" / "index.html"
if web_file.exists():
    html_code = web_file.read_text(encoding="utf-8")
    components.html(html_code, height=980, scrolling=False)
else:
    st.info("LexBridge web platform frontend file not found.")
