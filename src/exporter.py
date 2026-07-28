"""
Chat export helper.
"""
import streamlit as st


def export_chat_as_text():
    lines = []
    for m in st.session_state.get("messages", []):
        lines.append(f"[{m['role'].upper()}]\n{m['content']}\n")
    return "\n".join(lines) if lines else "No conversation yet."
