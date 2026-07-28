"""
Central configuration: environment variables, API client, Streamlit page
setup, and static pricing data used across the app.
"""
import os
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

st.set_page_config(page_title="AI Workspace & RAG Platform", page_icon="🤖", layout="wide")

# Approximate $ per 1M tokens (prompt, completion) for the cost estimate.
MODEL_PRICING = {
    "openai/gpt-4.1-mini": (0.15, 0.60),
    "google/gemini-2.0-flash-exp:free": (0.0, 0.0),
    "meta-llama/llama-3.1-8b-instruct:free": (0.0, 0.0),
    "mistralai/mistral-7b-instruct:free": (0.0, 0.0),
}
