"""
LLM call helpers: auxiliary one-off calls (summaries, suggested questions,
comparisons) and the main chat completion used by the RAG interface.
"""
import re
import streamlit as st
from config import client


def quick_llm_call(prompt_text, model_name, max_tok=200):
    """One-off LLM call for lightweight auxiliary tasks. Also feeds the
    usage dashboard."""
    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt_text}],
            temperature=0.3,
            max_tokens=max_tok,
        )
        if getattr(resp, "usage", None):
            st.session_state.token_stats["prompt"] += resp.usage.prompt_tokens
            st.session_state.token_stats["completion"] += resp.usage.completion_tokens
            st.session_state.token_stats["total"] += resp.usage.total_tokens
        return resp.choices[0].message.content
    except Exception as e:
        return f"(auxiliary call failed: {e})"


def generate_summary(full_text, model_name):
    snippet = full_text[:4000]
    prompt = f"Summarize the following document in exactly 3 concise lines:\n\n{snippet}"
    return quick_llm_call(prompt, model_name, max_tok=150)


def generate_suggested_questions(full_text, model_name):
    snippet = full_text[:4000]
    prompt = (
        "Based on the following document, write exactly 3 short questions a user "
        "could ask to retrieve useful information from it. One question per line, "
        "no numbering, no extra commentary.\n\n" + snippet
    )
    raw = quick_llm_call(prompt, model_name, max_tok=120)
    lines = [re.sub(r"^[\d\.\-\)\s]+", "", l).strip() for l in raw.split("\n")]
    return [l for l in lines if l][:3]


def run_chat_completion(messages_with_system, model_name, temperature, max_tokens):
    """Main RAG chat call. Returns the response object (caller handles
    usage bookkeeping and content extraction)."""
    return client.chat.completions.create(
        model=model_name,
        messages=messages_with_system,
        temperature=temperature,
        max_tokens=max_tokens
    )
