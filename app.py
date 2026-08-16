import requests
import streamlit as st

import cards
import database
import rag

MAX_INPUT_CHARS = 2000

st.set_page_config(page_title="MTG Judge Assistant", layout="centered")


def ollama_running():
    try:
        requests.get("http://localhost:11434", timeout=3)
        return True
    except requests.RequestException:
        return False


with st.sidebar:
    st.title("MTG Judge Assistant")
    st.caption(
        "Answers Magic: The Gathering rules questions using the official "
        "Comprehensive Rules and Scryfall card data. Answers are AI-generated — "
        "confirm tournament-critical rulings with a certified judge."
    )

    st.subheader("System status")
    st.write("Ollama:", "🟢 running" if ollama_running() else "🔴 not running")
    st.write("Rules file:", "🟢 found" if rag.RULES_FILE.exists() else "🔴 missing")
    st.write("Rules database:", "🟢 ready" if database.database_ready() else "🔴 not built")
    st.write("Card database:", "🟢 loaded" if cards.cards_ready() else "🔴 missing")

    if rag.RULES_FILE.exists():
        if st.button("Build / rebuild rules database"):
            with st.spinner("Chunking, embedding, and storing the rules…"):
                count = rag.build_rules_database()
            st.success(f"Database built: {count} chunks stored.")
            st.rerun()

    st.divider()
    st.markdown(
        "**Tip:** reference cards with `[[Card Name]]`, e.g.\n"
        "`Does [[Lightning Bolt]] kill a 4/4 with damage on it?`"
    )
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.session_state.memory_summary = ""
        st.session_state.summarized_upto = 0
        st.rerun()

    st.divider()
    st.subheader("Memory")
    st.caption(
        f"Keeps the last {rag.MAX_HISTORY_MESSAGES} messages verbatim; older turns are "
        "compressed into a summary note. Everything lives in this browser session only "
        "and is gone when you close the tab or clear the conversation."
    )
    if st.session_state.get("memory_summary"):
        with st.expander("Current memory note"):
            st.write(st.session_state.memory_summary)
    if st.session_state.get("last_context_tokens"):
        used = st.session_state.last_context_tokens
        budget = st.session_state.last_context_budget
        st.caption(f"Last call: ~{used} tokens of {budget} context budget (estimate)")
        if used > budget * 0.8:
            st.warning("Context nearly full — oldest raw turns will matter less; summary carries them.")

if not rag.RULES_FILE.exists():
    st.error(
        f"Comprehensive Rules file not found at `{rag.RULES_FILE}`.\n\n"
        "Download the TXT from the official Wizards rules page and save it there, "
        "then reload this page."
    )
    st.stop()

if not database.database_ready():
    st.info("Rules database not built yet — use the sidebar button (one-time setup).")
    st.stop()

if not cards.cards_ready():
    st.warning(
        "Card database missing — `[[Card Name]]` lookups are disabled. "
        "Run `python download_data.py` to enable them."
    )

if "messages" not in st.session_state:
    st.session_state.messages = []
if "memory_summary" not in st.session_state:
    st.session_state.memory_summary = ""
    st.session_state.summarized_upto = 0

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved sources"):
                st.markdown(message["sources"])


def format_sources(result):
    """Human-readable source list for the expander (the class Challenge step)."""
    lines = []
    if result.get("rewritten_question") and result["rewritten_question"] != result["question"]:
        lines.append(f"*Search query (judge-speak rewrite):* {result['rewritten_question']}")
    for index, metadata in enumerate(result["metadata"]):
        rules = metadata.get("rules") or "no rule numbers detected"
        distance = result["distances"][index]
        via = f" — {metadata['via']}" if metadata.get("via") else f" — distance {distance:.3f}"
        lines.append(
            f"**{index + 1}.** {metadata['source']}, chunk {metadata['chunk_number']} "
            f"(rules: {rules}){via}"
        )
    if result["cards"]:
        lines.append("**Cards:** " + ", ".join(result["cards"]))
    return "\n\n".join(lines)


question = st.chat_input("Ask a rules question…")
if question:
    question = question.strip()

    # Input validation
    if not question:
        st.stop()
    if len(question) > MAX_INPUT_CHARS:
        st.error(f"Question too long (maximum {MAX_INPUT_CHARS} characters).")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    history = [
        {"role": message["role"], "content": message["content"]}
        for message in st.session_state.messages[:-1]
    ]

    # Summarize turns that have slid out of the raw window (class pattern:
    # summary + recent). Incremental: fold newly dropped turns into the note.
    dropped_count = max(0, len(history) - rag.MAX_HISTORY_MESSAGES)
    if dropped_count > st.session_state.summarized_upto:
        newly_dropped = history[st.session_state.summarized_upto:dropped_count]
        st.session_state.memory_summary = rag.summarize_history(
            newly_dropped, st.session_state.memory_summary
        )
        st.session_state.summarized_upto = dropped_count

    with st.chat_message("assistant"):
        try:
            with st.spinner("Consulting the rules…"):
                result = rag.generate_answer(
                    question,
                    history=history,
                    memory_summary=st.session_state.memory_summary,
                )
                st.session_state.last_context_tokens = result["context_tokens"]
                st.session_state.last_context_budget = result["context_budget"]
        except Exception as error:
            st.error(
                "Could not get an answer from Ollama. Check that `ollama serve` is "
                f"running and the model is pulled (`ollama pull {rag.OLLAMA_MODEL}`).\n\n"
                f"Details: {error}"
            )
            st.session_state.messages.pop()
            st.stop()

        st.markdown(result["answer"])
        sources = format_sources(result)
        with st.expander("Retrieved sources"):
            st.markdown(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "sources": sources}
    )
