"""Product Support Assistant - Streamlit app.

Run:  streamlit run app.py
"""
import os

import streamlit as st

from assistant import SupportAssistant, evaluate, load_chunks

st.set_page_config(page_title="Product Support Assistant", layout="wide")


@st.cache_resource
def get_assistant():
    return SupportAssistant(load_chunks())


assistant = get_assistant()

st.title("Product Support Assistant")
st.caption("Answers customer questions from product manuals and shows the source. "
           "All products and manuals are made up for this demo.")

with st.sidebar:
    st.header("Settings")
    has_key = bool(os.getenv("ANTHROPIC_API_KEY"))
    use_claude = st.toggle("Use Claude to write answers", value=False, disabled=not has_key)
    if not has_key:
        st.info("No API key found: running fully offline with the local engine.")
    st.divider()
    st.subheader("Try asking")
    examples = [
        "Water is dripping into my shed when it rains",
        "My patio chair is wobbly",
        "Will my cushions get wet in the deck box?",
        "My box arrived crushed and parts are missing",
        "Is storm damage covered by the warranty?",
        "What is the capital of France?",
    ]
    for ex in examples:
        if st.button(ex):
            st.session_state["question"] = ex

tab1, tab2, tab3 = st.tabs(["1. Ask a question", "2. Knowledge base", "3. How accurate is it?"])

# ---------- Tab 1: Ask ----------
with tab1:
    question = st.text_input("Customer question", key="question",
                             placeholder="e.g. How do I stop my shed roof leaking?")
    if question.strip():
        result = assistant.ask(question, use_claude=use_claude)
        if result["found"]:
            st.success(result["answer"])
            top = result["hits"].iloc[0]
            st.markdown(f"**Source:** {top['source']}  ·  match score {top['score']:.2f}")
        else:
            st.warning(result["answer"])
        st.caption(f"Engine: {result['engine']}")

        with st.expander("Show the 3 manual sections the assistant searched"):
            for r in result["hits"].itertuples():
                st.markdown(f"**{r.source}** (score {r.score:.2f})")
                st.write(r.text)

# ---------- Tab 2: Knowledge base ----------
with tab2:
    chunks = assistant.chunks
    st.write(f"The assistant searches **{chunks['manual'].nunique()} manuals** "
             f"split into **{len(chunks)} sections**. To add a product, drop a new "
             "Markdown file into `data/manuals/` and restart the app.")
    manual = st.selectbox("Browse a manual", sorted(chunks["manual"].unique()))
    for r in chunks[chunks["manual"] == manual].itertuples():
        with st.expander(r.section):
            st.write(r.text)

# ---------- Tab 3: Evaluation ----------
with tab3:
    st.write("Each test question has a known correct manual section. "
             "I check whether the assistant ranks that section **1st**, or anywhere in its **top 3**.")
    st.write("- **Development set (30 questions):** used while improving the search.\n"
             "- **Held-out set (15 questions):** written afterwards and never used for tuning, "
             "so it is the fair score.")
    for label, fname in [("Held-out set (fair test)", "holdout_questions.csv"),
                         ("Development set", "test_questions.csv")]:
        ev = evaluate(assistant, fname)
        st.subheader(label)
        c1, c2, c3 = st.columns(3)
        c1.metric("Questions", len(ev["details"]))
        c2.metric("Correct section ranked 1st", f"{ev['top1']:.0%}")
        c3.metric("Correct section in top 3", f"{ev['top3']:.0%}")
        d = ev["details"]
        misses = d[~d["top1_correct"]]
        if len(misses):
            st.write("Misses:")
            st.dataframe(misses[["question", "expected", "retrieved_1st"]], hide_index=True)
