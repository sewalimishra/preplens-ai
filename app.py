"""Streamlit UI.  Run with:  streamlit run app.py   (needs requirements-ui.txt)"""

import streamlit as st

from preplens.factory import build_pipeline
from preplens.pipeline import GenerationError
from preplens.schemas import BriefRequest, BriefResponse, Mode

MODE_LABELS = {
    "UPSC Prelims": Mode.UPSC_PRELIMS,
    "UPSC Mains": Mode.UPSC_MAINS,
    "UPPCS Prelims": Mode.UPPCS,
}

st.set_page_config(page_title="PrepLens", page_icon="🔎", layout="wide")


@st.cache_resource
def get_pipeline():
    return build_pipeline()


def render(response: BriefResponse) -> None:
    if response.status == "not_covered":
        st.info(response.message or "This topic is not covered by the knowledge base.")
        return
    if response.message:
        st.warning(response.message)

    tab_brief, tab_traps, tab_test, tab_sources = st.tabs(
        ["Brief", "Tricks & Traps", "Self-test", "Sources"]
    )

    with tab_brief:
        brief = response.brief
        if brief and brief.exam_relevance:
            st.caption(f"Exam relevance: {brief.exam_relevance}")
        st.subheader("Core facts")
        for fact in brief.core_facts:
            st.markdown(f"- {fact.statement}  \n  <small>sources: {', '.join(fact.source_ids)}</small>", unsafe_allow_html=True)
        if brief.concept_explanation:
            st.subheader("Concept explanation")
            st.write(brief.concept_explanation)
            st.caption(f"Sources: {', '.join(brief.explanation_source_ids)}")

    with tab_traps:
        if not response.traps:
            st.info("No trap analysis available.")
        else:
            st.subheader("Tricks")
            for trick in response.traps.tricks:
                st.success(trick)
            st.subheader("Traps")
            for item in response.traps.traps:
                st.warning(f"**Trap:** {item.trap}\n\n**Why:** {item.why_it_is_a_trap}")
                st.caption(f"Sources: {', '.join(item.source_ids)}")

    with tab_test:
        if not response.traps or not response.traps.mcqs:
            st.info("No questions available.")
        else:
            for number, mcq in enumerate(response.traps.mcqs, start=1):
                st.markdown(f"**Q{number}. {mcq.question}**")
                for letter, option in zip("ABCD", mcq.options):
                    st.write(f"{letter}. {option}")
                with st.expander("Show answer"):
                    st.write(f"**Answer: {'ABCD'[mcq.answer_index]}**")
                    st.write(mcq.explanation)
                    if mcq.trap_option_note:
                        st.warning(f"Trap option: {mcq.trap_option_note}")

    with tab_sources:
        for src in response.sources:
            st.markdown(f"**{src.label}** · {src.source} · {src.subject} · similarity {src.score}")
            st.caption(src.preview + "...")
        d = response.diagnostics
        st.caption(
            f"model {d.model} · prompt {d.prompt_version} · tokens in/out {d.input_tokens}/{d.output_tokens} "
            f"· citations dropped {d.citations_dropped}/{d.citations_checked}"
        )


st.title("PrepLens")
st.caption("Source-cited topic briefs with exam tricks and traps for UPSC / UPPCS.")

with st.sidebar:
    mode_label = st.selectbox("Exam mode", list(MODE_LABELS))
    st.markdown(
        "Answers come **only** from the sources loaded into the knowledge base. "
        "Always verify facts against standard books before the exam."
    )

topic = st.text_input("Topic", placeholder="e.g. Fundamental Rights, Article 32 writs")
if st.button("Generate brief", type="primary") and topic.strip():
    try:
        with st.spinner("Retrieving sources and writing the brief..."):
            result = get_pipeline().generate(BriefRequest(topic=topic, mode=MODE_LABELS[mode_label]))
        render(result)
    except GenerationError as exc:
        st.error(f"The model did not return a usable answer. Try again. ({exc})")
    except Exception as exc:
        st.error(f"Something went wrong: {exc}")
