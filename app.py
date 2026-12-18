import json
from pathlib import Path
import streamlit as st

from agent import DEFAULT_SYSTEM_PROMPT, run_agent
from rag.embeddings import (
    clear_index,
    get_indexed_sources,
    index_document,
    load_index,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. Page configuration & session state
# ==========================================

st.set_page_config(
    page_title="UniGuide — Academic Advisor",
    page_icon="🎓",
    layout="centered",
)

st.title("🎓 UniGuide — Academic Advisor")
st.caption(
    "Northstar University Assistant (Emma) · Powered by manual Agent Loop & RAG"
)

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================
# 2. Sidebar: Knowledge Base + Model Settings
# ==========================================

with st.sidebar:
    st.header("📚 Knowledge Base (RAG)")

    uploaded_file = st.file_uploader(
        "Upload university document (.docx or .txt)",
        type=["docx", "txt"],
    )

    if st.button("Process & Index Document", use_container_width=True):
        if uploaded_file is None:
            st.warning("Please choose a .docx or .txt file first.")
        else:
            safe_name = Path(uploaded_file.name).name
            save_path = DATA_DIR / safe_name

            with st.spinner(f"Extracting, chunking, and embedding {safe_name}..."):
                try:
                    save_path.write_bytes(uploaded_file.getbuffer())
                    summary = index_document(save_path)
                except Exception as error:
                    st.error(f"Indexing failed: {error}")
                else:
                    st.success(
                        f"Indexed **{summary['source']}** "
                        f"({summary['chunks_indexed']} chunks from "
                        f"{summary['sections_extracted']} sections)."
                    )

    indexed_sources = get_indexed_sources()
    total_chunks = len(load_index())

    if indexed_sources:
        st.markdown(f"**Indexed Documents ({total_chunks} chunks):**")
        for src in indexed_sources:
            st.markdown(f"- `{src}`")

        if st.button("Clear Knowledge Base", use_container_width=True):
            clear_index()
            st.info("Knowledge base cleared.")
            st.rerun()
    else:
        st.info("No documents indexed yet. Upload the student guide above.")

    st.divider()

    st.header("⚙️ Agent Settings")

    system_prompt = st.text_area(
        "System prompt",
        value=DEFAULT_SYSTEM_PROMPT,
        height=200,
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.3,
        step=0.1,
    )

    max_tokens = st.number_input(
        "Maximum output tokens",
        min_value=64,
        max_value=4096,
        value=1024,
        step=64,
    )

    if st.button("New Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ==========================================
# 3. Helper to render tool results nicely
# ==========================================

def render_tool_expander(function_name: str, raw_arguments: str, raw_content: str) -> None:
    """Display tool inputs, outputs, and formatted RAG sources inside an expander."""
    with st.expander(f"🔧 Tool used: `{function_name}`"):
        st.markdown("**Arguments**")
        st.code(raw_arguments or "{}", language="json")

        try:
            parsed = json.loads(raw_content)
        except json.JSONDecodeError:
            parsed = None

        # Highlight retrieved document sources for RAG calls
        if (
            function_name == "search_university_docs"
            and isinstance(parsed, dict)
            and parsed.get("results")
        ):
            st.markdown("**Retrieved Sources**")
            for idx, item in enumerate(parsed["results"], start=1):
                st.markdown(
                    f"{idx}. **{item['source']}** — *{item['section']}* "
                    f"(similarity: `{item['score']}`)"
                )
                st.caption(item["text"])

        st.markdown("**Raw Tool Result**")
        st.code(raw_content, language="json")


# ==========================================
# 4. Display conversation history
# ==========================================

if not st.session_state.messages:
    st.info(
        "Hi! I'm **Emma**, your Academic Advisor at Northstar University. "
        "Ask me about academic policies, course prerequisites, study plans, "
        "or let me calculate your GPA."
    )

tool_requests = {}

for message in st.session_state.messages:
    role = message["role"]

    if role == "user":
        with st.chat_message("user"):
            st.markdown(message["content"])

    elif role == "assistant":
        # Map each tool_call id to its function details for the following tool messages
        for call in message.get("tool_calls", []):
            tool_requests[call["id"]] = call["function"]

        if message.get("content"):
            with st.chat_message("assistant"):
                st.markdown(message["content"])

    elif role == "tool":
        call_id = message["tool_call_id"]
        function = tool_requests.get(call_id, {})
        function_name = function.get("name", "Unknown tool")
        raw_arguments = function.get("arguments", "{}")

        render_tool_expander(function_name, raw_arguments, message["content"])


# ==========================================
# 5. Handle new user input
# ==========================================

prompt = st.chat_input("Ask Emma a question...")

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)

    # Build a fresh message list with the current system prompt + history + new prompt
    messages = (
        [{"role": "system", "content": system_prompt}]
        + list(st.session_state.messages)
        + [{"role": "user", "content": prompt}]
    )

    try:
        with st.spinner("Emma is thinking..."):
            run_agent(
                messages=messages,
                temperature=temperature,
                max_tokens=int(max_tokens),
            )
    except Exception as error:
        st.error(f"Agent error: {error}")
    else:
        # Save updated history without the system prompt (which comes from the sidebar)
        st.session_state.messages = messages[1:]
        st.rerun()