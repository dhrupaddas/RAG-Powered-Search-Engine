import streamlit as st
import requests
import uuid

QUERY_API = "http://127.0.0.1:8000/query"
UPLOAD_API = "http://127.0.0.1:8000/upload"

st.set_page_config(
    page_title="RAG Powered Search Engine",
    page_icon="📚",
    layout="wide"
)

st.title("📚 RAG Powered Search Engine")


# -----------------------------
# Session
# -----------------------------

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []


# -----------------------------
# Sidebar Upload
# -----------------------------

with st.sidebar:

    st.header("Upload Research Papers")

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"]
    )

    if uploaded_file:

        files = {
            "file": (
                uploaded_file.name,
                uploaded_file,
                "application/pdf"
            )
        }

        with st.spinner("Uploading and indexing paper..."):

            response = requests.post(
                UPLOAD_API,
                files=files
            )

        if response.status_code == 200:

            st.success("Paper indexed successfully!")

            st.session_state.uploaded_files.append(
                uploaded_file.name
            )

        else:

            st.error("Upload failed")


    st.divider()

    st.subheader("Indexed Papers")

    for paper in st.session_state.uploaded_files:

        st.write("📄", paper)


# -----------------------------
# Chat History
# -----------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if "sources" in message:

            st.markdown("### Sources")

            for src in message["sources"]:

                with st.expander(
                    f"{src['paper']} — page {src['page']}"
                ):

                    st.write(src["preview"])


# -----------------------------
# Ask Question
# -----------------------------

question = st.chat_input(
    "Ask a question about your uploaded papers..."
)


if question:

    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    payload = {
        "question": question,
        "session_id": st.session_state.session_id,
        "top_k": 6
    }

    response = requests.post(
        QUERY_API,
        json=payload
    ).json()

    answer = response["answer"]
    sources = response["sources"]

    with st.chat_message("assistant"):

        st.markdown(answer)

        st.markdown("### Sources")

        for src in sources:

            with st.expander(
                f"{src['paper']} — page {src['page']}"
            ):

                st.write(src["preview"])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources
        }
    )