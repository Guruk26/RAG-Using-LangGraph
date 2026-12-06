"""A small Streamlit chat app for asking questions about a PDF with RAG."""

from io import BytesIO
import hashlib
from pathlib import Path

import streamlit as st
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_PDF = PROJECT_DIR / "ML.pdf"


@st.cache_resource(show_spinner=False)
def build_vector_store(pdf_bytes: bytes, embedding_model: str) -> InMemoryVectorStore:
    """Read the PDF, split its text, and build a searchable vector index."""
    reader = PdfReader(BytesIO(pdf_bytes))
    documents = [
        Document(
            page_content=page.extract_text() or "",
            metadata={"page": page_number, "source": "PDF"},
        )
        for page_number, page in enumerate(reader.pages, start=1)
    ]
    documents = [document for document in documents if document.page_content.strip()]
    if not documents:
        raise ValueError("No readable text was found in this PDF.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(documents)
    embeddings = OllamaEmbeddings(model=embedding_model)
    vector_store = InMemoryVectorStore(embedding=embeddings)
    for start in range(0, len(chunks), 32):
        vector_store.add_documents(chunks[start : start + 32])
    return vector_store


def answer_question(
    question: str,
    vector_store: InMemoryVectorStore,
    model_name: str,
):
    """Find relevant PDF passages and ask the chat model to answer from them."""
    matches = vector_store.as_retriever(search_kwargs={"k": 4}).invoke(question)
    context = "\n\n".join(
        f"Page {doc.metadata['page']}: {doc.page_content}" for doc in matches
    )
    prompt = (
        "Answer the question using only the PDF excerpts below. "
        "If the excerpts do not contain the answer, say so.\n\n"
        f"PDF excerpts:\n{context}\n\nQuestion: {question}"
    )
    response = ChatOllama(model=model_name).invoke(prompt)
    return response.content, matches


st.set_page_config(page_title="PDF Study Chat", page_icon="📚", layout="wide")
st.title("📚 PDF Study Chat")
st.caption("Ask questions about your notes and get answers grounded in the PDF.")

with st.sidebar:
    st.header("Settings")
    chat_model = st.text_input("Ollama chat model", value="qwen3:4b")
    embedding_model = st.text_input(
        "Ollama embedding model", value="nomic-embed-text:latest"
    )
    uploaded_pdf = st.file_uploader("Use a different PDF", type=["pdf"])
    st.caption("Ollama must be running, with both selected models downloaded.")

# Use the uploaded document when present; otherwise load the included study notes.
if uploaded_pdf is not None:
    pdf_bytes = uploaded_pdf.getvalue()
    pdf_name = uploaded_pdf.name
elif DEFAULT_PDF.exists():
    pdf_bytes = DEFAULT_PDF.read_bytes()
    pdf_name = DEFAULT_PDF.name
else:
    pdf_bytes = None
    pdf_name = ""

if pdf_bytes is None:
    st.info("Upload a PDF to start chatting.")
    st.stop()

try:
    with st.spinner(f"Preparing {pdf_name} for search..."):
        vector_store = build_vector_store(pdf_bytes, embedding_model)
except (PdfReadError, ValueError) as error:
    st.error(f"Could not read this PDF: {error}")
    st.stop()
except ImportError as error:
    st.error(
        "A required package is missing. Run "
        "`python -m pip install -r requirements.txt` in the same environment "
        f"used to run Streamlit. Details: {error}"
    )
    st.stop()

st.success(f"Ready to answer questions from **{pdf_name}**.")
# Keep the chat in session state so it survives Streamlit's page reruns.
chat_key = (hashlib.sha256(pdf_bytes).hexdigest(), embedding_model)
if st.session_state.get("chat_key") != chat_key:
    st.session_state["chat_key"] = chat_key
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi! What would you like to learn from the PDF?"}
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.markdown(f"**Page {source['page']}**")
                    st.caption(source["text"])

question = st.chat_input("Ask a question about the PDF")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the PDF and writing an answer..."):
            answer, source_documents = answer_question(
                question,
                vector_store,
                chat_model,
            )
        st.markdown(answer)
        sources = [
            {"page": doc.metadata["page"], "text": doc.page_content}
            for doc in source_documents
        ]
        with st.expander("Sources"):
            for source in sources:
                st.markdown(f"**Page {source['page']}**")
                st.caption(source["text"])

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
