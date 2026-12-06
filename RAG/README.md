# PDF RAG Study Chat

Ask questions about a PDF and get answers based on the passages most relevant to
your question. This project demonstrates **retrieval-augmented generation
(RAG)** with LangChain, in-memory vector search, and locally run Ollama models.

## Project files

- `app.py` — Streamlit chat interface. Uses `ML.pdf` by default, or lets you
  upload another PDF. Answers include the source page and matching text.
- `rag.ipynb` — Notebook walkthrough of the same PDF loading, splitting,
  embedding, retrieval, and LangGraph chat workflow.
- `ML.pdf` — Sample study notes used by the app and notebook.
- `requirements.txt` — Python packages needed by the project.

## How it works

1. Read the PDF and split its text into overlapping chunks.
2. Convert chunks to embeddings and store them in an in-memory vector index.
3. Retrieve the four most relevant chunks for a question.
4. Ask the Ollama chat model to answer using those passages and show the sources.

## Setup

Use Python 3.10 or later. From the project folder, create and activate a virtual
environment if desired, then install the packages:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Install [Ollama](https://ollama.com/) and make sure its service is running. Then
download the default chat and embedding models:

```powershell
ollama pull qwen3:4b
ollama pull nomic-embed-text:latest
```

If you choose different model names in the app, download those models first.

## Run the Streamlit app

From the project folder:

```powershell
python -m streamlit run app.py
```

The app opens in your browser. Ask a question in the chat box, or upload another
PDF in the sidebar. The first run builds an in-memory search index, which is
cached while the app is running and rebuilt when it restarts.

## Run the notebook

Open `rag.ipynb` in Jupyter or VS Code and run its cells from top to bottom.
Keep `ML.pdf` beside the notebook, and make sure the Ollama service and both
models are available.

## Notes

- The project runs the language and embedding models through Ollama on your
  machine.
- Answers depend on text extracted from the PDF. Scanned pages without embedded
  text may not be searchable.
- The app does not save conversations to disk.
