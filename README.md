# 🤖 Naive RAG System Design

A basic ("naive") Retrieval-Augmented Generation (RAG) system, built as the **MAXPRIME AI Knowledge Assistant**. Upload TXT, PDF or DOCX files and ask questions about them in a Streamlit web page. This is a learning prototype, not a production system.

It is called naive because each question goes through one retrieval step and one answer step, with no query rewriting or re-ranking.

## 🔍 How it works

```mermaid
flowchart LR
    subgraph Indexing
        A[TXT / PDF / DOCX] --> B[Extract text] --> C[Split into chunks] --> D[Create embeddings]
    end
    D --> E[(SQLite)]
    subgraph Answering
        F[Question] --> G[Hybrid retrieval] --> H[Prompt with context] --> I[LLM] --> J[Answer]
    end
    E --> G
```

| Step | Details |
|---|---|
| Chunking | Recursive splitter, 700 characters with 200 overlap |
| Embeddings | `all-MiniLM-L6-v2` through `sentence-transformers` (384 numbers per chunk) |
| Storage | SQLite file at `data/processed/vector_store.db` |
| Retrieval | `0.7 x cosine similarity + 0.3 x keyword overlap` |
| Answer | Ollama (local) or an OpenAI-compatible API (cloud) |

## 📁 Project layout

```text
NAIVE-RAG-SYSTEM-DESIGN/
├── streamlit_app.py            # Web page
├── requirements.txt
├── app/
│   ├── pipeline.py             # Text extraction, ingest() and ask()
│   ├── recursive_chunker.py    # Splits text into chunks
│   ├── embedding_generator.py  # Turns text into vectors
│   ├── vector_store.py         # SQLite storage
│   ├── retriever.py            # Hybrid search
│   └── llm.py                  # Prompt and answer generation
└── data/
    ├── raw/company_hr_policy.txt   # Sample document
    └── processed/                  # Database (created automatically)
```

## 📋 Requirements

- Python 3 (developed on 3.15)
- [Ollama](https://ollama.com) with the answer model:

```bash
ollama pull llama3.2:3b
```

The embedding model is downloaded automatically on first use, so the first run needs internet access.

## 🚀 Setup

Get the code:

```bash
git clone https://github.com/mgm-murali-ai/NAIVE-RAG-SYSTEM-DESIGN.git
```

```bash
cd NAIVE-RAG-SYSTEM-DESIGN
```

Then run the commands below from the project folder.

### Windows (PowerShell)

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

If Windows Smart App Control is on, see [Troubleshooting](#-troubleshooting) before running.

### Linux or WSL

```bash
python3 -m venv .venv && source .venv/bin/activate
```

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```bash
pip install -r requirements.txt
```

```bash
streamlit run streamlit_app.py
```

The first `pip` line installs the smaller CPU-only build of `torch`. From WSL, reaching an Ollama that runs on Windows needs `networkingMode=mirrored` under `[wsl2]` in `%USERPROFILE%\.wslconfig`.

## 💬 Using the app

1. Open <http://localhost:8501>.
2. In **Manage documents**, upload files and select **Process uploaded documents**. Uploading a file with the same name replaces it.
3. In **Ask questions**, type a question, for example: *How many casual leaves do employees get?*

Expand **Retrieved sources** to see which chunks were used and their scores.

## 🔑 Configuration

| Environment variable | Purpose |
|---|---|
| `OLLAMA_MODEL` | Default Ollama model shown in the sidebar (`llama3.2:3b`) |
| `OPENAI_API_KEY` | Required for the cloud option |
| `OPENAI_MODEL` | Default cloud model shown in the sidebar |
| `OPENAI_BASE_URL` | Address of another OpenAI-compatible service |

Set keys as environment variables. Do not put them in the code.

In cloud mode, your question and the retrieved document text are sent to that service. Ollama mode keeps them on your computer.

## 🔧 Troubleshooting

### "An Application Control policy has blocked this file"

Windows Smart App Control blocks some compiled files that are not digitally signed. These changes worked on the development machine (Python 3.15). Later releases or other machines may behave differently.

```powershell
.\.venv\Scripts\python.exe -m pip install pandas==3.0.6 scikit-learn==1.9.1
```

```powershell
.\.venv\Scripts\python.exe -m pip uninstall -y kernels
```

Repeat both after reinstalling the requirements. `pip check` will report `kernels` as missing, which is expected. `embedding_generator.py` sets `USE_HUB_KERNELS=NO` so that `transformers` does not ask for it.

Running in WSL avoids these blocks.

### "Kernels are not available"

Do not install `kernels` on Windows. Make sure `USE_HUB_KERNELS` is set to `NO`, then restart Streamlit.

### "shapes (...) and (...) not aligned"

The stored vectors came from a different embedding model. Upload your documents again.

### "No module named 'app'"

Run commands from the project folder, not from inside `app`. Use module names without `.py`, for example `python -m app.retriever`.

## 🚧 Limitations

- Every question compares against all stored chunks, so it suits small document sets.
- The keyword score is simple word overlap, not BM25.
- The hybrid score ranks results; it is not a probability.
- Scanned PDFs without a text layer cannot be read.
