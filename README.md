# UniGuide — Academic Advisor Agent

UniGuide is an AI-powered university academic-advising assistant built with Python, Streamlit, and the OpenAI API. Acting as **Emma**, an Academic Advisor at the fictional **Northstar University**, the assistant helps students understand academic policies, course prerequisites, study plans, and GPA calculations.

The conversation flow, manual tool-calling loop, and Retrieval-Augmented Generation (RAG) pipeline are implemented from scratch without using any agent or RAG frameworks (such as LangChain, LangGraph, or LlamaIndex).

## Features

- **Interactive Streamlit Chat Interface:** Maintains conversation history across turns using `st.session_state` with a **New Conversation** reset button.
- **Configurable Sidebar Controls:** Edit the system prompt, temperature, and maximum output tokens directly from the UI.
- **Manual Agent Loop:** Decides automatically when to answer directly, search the university knowledge base, or calculate GPA, with a safety cap of 5 tool-calling rounds per turn.
- **Manual RAG Pipeline:** Upload `.docx` (or `.txt`) documents from the sidebar to extract text and tables, chunk by section with metadata, generate embeddings, store vectors locally, and retrieve relevant chunks using cosine similarity.
- **Grounded Answers & Sources:** University-specific answers rely strictly on retrieved document evidence and display the document name and section heading. When information is missing, Emma states it clearly and directs the student to the Academic Advising Office.
- **Transparent Tool Inspection:** Expandable tool panels show tool arguments, retrieved RAG sources with similarity scores, and raw JSON results.

## Available Tools

| Tool | Purpose | Example Prompt |
| :--- | :--- | :--- |
| `search_university_docs` | Embeds the student's query, performs cosine similarity search over the local vector store, and returns the most relevant chunks with source metadata. | *"What is the minimum attendance requirement?"* |
| `calculate_gpa` | Calculates GPA on a 4.0 scale using `Sum(grade_points * credits) / Total credits` with strict input validation (no `eval()`). | *"Calculate my GPA: 3.7 in a 3-credit course and 3.0 in another 3-credit course."* |

## How the RAG Pipeline Works

1. **Document Loading (`rag/document_loader.py`):** Reads `.docx` paragraphs and tables in document order, grouping content under section headings and converting table rows into self-contained lines.
2. **Chunking (`rag/chunking.py`):** Splits long sections into overlapping chunks while preserving line/row boundaries and attaching `source`, `section`, and `chunk_id` metadata.
3. **Embeddings & Storage (`rag/embeddings.py`):** Generates vector embeddings using OpenAI's `text-embedding-3-small` model and stores chunks, metadata, and vectors in `data/vector_store.json`.
4. **Retrieval (`rag/retrieval.py`):** Embeds the user's query, computes cosine similarity with NumPy against all stored chunks, filters by a minimum score threshold, and returns the `top_k` most relevant chunks.

## Project Structure

```text
uniguide/
├── app.py                  # Streamlit interface & document upload UI
├── agent.py                # Emma persona & manual tool-calling agent loop
├── tools.py                # Tool definitions, schemas, and safe dispatcher
├── rag/
│   ├── __init__.py
│   ├── document_loader.py  # DOCX/TXT text & table extraction by section
│   ├── chunking.py         # Section-aware chunking with overlap & metadata
│   ├── embeddings.py       # Embedding generation & local JSON vector store
│   └── retrieval.py        # Cosine similarity search
├── data/
│   └── UniGuide_Computer_Science_Student_Guide_Sample.docx
├── .env.example            # Environment variable template (no real keys)
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup and Installation

### 1. Clone the repository

```bash
git clone https://github.com/hassan0701/uniguide.git
cd uniguide
```

### 2. Create a virtual environment (optional but recommended)

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root based on `.env.example`:

```env
OPENAI_API_KEY=your_actual_openai_api_key
```

> **Note:** Never commit your `.env` file or expose your real API key.

### 5. Run the application

```bash
streamlit run app.py
```

Open the app in your browser at `http://localhost:8501`, upload `data/UniGuide_Computer_Science_Student_Guide_Sample.docx` from the sidebar, and click **Process & Index Document**.

## Example Test Prompts

- `Hello, my name is Sara. I am a second-year student.`
- `What is the minimum attendance requirement?`
- `What are the prerequisites for Machine Learning?`
- `How many credits is Database Systems?`
- `Can I register for Machine Learning if I have not passed Statistics?`
- `Calculate my GPA: 3.7 in a 3-credit course and 3.0 in another 3-credit course.`
- `What is the university's scholarship policy?`
- `Do you remember my name and year?`

## Security & Constraints

- Built with Python 3.10+ and Streamlit without external agent or RAG frameworks.
- API keys are loaded from `.env` via `python-dotenv`, and `.env` is excluded via `.gitignore`.
- No `eval()` is used anywhere in the codebase.
- Tool execution is restricted to predefined functions with JSON argument validation and error handling.
