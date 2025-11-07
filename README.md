# Custom RAG in Python

A custom Retrieval-Augmented Generation (RAG) system built from scratch using OpenAI embeddings with full visibility and control over the entire pipeline.

## 🎯 What This Is

This project implements a DIY RAG system from the ground up that gives you complete control over:
- Document chunking (with configurable overlap)
- Embedding generation (OpenAI text-embedding-3-small)
- Semantic search (cosine similarity)
- Prompt construction (visible and modifiable)
- LLM interaction (GPT-4o-mini)

## ✨ Features

- **📄 PDF Query System** - Upload PDFs and ask questions
- **🔍 Overlapping Chunking** - 800 char chunks with 100 char overlap for better context preservation
- **🎯 Semantic Search** - Uses cosine similarity for accurate retrieval
- **👁️ Full Visibility** - See exactly what chunks are retrieved and what prompts are sent
- **🌐 Multiple Interfaces** - Command-line, Gradio web UI, and logging-enabled versions
- **☁️ Modal Deployment** - Production-ready serverless deployment
- **🧪 Comprehensive Tests** - Automated testing suite included

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- OpenAI API key

### Installation

```bash
# Clone the repository
git clone https://github.com/anshuls24/AI-Agents.git
cd AI-Agents

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install openai numpy gradio pymupdf

# Set up environment
cp apps/.env.example apps/.env
# Edit apps/.env and add your OPENAI_API_KEY
```

### Run Locally

```bash
cd apps

# Option 1: Command-line interface
python 1-app-query.py

# Option 2: Web interface
python 2-app-front-end.py

# Option 3: Web interface with logging
python 3-app-log.py
```

## 📁 Project Structure

```
custom-rag-python/
├── apps/
│   ├── rag_utils.py              # Core RAG implementation
│   ├── 1-app-query.py            # CLI query app
│   ├── 2-app-front-end.py        # Gradio web interface
│   ├── 3-app-log.py              # Web interface with SQLite logging
│   ├── test_approach3.py         # Automated tests
│   ├── data/
│   │   └── hbaLI.txt            # Sample data
│   └── deploy/
│       ├── modal_wrapper_working.py  # Modal deployment config
│       ├── app_frontend_working.py   # Gradio app for Modal
│       └── rag_utils.py              # RAG utils for deployment
└── README.md                     # This file
```

## 🧠 How It Works

### The RAG Pipeline

```
1. Document Upload
   ↓
2. Text Extraction (PyMuPDF)
   ↓
3. Chunking (800 chars, 100 overlap)
   ↓
4. Embedding Generation (OpenAI)
   ↓
5. Vector Indexing (NumPy arrays)
   ↓
6. Query Processing
   ↓
7. Semantic Search (Cosine Similarity)
   ↓
8. Context Retrieval (Top 3 chunks)
   ↓
9. Prompt Construction (Visible!)
   ↓
10. LLM Generation (GPT-4o-mini)
```

### Key Components

**`rag_utils.py`** - Core RAG implementation:
- `SimpleRAG` class - Main RAG engine
- `chunk_text()` - Overlapping chunking algorithm
- `get_embedding()` - OpenAI embedding generation
- `cosine_similarity()` - Vector similarity calculation
- `retrieve()` - Semantic search
- `query()` - End-to-end query pipeline

## 🎛️ Configuration

### Chunking Parameters

```python
# In your app files, adjust these parameters:
rag = SimpleRAG(
    chunk_size=800,    # Characters per chunk (default: 800)
    overlap=100        # Overlap between chunks (default: 100)
)
```

**Guidelines:**
- **Small documents (articles):** `chunk_size=500, overlap=50`
- **General documents (PDFs):** `chunk_size=800, overlap=100` ⭐ Default
- **Technical documents:** `chunk_size=1200, overlap=150`
- **Legal documents:** `chunk_size=1000, overlap=200`

### Retrieval Parameters

```python
response = rag.query(
    question="Your question",
    top_k=3,              # Number of chunks to retrieve (default: 3)
    show_context=True     # Print retrieved context (default: False)
)
```

## ☁️ Deploy to Modal

Quick deploy:

```bash
cd apps/deploy
modal token new  # First time only
modal deploy modal_wrapper_working.py
```

## 🧪 Testing

```bash
cd apps
python test_approach3.py
```

## 🔧 Customization

### Change the Prompt

Edit `apps/rag_utils.py`, line 165-174 to customize the prompt sent to the LLM.

### Change the LLM

Edit `apps/rag_utils.py`, line 178 to use a different model like `gpt-4`.

## 🎓 What You'll Learn

By exploring this implementation, you'll understand:

1. **RAG Architecture** - How retrieval-augmented generation actually works
2. **Chunking Strategies** - Overlapping chunks for better context preservation
3. **Vector Embeddings** - Converting text to numerical representations
4. **Semantic Search** - Finding relevant information using cosine similarity
5. **Prompt Engineering** - Constructing effective prompts for LLMs
6. **Production Deployment** - Deploying to serverless infrastructure

## 🤝 Contributing

Feel free to:
- Fork and experiment
- Share improvements
- Report issues
- Suggest features

## 📝 License

MIT License - Feel free to use this code for learning and projects!

## 🙏 Acknowledgments

Built from scratch to demonstrate how RAG systems work under the hood, without relying on high-level frameworks.

---

**Built with ❤️ for learning and understanding how RAG systems really work!**
