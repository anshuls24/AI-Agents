"""
Custom RAG in Python - Command-line query interface.
DIY embeddings with overlapping chunking - full control over prompts and retrieval!
"""
from rag_utils import SimpleRAG, extract_text_from_txt
import os
from pathlib import Path

# Initialize the RAG system with overlapping chunks
rag = SimpleRAG(chunk_size=800, overlap=100)

# Load text file from data directory
data_dir = Path("data")
txt_files = list(data_dir.glob("*.txt"))

if not txt_files:
    print("No .txt files found in data/ directory")
    exit(1)

print(f"Loading {txt_files[0]}...")
text = extract_text_from_txt(txt_files[0])

# Index the text (creates chunks and embeddings)
rag.index_text(text)

# Query the document
print("\n" + "="*80)
print("QUERYING DOCUMENT")
print("="*80)

# You can see the retrieved context by setting show_context=True
response = rag.query("tell me everything about this person", top_k=3, show_context=True)

print("\nFINAL ANSWER:")
print("="*80)
print(response)
print("="*80)