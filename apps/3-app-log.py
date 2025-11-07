"""
Custom RAG in Python - Gradio web interface with interaction logging.
Uses OpenAI embeddings with overlapping chunking - full control!
"""
import os
import gradio as gr
import sqlite3
from rag_utils import SimpleRAG, extract_text_from_pdf
from datetime import datetime
import uuid

DB_FILE = "pdf_qa_logs.db"


def init_db():
    """Initialize the SQLite database with interactions table."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS interactions (
                 id TEXT PRIMARY KEY,
                 timestamp TEXT,
                 pdf_name TEXT,
                 query TEXT,
                 response TEXT)''')
    conn.commit()
    conn.close()

init_db()


def log_interaction(pdf_name, query, response):
    """Log the interaction to SQLite database."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    interaction_id = str(uuid.uuid4())
    timestamp = datetime.now().isoformat()
    c.execute("INSERT INTO interactions VALUES (?, ?, ?, ?, ?)", 
              (interaction_id, timestamp, pdf_name, query, response))
    conn.commit()
    conn.close()


def query_pdf(pdf, query):
    """Query the PDF and log the interaction."""
    if pdf is None:
        return "Please upload a PDF."
    if not query.strip():
        return "Please enter a valid query."

    try:
        # Get PDF name for logging
        pdf_name = pdf.name if hasattr(pdf, 'name') else "Uploaded PDF"
        
        # Extract text from PDF
        extracted_text = extract_text_from_pdf(pdf)
        
        if not extracted_text.strip():
            return "Could not extract text from PDF. The file may be empty or image-based."
        
        # Initialize RAG with overlapping chunks
        rag = SimpleRAG(chunk_size=800, overlap=100)
        
        # Index the document
        rag.index_text(extracted_text)
        
        # Query and get response
        response = rag.query(query, top_k=3, show_context=False)
        
        # Log the interaction
        log_interaction(pdf_name, query, response)
        
        return response
        
    except Exception as e:
        error_msg = f"An error occurred: {str(e)}"
        # Still log errors
        try:
            log_interaction(pdf_name if 'pdf_name' in locals() else "Unknown", 
                          query, error_msg)
        except:
            pass
        return error_msg

# Gradio interface setup
with gr.Blocks() as app:
    pdf_upload = gr.File(label="Upload PDF", type="binary")
    query_input = gr.Textbox(label="Ask a question about the PDF")
    output = gr.Textbox(label="Answer", lines=10)

    query_button = gr.Button("Submit")
    query_button.click(query_pdf, inputs=[pdf_upload, query_input], outputs=output)

if __name__ == "__main__":
    app.launch()