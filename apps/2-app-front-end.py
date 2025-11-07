"""
Custom RAG in Python - Gradio web interface for querying PDF documents.
Uses OpenAI embeddings with overlapping chunking - full control!
"""
import gradio as gr
from rag_utils import SimpleRAG, extract_text_from_pdf

def query_pdf(pdf, query):
    """Query the PDF and return the response."""
    if pdf is None:
        return "Please upload a PDF file first."
    
    if not query.strip():
        return "Please enter a question."
    
    try:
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
        
        return response
        
    except Exception as e:
        return f"An error occurred: {str(e)}"

# Gradio interface setup
with gr.Blocks() as app:
    pdf_upload = gr.File(label="Upload PDF", type="binary")
    query_input = gr.Textbox(label="Ask a question about the PDF")
    output = gr.Textbox(label="Answer", lines=10)

    query_button = gr.Button("Submit")
    query_button.click(query_pdf, inputs=[pdf_upload, query_input], outputs=output)

if __name__ == "__main__":
    app.launch()
