"""
Gradio web interface for querying PDF documents using Approach 3.
Based on the working workshop-1 structure but using OpenAI with custom RAG.
"""
import gradio as gr
from rag_utils import SimpleRAG
import fitz  # PyMuPDF

def extract_text_from_pdf(pdf_file):
    """Extract text from a PDF file (bytes object)."""
    pdf_doc = fitz.open(stream=pdf_file, filetype="pdf")
    text = ""
    for page_num in range(pdf_doc.page_count):
        page = pdf_doc.load_page(page_num)
        text += page.get_text("text")
    return text

def query_pdf(pdf, query):
    """Query the PDF and return the response."""
    if pdf is None:
        return "Please upload a PDF file first."
    
    if not query or not query.strip():
        return "Please enter a question."
    
    try:
        # Extract text from PDF (pdf is bytes, same as working version)
        extracted_text = extract_text_from_pdf(pdf)
        
        if not extracted_text.strip():
            return "Could not extract text from PDF. The file may be empty or image-based."
        
        # Initialize RAG with overlapping chunks (Approach 3!)
        rag = SimpleRAG(chunk_size=800, overlap=100)
        
        # Index the document
        rag.index_text(extracted_text)
        
        # Query and get response
        response = rag.query(query, top_k=3, show_context=False)
        
        return response
        
    except Exception as e:
        import traceback
        return f"An error occurred: {str(e)}\n\nTraceback:\n{traceback.format_exc()}"

# Gradio interface setup - Same structure as working version
with gr.Blocks() as app:
    gr.Markdown("# 📄 Custom RAG in Python")
    gr.Markdown("Upload a PDF and ask questions about it. Built from scratch with OpenAI embeddings and overlapping chunking.")
    
    pdf_upload = gr.File(label="Upload PDF", type="binary")  # type="binary" like working version!
    query_input = gr.Textbox(label="Ask a question about the PDF")
    output = gr.Textbox(label="Answer", lines=10)
    
    gr.Markdown("### How it works:\n- **Chunking:** 800 chars with 100 overlap\n- **Embeddings:** OpenAI text-embedding-3-small\n- **LLM:** GPT-4o-mini\n- **Retrieval:** Top 3 chunks via cosine similarity")

    query_button = gr.Button("Submit")
    query_button.click(query_pdf, inputs=[pdf_upload, query_input], outputs=output)

if __name__ == "__main__":
    app.launch()
