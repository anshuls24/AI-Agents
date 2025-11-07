"""
Gradio web interface for querying PDF documents using Google Gemini.
Used by modal_wrapper.py for deployment.
"""
import gradio as gr
from llama_index.core import VectorStoreIndex, Document
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
import fitz  # PyMuPDF

def extract_text_from_pdf(pdf_file):
    """Extract text from a PDF file (bytes object)."""
    pdf_doc = fitz.open(stream=pdf_file, filetype="pdf")
    text = ""
    for page_num in range(pdf_doc.page_count):
        page = pdf_doc.load_page(page_num)
        text += page.get_text("text")

    return text

def process_pdf(pdf_file):
    """Create a vector index from the uploaded PDF."""
    # Set up the embedding model
    embed_model = GoogleGenAIEmbedding(
        model_name="text-embedding-004",
        embed_batch_size=8)
    extracted_text = extract_text_from_pdf(pdf_file)
    document = Document(text=extracted_text)
    index = VectorStoreIndex.from_documents([document], embed_model=embed_model)
    return index

def query_pdf(pdf, query):
    """Query the PDF and return the response."""
    gemini_llm = GoogleGenAI(model="gemini-2.5-flash")
    index = process_pdf(pdf)
    query_engine = index.as_query_engine(llm=gemini_llm)
    response = query_engine.query(query)
    return response.response

# Gradio interface setup
with gr.Blocks() as app:
    pdf_upload = gr.File(label="Upload PDF", type="binary")
    query_input = gr.Textbox(label="Ask a question about the PDF")
    output = gr.Textbox(label="Answer", lines=10)

    query_button = gr.Button("Submit")
    query_button.click(query_pdf, inputs=[pdf_upload, query_input], outputs=output)

if __name__ == "__main__":
    app.launch()
