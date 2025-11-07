"""
Modal deployment wrapper for the PDF query Gradio app - Approach 3.
Based on the working workshop-1 structure.
"""
from fastapi import FastAPI
from gradio.routes import mount_gradio_app
import modal

from app_frontend_working import app as blocks  # Import Gradio app

# Create a lightweight Modal image (Debian-based) with required dependencies
image = modal.Image.debian_slim().pip_install(
    "gradio==3.50.2",             # Older, most stable version for Modal
    "pymupdf",                    # PDF text extraction
    "openai",                     # OpenAI API for embeddings and LLM
    "numpy"                       # For vector operations (cosine similarity)
).add_local_python_source("app_frontend_working").add_local_python_source("rag_utils")

# Define the Modal app container
app = modal.App("custom-rag-python", image=image)


@app.function(
    max_containers=1,  # Only one instance (same as working version)
    secrets=[modal.Secret.from_name("openai")]  # Fetch OpenAI API key from Modal secrets
)
@modal.concurrent(max_inputs=1000)  # Async handling (same as working version)
@modal.asgi_app()  # Register this as an ASGI app (compatible with FastAPI)
def serve() -> FastAPI:
    """
    Main server function: 
    - Wraps Gradio inside FastAPI 
    - Deploys the API through Modal with a single instance for session consistency
    - Uses Approach 3 RAG implementation for full control
    """
    api = FastAPI(docs=True)  # Enable Swagger documentation at /docs
    return mount_gradio_app(app=api, blocks=blocks, path="/")  # Mount Gradio app at root path


@app.local_entrypoint()
def main():
    """
    Local development entry point: 
    - Allows running the app locally for testing
    - Prints the type of Gradio app to confirm readiness
    """
    print(f"{type(blocks)} is ready to go!")
