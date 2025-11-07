"""
RAG utilities for Approach 3: DIY embeddings with overlapping chunking.
This module provides full control over chunking, embeddings, and retrieval.
"""
import numpy as np
from openai import OpenAI
from typing import List, Tuple
import fitz  # PyMuPDF


class SimpleRAG:
    """Simple RAG implementation with full control over prompts and retrieval."""
    
    def __init__(self, openai_api_key=None, chunk_size=800, overlap=100):
        """
        Initialize the RAG system.
        
        Args:
            openai_api_key: OpenAI API key (uses env var if None)
            chunk_size: Size of each text chunk in characters
            overlap: Number of characters to overlap between chunks
        """
        self.client = OpenAI(api_key=openai_api_key)
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks = []
        self.embeddings = None
        
    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Text to chunk
            
        Returns:
            List of text chunks
        """
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            
            # Only add non-empty chunks
            if chunk.strip():
                chunks.append(chunk)
            
            # Move start position with overlap
            start += self.chunk_size - self.overlap
            
        return chunks
    
    def get_embedding(self, text: str) -> List[float]:
        """
        Get embedding for a text using OpenAI's embedding model.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector
        """
        response = self.client.embeddings.create(
            input=text,
            model="text-embedding-3-small"
        )
        return response.data[0].embedding
    
    def cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Calculate cosine similarity between two vectors.
        
        Args:
            a: First vector
            b: Second vector
            
        Returns:
            Cosine similarity score (0 to 1)
        """
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    
    def index_text(self, text: str):
        """
        Index text by chunking and creating embeddings.
        
        Args:
            text: Text to index
        """
        print(f"Chunking text ({len(text)} characters)...")
        self.chunks = self.chunk_text(text)
        print(f"Created {len(self.chunks)} chunks with {self.overlap} character overlap")
        
        print("Creating embeddings...")
        embeddings_list = []
        for i, chunk in enumerate(self.chunks):
            if (i + 1) % 10 == 0:
                print(f"  Embedded {i + 1}/{len(self.chunks)} chunks...")
            embedding = self.get_embedding(chunk)
            embeddings_list.append(embedding)
        
        self.embeddings = np.array(embeddings_list)
        print(f"Indexing complete! {len(self.chunks)} chunks ready.")
    
    def retrieve(self, query: str, top_k: int = 3) -> Tuple[List[str], List[float]]:
        """
        Retrieve the most relevant chunks for a query.
        
        Args:
            query: Query text
            top_k: Number of chunks to retrieve
            
        Returns:
            Tuple of (relevant_chunks, similarity_scores)
        """
        if self.embeddings is None:
            raise ValueError("No documents indexed. Call index_text() first.")
        
        # Get query embedding
        query_embedding = np.array(self.get_embedding(query))
        
        # Calculate similarities with all chunks
        similarities = []
        for i, chunk_embedding in enumerate(self.embeddings):
            similarity = self.cosine_similarity(query_embedding, chunk_embedding)
            similarities.append((similarity, i))
        
        # Sort by similarity and get top K
        similarities.sort(reverse=True, key=lambda x: x[0])
        top_results = similarities[:top_k]
        
        # Extract chunks and scores
        relevant_chunks = [self.chunks[idx] for score, idx in top_results]
        scores = [score for score, idx in top_results]
        
        return relevant_chunks, scores
    
    def query(self, question: str, top_k: int = 3, show_context: bool = False) -> str:
        """
        Query the indexed documents.
        
        Args:
            question: Question to answer
            top_k: Number of chunks to retrieve for context
            show_context: Whether to print the retrieved context
            
        Returns:
            LLM response
        """
        # Retrieve relevant context
        relevant_chunks, scores = self.retrieve(question, top_k=top_k)
        context = "\n\n".join(relevant_chunks)
        
        if show_context:
            print("\n" + "="*80)
            print("RETRIEVED CONTEXT (with similarity scores):")
            print("="*80)
            for i, (chunk, score) in enumerate(zip(relevant_chunks, scores), 1):
                print(f"\n[Chunk {i}, Similarity: {score:.4f}]")
                print(chunk[:200] + "..." if len(chunk) > 200 else chunk)
            print("="*80 + "\n")
        
        # Build the prompt (YOU CONTROL THIS!)
        prompt = f"""Answer the question based on the context below. Be specific and detailed.

Context:
{context}

Question: {question}

Answer based only on the context above. If the context doesn't contain enough information to answer the question, say so.

Answer:"""
        
        # Call the LLM
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0
        )
        
        return response.choices[0].message.content


def extract_text_from_pdf(pdf_file) -> str:
    """
    Extract text from a PDF file.
    
    Args:
        pdf_file: Path to PDF file or bytes object
        
    Returns:
        Extracted text
    """
    if isinstance(pdf_file, bytes):
        pdf_doc = fitz.open(stream=pdf_file, filetype="pdf")
    else:
        pdf_doc = fitz.open(pdf_file)
    
    text = ""
    for page_num in range(pdf_doc.page_count):
        page = pdf_doc.load_page(page_num)
        text += page.get_text("text")
    
    return text


def extract_text_from_txt(txt_file: str) -> str:
    """
    Extract text from a text file.
    
    Args:
        txt_file: Path to text file
        
    Returns:
        File contents
    """
    with open(txt_file, 'r', encoding='utf-8') as f:
        return f.read()

