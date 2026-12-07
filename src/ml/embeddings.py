"""
Vector embedding utilities for the AI Learning Path Generator.
Handles text vectorization for semantic search.
"""
from typing import List, Dict, Any, Optional, Union
import numpy as np

# Import from langchain (old version compatible with Pydantic v1)
from langchain.embeddings import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

from src.utils.config import OPENAI_API_KEY, GOOGLE_API_KEY, EMBEDDING_MODEL, DEFAULT_PROVIDER

import requests
import json
import logging

class GoogleGenerativeAIEmbeddingsDirect:
    """Direct implementation of Google Gemini Embeddings using requests."""
    def __init__(self, api_key: str, model: str = "models/gemini-embedding-001"):
        self.api_key = api_key
        self.model = model
        
    def embed_query(self, text: str) -> List[float]:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/{self.model}:embedContent?key={self.api_key}"
            payload = {"content": {"parts": [{"text": text}]}}
            resp = requests.post(url, json=payload, timeout=60)
            resp.raise_for_status()
            return resp.json()['embedding']['values']
        except Exception as e:
            logging.error(f"Google Embedding Error: {e}")
            raise e
            
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        try:
            # Batch embedding
            url = f"https://generativelanguage.googleapis.com/v1beta/{self.model}:batchEmbedContents?key={self.api_key}"
            results = []
            for i in range(0, len(texts), 100):
                batch = texts[i:i+100]
                payload = {
                    "requests": [
                        {"model": self.model, "content": {"parts": [{"text": t}]}}
                        for t in batch
                    ]
                }
                resp = requests.post(url, json=payload, timeout=120)
                resp.raise_for_status()
                results.extend([e['values'] for e in resp.json()['embeddings']])
            return results
        except Exception as e:
            logging.error(f"Google Batch Embedding Error: {e}")
            raise e

class EmbeddingService:
    """
    Service for generating and managing text embeddings.
    """
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the embedding service.
        """
        # Logic to decide provider
        self.provider = DEFAULT_PROVIDER
        
        if self.provider == 'google' and GOOGLE_API_KEY:
            logging.info("EmbeddingService: Using Google Gemini for embeddings.")
            self.embeddings = GoogleGenerativeAIEmbeddingsDirect(api_key=GOOGLE_API_KEY)
        elif OPENAI_API_KEY:
            logging.info("EmbeddingService: Using OpenAI for embeddings.")
            self.embeddings = OpenAIEmbeddings(
                api_key=OPENAI_API_KEY,
                model=EMBEDDING_MODEL or "text-embedding-3-small"
            )
        else:
            # Last resort - use Google if key exists
            if GOOGLE_API_KEY:
                logging.info("EmbeddingService: No OpenAI key, using Google instead.")
                self.embeddings = GoogleGenerativeAIEmbeddingsDirect(api_key=GOOGLE_API_KEY)
            else:
                raise ValueError("No API keys found for embeddings.")
        
        # Initialize text splitter for chunking
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
            length_function=len,
        )
    
    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding vector for a text string.
        
        Args:
            text: The text to embed
            
        Returns:
            Embedding vector as a list of floats
        """
        try:
            return self.embeddings.embed_query(text)
        except Exception as e:
            raise ValueError(f"Failed to generate embedding: {str(e)}")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding vectors
        """
        try:
            return self.embeddings.embed_documents(texts)
        except Exception as e:
            raise ValueError(f"Failed to generate document embeddings: {str(e)}")
    
    def chunk_text(
        self, 
        text: str, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Split text into chunks for embedding.
        
        Args:
            text: The text to split
            metadata: Optional metadata to add to each chunk
            
        Returns:
            List of Document objects with text chunks
        """
        # Create a document with metadata
        doc = Document(page_content=text, metadata=metadata or {})
        
        # Split into chunks
        chunks = self.text_splitter.split_documents([doc])
        
        return chunks
    
    def calculate_similarity(
        self, 
        embedding1: List[float], 
        embedding2: List[float]
    ) -> float:
        """
        Calculate cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Similarity score (0-1)
        """
        # Convert to numpy arrays
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        
        # Calculate cosine similarity
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0  # Handle zero vectors
        
        return dot_product / (norm1 * norm2)
