"""
Embedding generation module using SentenceTransformers.
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List
import os


class EmbeddingGenerator:
    """Generate semantic embeddings for text using SentenceTransformers."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the embedding model.
        
        Args:
            model_name: Name of the SentenceTransformer model to use
        """
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"Model loaded. Embedding dimension: {self.dimension}")
    
    def encode(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to encode
            show_progress: Whether to show progress bar
            
        Returns:
            numpy array of shape (len(texts), embedding_dimension)
        """
        embeddings = self.model.encode(
            texts,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        return embeddings
    
    def encode_single(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text string to encode
            
        Returns:
            numpy array of shape (embedding_dimension,)
        """
        return self.model.encode([text], convert_to_numpy=True)[0]
    
    def save_embeddings(self, embeddings: np.ndarray, filepath: str):
        """
        Save embeddings to disk.
        
        Args:
            embeddings: numpy array of embeddings
            filepath: Path to save the embeddings
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        np.save(filepath, embeddings)
        print(f"Embeddings saved to {filepath}")
    
    def load_embeddings(self, filepath: str) -> np.ndarray:
        """
        Load embeddings from disk.
        
        Args:
            filepath: Path to load embeddings from
            
        Returns:
            numpy array of embeddings
        """
        embeddings = np.load(filepath)
        print(f"Embeddings loaded from {filepath}")
        return embeddings
