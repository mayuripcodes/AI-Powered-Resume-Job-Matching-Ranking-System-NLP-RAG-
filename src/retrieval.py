"""
FAISS-based vector retrieval for resume-job matching.
"""

import faiss
import numpy as np
from typing import Tuple, List
import os


class VectorRetriever:
    """FAISS-based vector similarity search for resume retrieval."""
    
    def __init__(self, dimension: int):
        """
        Initialize FAISS index.
        
        Args:
            dimension: Dimension of the embedding vectors
        """
        self.dimension = dimension
        self.index = faiss.IndexFlatL2(dimension)
        self.resume_data = []
        print(f"Initialized FAISS index with dimension {dimension}")
    
    def add_resumes(self, embeddings: np.ndarray, resume_texts: List[str]):
        """
        Add resume embeddings to the FAISS index.
        
        Args:
            embeddings: numpy array of shape (n_resumes, dimension)
            resume_texts: List of resume text strings
        """
        # Ensure embeddings are float32 (required by FAISS)
        embeddings = embeddings.astype('float32')
        
        # Add to index
        self.index.add(embeddings)
        self.resume_data.extend(resume_texts)
        
        print(f"Added {len(resume_texts)} resumes. Total indexed: {self.index.ntotal}")
    
    def search(self, query_embedding: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search for top-k most similar resumes.
        
        Args:
            query_embedding: Query embedding vector of shape (dimension,) or (1, dimension)
            k: Number of top results to return
            
        Returns:
            Tuple of (distances, indices) arrays
            - distances: L2 distances to the k nearest neighbors
            - indices: Indices of the k nearest neighbors
        """
        # Ensure query is 2D and float32
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        query_embedding = query_embedding.astype('float32')
        
        # Search
        distances, indices = self.index.search(query_embedding, k)
        
        return distances, indices
    
    def get_top_k_resumes(self, query_embedding: np.ndarray, k: int = 10) -> List[dict]:
        """
        Get top-k resume matches with metadata.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of top results to return
            
        Returns:
            List of dictionaries containing resume_id, resume_text, and distance
        """
        distances, indices = self.search(query_embedding, k)
        
        results = []
        for i in range(k):
            idx = indices[0][i]
            dist = distances[0][i]
            
            results.append({
                'resume_id': int(idx),
                'resume_text': self.resume_data[idx],
                'distance': float(dist)
            })
        
        return results
    
    def save_index(self, filepath: str):
        """
        Save FAISS index to disk.
        
        Args:
            filepath: Path to save the index
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        faiss.write_index(self.index, filepath)
        print(f"FAISS index saved to {filepath}")
    
    def load_index(self, filepath: str):
        """
        Load FAISS index from disk.
        
        Args:
            filepath: Path to load the index from
        """
        self.index = faiss.read_index(filepath)
        print(f"FAISS index loaded from {filepath}")
        print(f"Total indexed resumes: {self.index.ntotal}")
    
    def reset(self):
        """Reset the index and clear all data."""
        self.index.reset()
        self.resume_data = []
        print("Index reset")
