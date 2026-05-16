"""
Build embeddings and FAISS index from the dataset.
"""

import pandas as pd
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.preprocessing import clean_text
from src.embeddings import EmbeddingGenerator
from src.retrieval import VectorRetriever


def main():
    """Build embeddings and FAISS index."""
    
    print("=" * 60)
    print("Building Embeddings and FAISS Index")
    print("=" * 60)
    
    # Load dataset
    print("\n[1/5] Loading dataset...")
    data = pd.read_csv("data/samples.csv")
    print(f"Loaded {len(data)} samples")
    
    # Clean text
    print("\n[2/5] Cleaning text...")
    data["resume_text_clean"] = data["resume_text"].apply(clean_text)
    data["job_description_clean"] = data["job_description"].apply(clean_text)
    print("Text cleaning complete")
    
    # Initialize embedding generator
    print("\n[3/5] Initializing embedding model...")
    embedder = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
    
    # Generate embeddings
    print("\n[4/5] Generating embeddings...")
    print("  - Encoding resumes...")
    resume_embeddings = embedder.encode(
        data["resume_text_clean"].tolist(),
        show_progress=True
    )
    
    print("  - Encoding job descriptions...")
    job_embeddings = embedder.encode(
        data["job_description_clean"].tolist(),
        show_progress=True
    )
    
    # Save embeddings
    embedder.save_embeddings(resume_embeddings, "models/resume_embeddings.npy")
    embedder.save_embeddings(job_embeddings, "models/job_embeddings.npy")
    
    # Build FAISS index
    print("\n[5/5] Building FAISS index...")
    retriever = VectorRetriever(dimension=embedder.dimension)
    retriever.add_resumes(resume_embeddings, data["resume_text"].tolist())
    
    # Save FAISS index
    retriever.save_index("models/resume_index.faiss")
    
    print("\n" + "=" * 60)
    print("✓ Embeddings and Index Built Successfully!")
    print("=" * 60)
    print(f"  - Resume embeddings: {resume_embeddings.shape}")
    print(f"  - Job embeddings: {job_embeddings.shape}")
    print(f"  - FAISS index size: {retriever.index.ntotal} resumes")
    print(f"  - Embedding dimension: {embedder.dimension}")
    
    # Test retrieval
    print("\n[TEST] Testing retrieval with first job description...")
    test_job = data["job_description_clean"].iloc[0]
    test_embedding = embedder.encode_single(test_job)
    
    top_matches = retriever.get_top_k_resumes(test_embedding, k=5)
    
    print(f"\nQuery: {test_job[:100]}...")
    print(f"\nTop 5 matches:")
    for i, match in enumerate(top_matches, 1):
        print(f"\n  {i}. Resume ID: {match['resume_id']}")
        print(f"     Distance: {match['distance']:.4f}")
        print(f"     Text: {match['resume_text'][:150]}...")


if __name__ == "__main__":
    main()
