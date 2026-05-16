"""
Train the ranking model on the dataset.
"""

import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.embeddings import EmbeddingGenerator
from src.ranking import ResumeRanker
from sklearn.model_selection import train_test_split


def main():
    """Train the ranking model."""
    
    print("=" * 60)
    print("Training Ranking Model")
    print("=" * 60)
    
    # Load embeddings
    print("\n[1/5] Loading embeddings...")
    embedder = EmbeddingGenerator()
    
    resume_embeddings = embedder.load_embeddings("models/resume_embeddings.npy")
    job_embeddings = embedder.load_embeddings("models/job_embeddings.npy")
    
    # Load labels
    print("\n[2/5] Loading labels...")
    data = pd.read_csv("data/samples.csv")
    labels = data["label"].values
    
    print(f"  - Resumes: {resume_embeddings.shape}")
    print(f"  - Jobs: {job_embeddings.shape}")
    print(f"  - Labels: {labels.shape}")
    
    # Prepare ranking dataset
    print("\n[3/5] Preparing ranking dataset...")
    ranker = ResumeRanker()
    
    rank_df = ranker.prepare_ranking_dataset(
        job_embeddings=job_embeddings,
        resume_embeddings=resume_embeddings,
        labels=labels,
        k=10
    )
    
    print(f"  - Ranking dataset size: {len(rank_df)}")
    print(f"  - Features: {rank_df.columns.tolist()}")
    print(f"  - Label distribution: {rank_df['label'].value_counts().to_dict()}")
    
    # Train-test split
    print("\n[4/5] Splitting data...")
    X = rank_df[['distance']]
    y = rank_df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"  - Training samples: {len(X_train)}")
    print(f"  - Test samples: {len(X_test)}")
    
    # Train model
    print("\n[5/5] Training model...")
    metrics = ranker.train(X_train, y_train, X_test, y_test)
    
    # Save model
    ranker.save_model("models/ranker.pkl")
    
    print("\n" + "=" * 60)
    print("✓ Ranking Model Trained Successfully!")
    print("=" * 60)
    print(f"  - Training NDCG: {metrics['train_ndcg']:.4f}")
    print(f"  - Validation NDCG: {metrics['val_ndcg']:.4f}")
    print(f"  - Model saved: models/ranker.pkl")
    
    # Test ranking
    print("\n[TEST] Testing ranking on sample candidates...")
    
    # Create sample candidates
    test_candidates = []
    for i in range(5):
        test_candidates.append({
            'resume_id': i,
            'distance': float(X_test.iloc[i]['distance']),
            'resume_text': f"Sample resume {i}"
        })
    
    ranked = ranker.rank_candidates(test_candidates)
    
    print("\nRanked candidates:")
    for i, candidate in enumerate(ranked, 1):
        print(f"  {i}. Resume {candidate['resume_id']} - Score: {candidate['rank_score']:.4f}")


if __name__ == "__main__":
    main()
