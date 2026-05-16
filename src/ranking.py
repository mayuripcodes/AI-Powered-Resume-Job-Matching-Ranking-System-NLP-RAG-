"""
XGBoost-based ranking model for resume-job matching.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import ndcg_score
from xgboost import XGBRanker
import pickle
import os
from typing import Tuple, List


class ResumeRanker:
    """XGBoost ranking model for scoring resume-job matches."""
    
    def __init__(self):
        """Initialize the ranking model."""
        self.model = XGBRanker(
            objective="rank:pairwise",
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            random_state=42
        )
        self.is_trained = False
    
    def prepare_ranking_dataset(
        self,
        job_embeddings: np.ndarray,
        resume_embeddings: np.ndarray,
        labels: np.ndarray,
        k: int = 10
    ) -> pd.DataFrame:
        """
        Create ranking dataset from embeddings using FAISS retrieval.
        
        Args:
            job_embeddings: Job description embeddings (n_jobs, dim)
            resume_embeddings: Resume embeddings (n_resumes, dim)
            labels: Ground truth labels (n_samples,)
            k: Number of top candidates to retrieve per job
            
        Returns:
            DataFrame with features and labels for ranking
        """
        import faiss
        
        # Build temporary FAISS index
        dimension = resume_embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(resume_embeddings.astype('float32'))
        
        # Retrieve top-k for each job
        distances, indices = index.search(job_embeddings.astype('float32'), k)
        
        # Create ranking dataset
        rows = []
        for job_id in range(len(job_embeddings)):
            for rank in range(k):
                resume_id = indices[job_id][rank]
                distance = distances[job_id][rank]
                
                # Get label (assuming job and resume are paired in original data)
                # If job_id == resume_id, use the actual label, else 0
                label = labels[resume_id] if job_id == resume_id else 0
                
                rows.append({
                    'job_id': job_id,
                    'resume_id': resume_id,
                    'distance': distance,
                    'label': label
                })
        
        return pd.DataFrame(rows)
    
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame = None,
        y_val: pd.Series = None
    ) -> dict:
        """
        Train the ranking model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            
        Returns:
            Dictionary with training metrics
        """
        print("Training XGBoost ranking model...")
        
        # Train model
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Evaluate
        train_preds = self.model.predict(X_train)
        train_ndcg = ndcg_score([y_train], [train_preds])
        
        metrics = {
            'train_ndcg': train_ndcg
        }
        
        if X_val is not None and y_val is not None:
            val_preds = self.model.predict(X_val)
            val_ndcg = ndcg_score([y_val], [val_preds])
            metrics['val_ndcg'] = val_ndcg
        
        print(f"Training NDCG: {train_ndcg:.4f}")
        if 'val_ndcg' in metrics:
            print(f"Validation NDCG: {metrics['val_ndcg']:.4f}")
        
        return metrics
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict ranking scores.
        
        Args:
            X: Features to predict on
            
        Returns:
            Array of ranking scores
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        return self.model.predict(X)
    
    def rank_candidates(
        self,
        candidates: List[dict],
        features_key: str = 'distance'
    ) -> List[dict]:
        """
        Rank a list of candidate resumes.
        
        Args:
            candidates: List of candidate dictionaries with features
            features_key: Key to extract features from
            
        Returns:
            Ranked list of candidates with scores
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before ranking")
        
        # Extract features
        X = pd.DataFrame([{features_key: c[features_key]} for c in candidates])
        
        # Predict scores
        scores = self.predict(X)
        
        # Add scores and sort
        for i, candidate in enumerate(candidates):
            candidate['rank_score'] = float(scores[i])
        
        # Sort by score (higher is better)
        ranked = sorted(candidates, key=lambda x: x['rank_score'], reverse=True)
        
        return ranked
    
    def save_model(self, filepath: str):
        """
        Save the trained model to disk.
        
        Args:
            filepath: Path to save the model
        """
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to load the model from
        """
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        
        self.is_trained = True
        print(f"Model loaded from {filepath}")
