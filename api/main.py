"""
FastAPI application for AI-Powered Resume-Job Matching System.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import sys
import os

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.preprocessing import clean_text
from src.embeddings import EmbeddingGenerator
from src.retrieval import VectorRetriever
from src.ranking import ResumeRanker
from src.explanation import generate_explanation


# Initialize FastAPI app
app = FastAPI(
    title="AI Resume-Job Matching API",
    description="Intelligent resume-job matching using NLP embeddings, vector search, and ML ranking",
    version="1.0.0"
)

# Global variables for models (loaded on startup)
embedder = None
retriever = None
ranker = None
resume_texts = None


class JobQuery(BaseModel):
    """Job description query model."""
    job_description: str
    top_k: int = 5


class MatchResult(BaseModel):
    """Single match result model."""
    resume_id: int
    resume_text: str
    distance: float
    rank_score: float
    explanation: str


class MatchResponse(BaseModel):
    """Response model for match endpoint."""
    job_description: str
    matches: List[MatchResult]
    total_candidates: int


@app.on_event("startup")
async def load_models():
    """Load models on application startup."""
    global embedder, retriever, ranker, resume_texts
    
    print("Loading models...")
    
    try:
        # Load embedding model
        embedder = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
        
        # Load FAISS index
        retriever = VectorRetriever(dimension=embedder.dimension)
        retriever.load_index("models/resume_index.faiss")
        
        # Load ranking model
        ranker = ResumeRanker()
        ranker.load_model("models/ranker.pkl")
        
        # Store resume texts
        resume_texts = retriever.resume_data
        
        print("✓ All models loaded successfully")
        
    except Exception as e:
        print(f"Error loading models: {e}")
        raise


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "AI Resume-Job Matching API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "match": "/match",
            "docs": "/docs"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "models_loaded": all([embedder, retriever, ranker]),
        "total_resumes": retriever.index.ntotal if retriever else 0
    }


@app.post("/match", response_model=MatchResponse)
async def match_resumes(query: JobQuery):
    """
    Match resumes to a job description.
    
    Args:
        query: JobQuery with job_description and top_k
        
    Returns:
        MatchResponse with ranked candidates and explanations
    """
    try:
        # Clean job description
        cleaned_job = clean_text(query.job_description)
        
        # Generate embedding
        job_embedding = embedder.encode_single(cleaned_job)
        
        # Retrieve top-k candidates
        candidates = retriever.get_top_k_resumes(job_embedding, k=query.top_k)
        
        # Rank candidates
        ranked_candidates = ranker.rank_candidates(candidates, features_key='distance')
        
        # Generate explanations
        matches = []
        for candidate in ranked_candidates:
            explanation = generate_explanation(
                resume_text=candidate['resume_text'],
                job_description=query.job_description,
                rank_score=candidate['rank_score']
            )
            
            matches.append(MatchResult(
                resume_id=candidate['resume_id'],
                resume_text=candidate['resume_text'],
                distance=candidate['distance'],
                rank_score=candidate['rank_score'],
                explanation=explanation
            ))
        
        return MatchResponse(
            job_description=query.job_description,
            matches=matches,
            total_candidates=retriever.index.ntotal
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")


@app.get("/stats")
async def get_stats():
    """Get system statistics."""
    return {
        "total_resumes_indexed": retriever.index.ntotal if retriever else 0,
        "embedding_dimension": embedder.dimension if embedder else 0,
        "model_loaded": ranker.is_trained if ranker else False
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
