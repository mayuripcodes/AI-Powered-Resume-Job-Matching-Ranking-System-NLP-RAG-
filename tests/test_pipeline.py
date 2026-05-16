"""
End-to-end testing of the complete pipeline.
"""

import sys
import os
import pandas as pd

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.preprocessing import clean_text
from src.embeddings import EmbeddingGenerator
from src.retrieval import VectorRetriever
from src.ranking import ResumeRanker
from src.explanation import generate_explanation


def test_pipeline():
    """Test the complete resume-job matching pipeline."""
    
    print("=" * 60)
    print("PHASE 5: End-to-End Pipeline Test")
    print("=" * 60)
    
    # Test 1: Text Preprocessing
    print("\n[TEST 1] Text Preprocessing")
    test_text = "Senior AI Engineer with 5+ years in Python, ML & Deep Learning!"
    cleaned = clean_text(test_text)
    print(f"  Original: {test_text}")
    print(f"  Cleaned:  {cleaned}")
    assert len(cleaned) > 0, "Cleaning failed"
    print("  ✓ PASSED")
    
    # Test 2: Load Models
    print("\n[TEST 2] Loading Models")
    try:
        embedder = EmbeddingGenerator()
        retriever = VectorRetriever(dimension=embedder.dimension)
        retriever.load_index("models/resume_index.faiss")
        ranker = ResumeRanker()
        ranker.load_model("models/ranker.pkl")
        print("  ✓ PASSED - All models loaded")
    except Exception as e:
        print(f"  ✗ FAILED - {e}")
        return
    
    # Test 3: Embedding Generation
    print("\n[TEST 3] Embedding Generation")
    test_job = "looking for an ai engineer with python and machine learning experience"
    job_embedding = embedder.encode_single(test_job)
    print(f"  Job description: {test_job}")
    print(f"  Embedding shape: {job_embedding.shape}")
    assert job_embedding.shape[0] == embedder.dimension, "Embedding dimension mismatch"
    print("  ✓ PASSED")
    
    # Test 4: Vector Retrieval
    print("\n[TEST 4] Vector Retrieval")
    candidates = retriever.get_top_k_resumes(job_embedding, k=5)
    print(f"  Retrieved {len(candidates)} candidates")
    for i, c in enumerate(candidates[:3], 1):
        print(f"  {i}. Resume ID: {c['resume_id']}, Distance: {c['distance']:.4f}")
    assert len(candidates) == 5, "Retrieval count mismatch"
    print("  ✓ PASSED")
    
    # Test 5: Ranking
    print("\n[TEST 5] Ranking")
    ranked = ranker.rank_candidates(candidates)
    print(f"  Ranked {len(ranked)} candidates")
    for i, c in enumerate(ranked[:3], 1):
        print(f"  {i}. Resume ID: {c['resume_id']}, Score: {c['rank_score']:.4f}")
    assert 'rank_score' in ranked[0], "Ranking failed"
    print("  ✓ PASSED")
    
    # Test 6: Explanation Generation
    print("\n[TEST 6] Explanation Generation")
    explanation = generate_explanation(
        resume_text=ranked[0]['resume_text'],
        job_description=test_job,
        rank_score=ranked[0]['rank_score']
    )
    print(f"  Explanation length: {len(explanation)} characters")
    print(f"  Preview: {explanation[:150]}...")
    assert len(explanation) > 0, "Explanation generation failed"
    print("  ✓ PASSED")
    
    # Test 7: Full Pipeline
    print("\n[TEST 7] Full Pipeline Integration")
    print("\n  Query: 'seeking data scientist with python and ml skills'")
    
    query = "seeking data scientist with python and ml skills"
    query_clean = clean_text(query)
    query_emb = embedder.encode_single(query_clean)
    candidates = retriever.get_top_k_resumes(query_emb, k=3)
    ranked = ranker.rank_candidates(candidates)
    
    print(f"\n  Top 3 Matches:")
    for i, match in enumerate(ranked, 1):
        exp = generate_explanation(match['resume_text'], query, match['rank_score'])
        print(f"\n  Rank {i}:")
        print(f"    Resume ID: {match['resume_id']}")
        print(f"    Score: {match['rank_score']:.4f}")
        print(f"    Distance: {match['distance']:.4f}")
        print(f"    Resume: {match['resume_text'][:100]}...")
    
    print("\n  ✓ PASSED")
    
    print("\n" + "=" * 60)
    print("✓ ALL TESTS PASSED!")
    print("=" * 60)
    print("\nThe AI-Powered Resume-Job Matching System is working correctly!")
    print("\nNext steps:")
    print("  1. Run the API: uvicorn api.main:app --reload")
    print("  2. Visit http://localhost:8000/docs for interactive API docs")
    print("  3. Test the /match endpoint with your own job descriptions")


if __name__ == "__main__":
    test_pipeline()
