# Quick Start Guide

## Installation

1. **Clone the repository:**
```bash
git clone https://github.com/Tushar10987/AI-Powered_Resume_Job_Matching-Ranking_System.git
cd "AI-Powered Resume–Job Matching & Ranking System (NLP + RAG)"
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## Build the System

Run each phase in order:

```bash
# Build embeddings and FAISS index
python train_embeddings_and_index.py

# Train ranking model
python train_ranking_model.py

# Phase 5: Test the pipeline
python tests/test_pipeline.py
```

## Run the API

```bash
# Start the FastAPI server
uvicorn api.main:app --reload
```

Visit `http://localhost:8000/docs` for interactive API documentation.

## Example API Usage

```python
import requests

# Match resumes to a job
response = requests.post(
    "http://localhost:8000/match",
    json={
        "job_description": "Looking for an AI Engineer with Python and ML experience",
        "top_k": 5
    }
)

matches = response.json()
for i, match in enumerate(matches['matches'], 1):
    print(f"{i}. Resume {match['resume_id']} - Score: {match['rank_score']:.4f}")
    print(f"   {match['explanation']}\n")
```

## Project Structure

```
.
├── data/
│   └── samples.csv              # Training dataset
├── models/                      # Saved models (generated)
│   ├── resume_embeddings.npy
│   ├── job_embeddings.npy
│   ├── resume_index.faiss
│   └── ranker.pkl
├── src/
│   ├── preprocessing.py         # Text cleaning
│   ├── embeddings.py           # SentenceTransformer wrapper
│   ├── retrieval.py            # FAISS vector search
│   ├── ranking.py              # XGBoost ranking
│   └── explanation.py          # Match explanations
├── api/
│   └── main.py                 # FastAPI application
├── tests/
│   └── test_pipeline.py        # End-to-end tests
├── train_embeddings_and_index.py  # Build embeddings & index
├── train_ranking_model.py         # Train ranking model
└── README.md
```
