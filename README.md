# AI-Powered Resume–Job Matching & Ranking System (NLP + RAG)

An intelligent system that automatically matches resumes with job descriptions using semantic understanding, vector similarity search, and machine learning ranking.

## 🎯 Project Overview

This system uses:
- **NLP Embeddings**: SentenceTransformers for semantic text representation
- **Vector Search**: FAISS for efficient similarity search
- **ML Ranking**: XGBoost for learning-to-rank
- **API**: FastAPI for serving predictions

## 🚀 Features

- Semantic resume-job matching (not just keyword matching)
- Top-K candidate retrieval using vector similarity
- Machine learning-based ranking with NDCG evaluation
- Natural language explanations for matches
- RESTful API for easy integration


## 🏗️ Project Structure

```
.
├── data/
│   └── samples.csv          # Training dataset
├── models/                  # Saved models (FAISS index, XGBoost)
├── src/
│   ├── preprocessing.py     # Text cleaning utilities
│   ├── embeddings.py        # Embedding generation
│   ├── retrieval.py         # FAISS vector search
│   ├── ranking.py           # XGBoost ranking model
│   └── explanation.py       # Match explanation generator
├── api/
│   └── main.py             # FastAPI application
├── tests/
│   └── test_pipeline.py    # End-to-end tests
└── requirements.txt
```

## 📊 Dataset Format

The system expects a CSV file with three columns:
- `resume_text`: Resume content (text)
- `job_description`: Job posting (text)
- `label`: Match quality (1 = good match, 0 = weak match)

## 🔧 Usage

### Phase 1: Project Setup ✅
Basic project structure, dependencies, and preprocessing utilities.

### Phase 2: Embedding & Vector Search ✅
Generate semantic embeddings and build FAISS index for efficient retrieval.

```bash
python train_embeddings_and_index.py
```

### Phase 3: Ranking Model Training ✅
Train XGBoost ranking model with NDCG evaluation.

```bash
python train_ranking_model.py
```

### Phase 4: API Development ✅
FastAPI application for serving predictions.

```bash
# Start the API server
uvicorn api.main:app --reload

# Visit http://localhost:8000/docs for interactive API documentation
```

### Phase 5: Testing & Validation ✅
End-to-end pipeline testing.

```bash
python tests/test_pipeline.py
```

## 🔌 API Endpoints

### `POST /match`
Match resumes to a job description.

**Request:**
```json
{
  "job_description": "Looking for an AI Engineer with Python and ML experience",
  "top_k": 5
}
```

**Response:**
```json
{
  "job_description": "...",
  "matches": [
    {
      "resume_id": 0,
      "resume_text": "...",
      "distance": 0.234,
      "rank_score": 0.876,
      "explanation": "..."
    }
  ],
  "total_candidates": 20
}
```

### `GET /health`
Check API health status.

### `GET /stats`
Get system statistics.

## 📈 Performance

- **NDCG Score**: Evaluates ranking quality
- **Vector Search**: Fast L2 distance-based retrieval with FAISS
- **Semantic Matching**: Goes beyond keyword matching using embeddings

## 📝 License

MIT License

## 👤 Author

Tushar
# AI-Powered-Resume-Job-Matching-Ranking-System-NLP-RAG-
