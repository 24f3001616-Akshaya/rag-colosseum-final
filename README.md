# RAG Colosseum — Render-optimized build

FastAPI RAG service over the original 50-passage `knowledge_base.json`.

This build replaces the PyTorch/Sentence Transformers runtime with FastEmbed (ONNX Runtime) and uses the supported `sentence-transformers/all-MiniLM-L6-v2` embedding model. It retains the `/query` API contract, CORS, source indices, confidence values, topic anchors, and abstention checks.

## Render settings
- Runtime: Docker
- Branch: main
- Root directory: blank
- Instance: Free
- Dockerfile path: `./Dockerfile`

The Dockerfile binds Uvicorn to `0.0.0.0` and Render's `$PORT` (fallback 10000).

## Local run
```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

Check `/health` and send POST `/query` with `{"question":"What compression does MongoDB WiredTiger use?","top_k":3}`.

The knowledge base must remain exactly the original 50 passages. Do not replace it with a modified dataset.
