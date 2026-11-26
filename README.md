
---
title: RAG Colosseum
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# RAG Colosseum

A Retrieval-Augmented Generation API using semantic embeddings.

## Features

- 50 technical knowledge passages
- Dense semantic retrieval
- Cosine similarity ranking
- Factual answer extraction
- Abstention for unsupported questions
- CORS enabled
- FastAPI REST endpoint

## Endpoint

POST /query

Request:

{
  "question": "What is the learning rate of AdamW?",
  "top_k": 3
}
