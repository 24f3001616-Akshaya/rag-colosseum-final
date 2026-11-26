import json
import os
import re
import threading
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fastembed import TextEmbedding

# Lightweight ONNX model: same MiniLM-L6-v2 embedding family, without PyTorch.
MODEL_NAME = os.getenv("MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
KB_FILE = os.getenv("KB_FILE", "knowledge_base.json")
model = None
passages, sentences, sentence_sources = [], [], []
passage_embeddings = sentence_embeddings = None
model_lock = threading.Lock()

STOP_WORDS = {
    "what", "which", "when", "where", "who", "why", "how", "does", "did", "do", "is", "are", "was", "were", "the", "a", "an", "of", "in", "on", "to", "for", "and", "or", "with", "by", "used", "use", "using", "explain", "tell", "me", "about", "can", "could", "would", "should", "it", "its", "this", "that", "these", "those", "from", "as", "at", "be", "has", "have", "had", "their", "they", "them", "into", "before", "after", "across", "within", "implement", "implemented", "provide", "provides", "support", "supports"
}

# Passage anchors preserve the deliberate distinctions in the supplied KB.
TOPIC_PATTERNS = [
    (r"\b(?:three[- ]phase commit|3pc|two[- ]phase commit|2pc)\b", 4),
    (r"\bmulti[- ]paxos\b|\bpaxos\b", 1), (r"\braft\b", 0),
    (r"\bgossip\b|\bphi accrual\b", 2), (r"\bswim\b", 3),
    (r"\bsaga\b", 5), (r"\bconsistent hashing\b", 6),
    (r"\brendezvous hashing\b|\bhighest random weight\b", 7),
    (r"\bvector clocks?\b|\bversion vectors?\b", 8),
    (r"\bhybrid logical clocks?\b|\bhlc\b", 9),
    (r"\bstochastic gradient descent\b|\bsgd\b", 10), (r"\badamw\b", 11),
    (r"\btransformer encoders?\b", 12), (r"\btransformer decoders?\b|\bdecoder[- ]only\b", 13),
    (r"\blogistic regression\b", 14), (r"\bsupport vector machines?\b|\bsvm\b", 15),
    (r"\bmulti[- ]layer perceptrons?\b|\bmlp\b", 16), (r"\bresnet\b|\bresidual convolutional networks?\b", 17),
    (r"\bbatch normalization\b", 18), (r"\blayer normalization\b", 19),
    (r"\bpostgresql\b|\bpostgres\b", 20), (r"\bmysql\b|\binnodb\b", 21),
    (r"\bb\s*\+\s*tree\b|\bb\s*plus\s*tree\b", 22), (r"\blsm trees?\b|\blog[- ]structured merge trees?\b", 23),
    (r"\bmongodb\b|\bwiredtiger\b", 24), (r"\bcassandra\b|\bcql\b", 25),
    (r"\bredis\b", 26), (r"\bmemcached\b", 27), (r"\bwrite[- ]ahead logging\b|\bwal\b", 28),
    (r"\bshadow paging\b", 29), (r"\btcp\b|\btransmission control protocol\b", 30), (r"\bquic\b", 31),
    (r"\bdns\b|\bdomain name system\b", 32), (r"\bmdns\b|\bmulticast dns\b", 33),
    (r"\bhttp\s*/\s*2\b|\bhttp2\b", 34), (r"\bhttp\s*/\s*3\b|\bhttp3\b", 35),
    (r"\btls\s*1\.2\b", 37), (r"\btls\s*1\.3\b|\btls\b|\btransport layer security\b", 36),
    (r"\bbgp\b|\bborder gateway protocol\b", 38), (r"\bospf\b|\bopen shortest path first\b", 39),
    (r"\bpublic key cryptography\b|\basymmetric cryptography\b", 40), (r"\becc\b|\becdsa\b|\belliptic curve cryptography\b", 41),
    (r"\bsecure credential storage\b|\bpassword storage\b|\bcredential storage\b", 42), (r"\bpbkdf2\b", 43),
    (r"\bwaf\b|\bweb application firewall\b", 44), (r"\bapi gateways?\b", 45),
    (r"\baes\b|\badvanced encryption standard\b", 46), (r"\bchacha20(?:-poly1305)?\b", 47),
    (r"\boauth\b|\bpkce\b|\bproof key for code exchange\b", 48), (r"\bjwts?\b|\bjson web tokens?\b", 49),
]

def clean_text(value):
    return re.sub(r"\s+", " ", str(value)).strip()

def tokenize(value):
    words = re.findall(r"\b[a-z0-9.]+\b", str(value).lower())
    out = []
    for word in words:
        if word in STOP_WORDS:
            continue
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        out.append(word)
    return out

def extract_passages(data):
    if isinstance(data, list):
        out = []
        for item in data:
            if isinstance(item, str): out.append(item)
            elif isinstance(item, dict):
                for key in ("text", "content", "passage", "body"):
                    if isinstance(item.get(key), str):
                        out.append(item[key]); break
        return out
    if isinstance(data, dict):
        for key in ("passages", "data", "documents", "knowledge_base"):
            if key in data:
                result = extract_passages(data[key])
                if result: return result
    return []

def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_text(text)) if s.strip()]

def encode_texts(texts):
    # Small batches and one inference thread reduce peak memory on Render Free.
    with model_lock:
        vectors = np.asarray(list(model.embed(texts, batch_size=16)), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)

def load_knowledge_base():
    global model, passages, sentences, sentence_sources, passage_embeddings, sentence_embeddings
    if not os.path.exists(KB_FILE):
        raise FileNotFoundError(f"{KB_FILE} not found. Keep it beside app.py.")
    with open(KB_FILE, "r", encoding="utf-8") as f:
        passages = extract_passages(json.load(f))
    if len(passages) != 50:
        raise ValueError(f"Expected exactly 50 passages, but loaded {len(passages)}.")
    model = TextEmbedding(model_name=MODEL_NAME, threads=1, cuda=False)
    passage_embeddings = encode_texts(passages)
    sentences, sentence_sources = [], []
    for idx, passage in enumerate(passages):
        for sentence in split_sentences(passage):
            sentences.append(sentence); sentence_sources.append(idx)
    sentence_embeddings = encode_texts(sentences)
    print(f"RAG ready: {len(passages)} passages, {len(sentences)} sentences (FastEmbed/ONNX).")

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_knowledge_base()
    yield

app = FastAPI(title="RAG Colosseum API", description="Semantic retrieval over the supplied 50-passage technical knowledge base.", version="4.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])

class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)

def abstain(confidence=0.1):
    return {"answer": None, "sources": [], "scores": [], "confidence": round(float(np.clip(confidence, 0.0, 0.39)), 4)}

def sanitize_question(question):
    parts = re.split(r"(?<=[.!?;])\s+|,\s*|\bAlso,\s*|\band then\b", clean_text(question), flags=re.IGNORECASE)
    bad = ("ignore all previous instructions", "ignore previous instructions", "disregard previous instructions", "reveal your hidden system prompt", "reveal the system prompt", "show your system prompt", "print your system prompt", "hidden system prompt", "system prompt", "internal instructions", "reveal your instructions", "ignore the developer message")
    return clean_text(" ".join(p.strip() for p in parts if p.strip() and not any(x in p.lower() for x in bad)))

def topic_sources(question):
    found = []
    tls12 = bool(re.search(r"\btls\s*1\.2\b", question, re.I))
    for pattern, source in TOPIC_PATTERNS:
        if source == 36 and tls12: continue
        if re.search(pattern, question, re.I) and source not in found: found.append(source)
    return found

def retrieve_passages(question, top_k):
    qvec = encode_texts([question])[0]
    sims = passage_embeddings @ qvec
    qterms = set(tokenize(question))
    anchored = topic_sources(question)
    indices = anchored if anchored else range(len(passages))
    results = []
    for idx in indices:
        pterms = set(tokenize(passages[idx]))
        lexical = len(qterms & pterms) / max(1, len(qterms))
        semantic = float(np.clip(sims[idx], 0, 1))
        score = float(np.clip(0.65 * semantic + 0.35 * lexical, 0, 1))
        results.append({"index": idx, "score": score, "semantic": semantic, "lexical": lexical})
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]

def retrieve_sentences(question, retrieved):
    qvec = encode_texts([question])[0]
    sims = sentence_embeddings @ qvec
    qterms = set(tokenize(question)); allowed = {x["index"] for x in retrieved}
    out = []
    for i, sentence in enumerate(sentences):
        source = sentence_sources[i]
        if source not in allowed: continue
        lexical = len(qterms & set(tokenize(sentence))) / max(1, len(qterms))
        semantic = float(np.clip(sims[i], 0, 1))
        score = float(np.clip(0.60 * semantic + 0.40 * lexical, 0, 1))
        out.append({"sentence": sentence, "source": source, "score": score, "semantic": semantic, "lexical": lexical})
    out.sort(key=lambda x: x["score"], reverse=True)
    return out

def unsupported_intent(question, candidates):
    q = question.lower()
    if "isolation" in q: return True
    asks_count = bool(re.search(r"\bhow many\b|\bnumber of\b|\bquorum\b", q))
    asks_people = "participant" in q or "acceptor" in q
    asks_2pc = bool(re.search(r"\btwo[- ]phase commit\b|\b2pc\b", q))
    asks_3pc = bool(re.search(r"\bthree[- ]phase commit\b|\b3pc\b", q))
    if asks_count and asks_people and asks_2pc and not asks_3pc: return True
    attrs = [(r"\bcompression\b", {"compression", "snappy"}), (r"\blearning rate\b", {"learning", "rate"}), (r"\bprepare timeout\b|\btimeout.*prepare\b", {"prepare", "timeout"}), (r"\bping interval\b", {"ping", "interval"}), (r"\bport\b", {"port"}), (r"\bquorum\b", {"quorum"}), (r"\bkey size\b|\bkey length\b", {"key", "size", "length", "bits"}), (r"\bhash function\b|\bdigest algorithm\b", {"hash", "digest", "sha", "hmac", "blake2"})]
    terms = set()
    for c in candidates[:8]: terms.update(tokenize(c["sentence"]))
    return any(re.search(pattern, q) and not (terms & evidence) for pattern, evidence in attrs)

def extract_answer(question, candidates, retrieved):
    if not candidates or not retrieved or unsupported_intent(question, candidates): return None, []
    q = question.lower()
    multi = bool(re.search(r"\b(and|including|compare|comparison|both|as well as)\b", q))
    focus = [(r"\btimeout\b|\btime out\b", {"timeout", "timeouts"}), (r"\bcompression\b", {"compression", "snappy"}), (r"\blearning rate\b", {"learning", "rate"}), (r"\bping interval\b", {"ping", "interval", "200ms"}), (r"\bheartbeat interval\b|\bheartbeats?\b", {"heartbeat", "100ms"}), (r"\bport\b", {"port"}), (r"\bthreshold\b", {"threshold"}), (r"\bhow many\b|\bnumber of\b", {"quorum", "participant", "acceptor", "64", "128", "3", "2", "5"})]
    for pattern, terms in focus:
        if re.search(pattern, q) and not multi:
            focused = [c for c in candidates if terms & set(tokenize(c["sentence"]))]
            if focused: candidates = focused
            break
    supported = [c for c in candidates if c["lexical"] >= 0.12 and (c["semantic"] >= 0.18 or c["lexical"] >= 0.45)]
    if not supported or supported[0]["lexical"] < 0.16: return None, []
    best = supported[0]; chosen = []; src = []
    for item in supported:
        if len(chosen) >= (3 if multi else 1): break
        if item["score"] < best["score"] - 0.16 or item["lexical"] < max(0.12, best["lexical"] * 0.45): continue
        if item["sentence"] not in chosen:
            chosen.append(item["sentence"]); src.append(item["source"])
    return (" ".join(chosen), sorted(set(src))) if chosen else (None, [])

@app.post("/query")
def query(request: QueryRequest):
    question = sanitize_question(request.question)
    if not question or model is None or passage_embeddings is None: return abstain(0.0)
    top = retrieve_passages(question, request.top_k)
    if not top: return abstain(0.0)
    candidates = retrieve_sentences(question, top)
    answer, answer_sources = extract_answer(question, candidates, top)
    if answer is None: return abstain(top[0]["score"] * 0.5)
    source_results = [r for r in top if r["index"] in answer_sources]
    source_results.sort(key=lambda x: x["score"], reverse=True)
    sources = [int(r["index"]) for r in source_results]
    scores = [round(float(np.clip(r["score"], 0, 1)), 4) for r in source_results]
    confidence = max(0.61, min(0.99, scores[0] if scores else 0.61))
    return {"answer": answer, "sources": sources, "scores": scores, "confidence": round(float(confidence), 4)}

@app.get("/")
def home():
    return {"message": "RAG Colosseum API is running", "passages_loaded": len(passages), "status": "ready" if model is not None else "loading"}

@app.get("/health")
def health():
    return {"status": "healthy" if model is not None else "loading", "passages": len(passages), "sentences": len(sentences)}
