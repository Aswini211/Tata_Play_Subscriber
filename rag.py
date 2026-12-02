"""Policy retrieval: chunking, Chroma collection, retrieve and answer.

Embeddings use Chroma's ONNXMiniLM_L6_V2 (all-MiniLM-L6-v2 without PyTorch).
"""
import glob
import os

import chromadb
from chromadb.utils import embedding_functions

from llm_client import call_llm

POLICY_DIR = os.path.join("data", "policies")
FALLBACK = "I don't have enough information to answer that."
THRESHOLD = 0.32  # midpoint between answerable and unanswerable similarities
GROUNDED_SYSTEM = ("POLICY ASSISTANT. You answer subscriber questions about company policy for the support desk. "
                   "Answer using only the context below. If the context does not contain the answer, "
                   "say that you do not have enough information.")
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."

_client = None
_collections = {}


def chunk_text(text, size=400, overlap=60):
    """Fixed-size chunks with overlap; stop when a chunk would only repeat old text."""
    step, chunks, start = size - overlap, [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step
    return chunks


def policy_files():
    """{file name: text} for each policy file."""
    return {os.path.basename(p): open(p, encoding="utf-8").read() for p in sorted(glob.glob(os.path.join(POLICY_DIR, "*.txt")))}


def build_collection(size=400, overlap=60):
    """Chunk and embed the policies into an in-memory cosine collection (cached)."""
    global _client
    if (size, overlap) in _collections:
        return _collections[(size, overlap)]
    _client = _client or chromadb.Client()
    name = f"policies_{size}_{overlap}"
    try:
        _client.delete_collection(name)
    except Exception:
        pass
    col = _client.create_collection(name, embedding_function=embedding_functions.ONNXMiniLM_L6_V2(),
                                    configuration={"hnsw": {"space": "cosine"}})
    ids, docs, metas = [], [], []
    for fname, text in policy_files().items():
        for i, ch in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{fname}#{i}")
            docs.append(ch)
            metas.append({"source": fname, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    _collections[(size, overlap)] = col
    return col


def retrieve(query, k=3, collection=None):
    """Top-k chunks with source, similarity (1 - distance) and text."""
    col = collection or build_collection()
    r = col.query(query_texts=[query], n_results=k)
    return [{"source": m["source"], "chunk": m["chunk"], "similarity": 1 - d, "text": t}
            for m, d, t in zip(r["metadatas"][0], r["distances"][0], r["documents"][0])]


def format_context(chunks):
    """Chunks as '[file]' + text, separated by blank lines."""
    return "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)


def answer(question, collection=None, threshold=THRESHOLD, grounded=True):
    """Answer from retrieved policy text. Returns (answer, sources, chunks).

    Grounded mode skips the model and returns FALLBACK if the best match is below the threshold.
    """
    chunks = retrieve(question, 3, collection)
    sources = [c["source"] for c in chunks]
    if grounded and chunks[0]["similarity"] < threshold:
        return FALLBACK, [], chunks
    user = f"CONTEXT:\n{format_context(chunks)}\nQUESTION:\n{question}"
    system = GROUNDED_SYSTEM if grounded else UNGROUNDED_SYSTEM
    return call_llm([{"role": "system", "content": system}, {"role": "user", "content": user}]), sources, chunks
