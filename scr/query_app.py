import os
import pickle
import faiss
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import openai


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY


MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384
INDEX_PATH = "data/faiss.index"
META_PATH = "data/meta.pkl"


app = FastAPI()
model = SentenceTransformer(MODEL_NAME)


if not os.path.exists(INDEX_PATH) or not os.path.exists(META_PATH):
    print("Index or metadata not found. Run src/ingest.py first.")
    index, texts, metas = None, None, None
else:
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "rb") as fh:
        meta = pickle.load(fh)
    texts = meta["texts"]
    metas = meta["metas"]


class QueryReq(BaseModel):
    question: str
    top_k: int = 5


def retrieve(question: str, top_k: int = 5):
    qv = model.encode([question]).astype("float32")
    D, I = index.search(qv.reshape(1, -1), top_k)
    results = []
    for idx in I[0]:
        results.append({"text": texts[idx], "meta": metas[idx]})
    return results


def generate_with_openai(question: str, contexts: list):
    if not OPENAI_API_KEY:
        return "OPENAI_API_KEY not set. Set the environment variable or modify the code to use a local model."

    prompt = "Use the following context to answer the question. If the answer isn't in the context, say you don't know.\n\n"
    for i, c in enumerate(contexts):
        prompt += f"Context {i+1}:\n{c['text']}\n\n"
    prompt += f"Question: {question}\nAnswer:"

    resp = openai.Completion.create(
        engine="text-davinci-003",
        prompt=prompt,
        max_tokens=256,
        temperature=0.0
    )
    return resp["choices"][0]["text"].strip()


@app.post("/query")
def query(q: QueryReq):
    if index is None:
        return {"error": "No index found. Please run ingestion first."}
    retrieved = retrieve(q.question, q.top_k)
    answer = generate_with_openai(q.question, retrieved)
    return {"answer": answer, "retrieved": retrieved}
