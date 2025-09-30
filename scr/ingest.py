import os
import glob
import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from src.utils import load_pdf_text, chunk_text


MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384


def build_embeddings(docs_folder="data/docs", index_path="data/faiss.index", meta_path="data/meta.pkl"):
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    model = SentenceTransformer(MODEL_NAME)

    texts = []
    metas = []

    for f in glob.glob(os.path.join(docs_folder, "*")):
        if f.lower().endswith(".pdf"):
            txt = load_pdf_text(f)
        else:
            try:
                with open(f, "r", encoding="utf-8") as fh:
                    txt = fh.read()
            except Exception:
                txt = ""

        if not txt:
            continue

        chunks = chunk_text(txt)
        for idx, c in enumerate(chunks):
            texts.append(c)
            metas.append({"source": os.path.basename(f), "chunk": idx})

    print(f"Total chunks: {len(texts)}")

    if len(texts) == 0:
        print("No text chunks found. Put some files in data/docs/")
        return

    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    index = faiss.IndexFlatL2(EMBED_DIM)
    index.add(embeddings.astype(np.float32))

    faiss.write_index(index, index_path)

    with open(meta_path, "wb") as fh:
        pickle.dump({"texts": texts, "metas": metas}, fh)

    print("Saved index and metadata.")


if __name__ == "__main__":
    build_embeddings()
