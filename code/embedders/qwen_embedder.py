# qwen_embedder.py

import ollama

QWEN_EMBED_MODEL = "qwen3-embedding:4b"

def embed_texts(texts):
    vectors = []
    for t in texts:
        resp = ollama.embeddings(model=QWEN_EMBED_MODEL, prompt=t)

        # Support both response formats ("embedding" or "embeddings")
        if "embedding" in resp:
            vectors.append(resp["embedding"])

        elif "embeddings" in resp:
            vectors.append(resp["embeddings"][0])

        else:
            raise RuntimeError(f"Unexpected Ollama response: {resp}")

    return vectors


def embed_one(text):
    resp = ollama.embeddings(model=QWEN_EMBED_MODEL, prompt=text)
    if "embedding" in resp:
        return resp["embedding"]
    return resp["embeddings"][0]