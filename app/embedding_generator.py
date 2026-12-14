
import os
from functools import lru_cache

# Windows Smart App Control blocks the optional `kernels` package, so tell
# transformers not to use it. Must be set before the import below.

from sentence_transformers import SentenceTransformer

os.environ["USE_HUB_KERNELS"] = "NO"

@lru_cache(maxsize=1)
def get_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def generate_embeddings(texts):
    model = get_model()
    return model.encode(texts, convert_to_numpy=True) if texts else []


