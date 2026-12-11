"""Turn every book's title and description into a vector and save embeddings.npy.

Run with:  python build_index.py     (a few minutes on a CPU)
Needed only when the book list or the model changes.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

from search import INDEX_FILE, MODEL_NAME, book_text, load_books

if __name__ == "__main__":
    vectors = SentenceTransformer(MODEL_NAME).encode(
        book_text(load_books()), batch_size=64, normalize_embeddings=True, show_progress_bar=True
    )
    np.save(INDEX_FILE, vectors.astype("float16"))  # half the size, same ranking
    print(f"Saved {INDEX_FILE.name}: {vectors.shape}")
