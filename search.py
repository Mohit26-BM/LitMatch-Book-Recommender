"""Find books by meaning, then optionally filter by type and re-order by mood."""

from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
BOOKS_FILE = BASE_DIR / "books_enriched_production.csv"
INDEX_FILE = BASE_DIR / "embeddings.npy"
MODEL_NAME = "all-MiniLM-L6-v2"

# Best similarity below this means nothing in the collection is close.
# Chosen by trying real and nonsense queries: real ones scored 0.45 or more.
MIN_SIMILARITY = 0.40
CANDIDATES = 60  # a mood re-orders only this many of the closest books
SHOWN = 16

KINDS = ["All", "Fiction", "Nonfiction", "Children's"]
# mood -> emotion scores it looks at
MOODS = {
    "Happy": ["joy"],
    "Sad": ["sadness"],
    "Dark": ["fear", "sadness"],
    "Intense": ["anger", "fear"],
    "Surprising": ["surprise"],
}


def load_books():
    books = pd.read_csv(BOOKS_FILE)
    # Most books score low on every emotion, so compare each book with the others:
    # 1.0 means it has more of that emotion than any other book.
    for emotion in sorted({name for names in MOODS.values() for name in names}):
        books[f"{emotion}_rank"] = books[emotion].rank(pct=True)
    return books


def book_text(books):
    return (books["title"].fillna("") + ". " + books["description"].fillna("")).tolist()


class Library:
    def __init__(self):
        self.books = load_books()
        self.index = np.load(INDEX_FILE).astype("float32")
        if len(self.index) != len(self.books):
            raise RuntimeError("embeddings.npy does not match the book list. Run build_index.py.")
        self.model = SentenceTransformer(MODEL_NAME)

    def search(self, query, kind="All", mood="All"):
        """Return (books, message). `message` explains an empty result."""
        query = (query or "").strip()
        if len(query) < 3 or not any(c.isalpha() for c in query):
            return self.books.iloc[0:0], "Describe the book you are looking for in a few words."

        similarity = self.index @ self.model.encode(query, normalize_embeddings=True)
        if similarity.max() < MIN_SIMILARITY:
            return self.books.iloc[0:0], "Nothing close to that. Try describing the story or topic."

        found = self.books.assign(similarity=similarity)
        if kind == "Children's":
            found = found[found["categories"].str.contains("Juvenile", case=False, na=False)]
        elif kind in ("Fiction", "Nonfiction"):
            found = found[found["simple_category"] == kind]

        found = found.sort_values("similarity", ascending=False).drop_duplicates(["title", "authors"])

        if mood in MOODS:
            found = found.head(CANDIDATES)
            low, high = found["similarity"].min(), found["similarity"].max()
            closeness = (found["similarity"] - low) / (high - low) if high > low else 1.0
            feeling = found[[f"{name}_rank" for name in MOODS[mood]]].mean(axis=1)
            found = found.assign(score=0.5 * closeness + 0.5 * feeling)
            found = found.sort_values("score", ascending=False)

        return found.head(SHOWN), "" if len(found) else "No books of that type match."
