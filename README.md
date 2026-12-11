---
title: LitMatch Recommender
emoji: 📚
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.49.1
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Find books by describing them.
---

# LitMatch

Describe the book you want in your own words and get recommendations from 5,197 books.

[Try it on Hugging Face](https://huggingface.co/spaces/Mohit26BM/LitMatch-Recommender)

## How it works

1. Each book's title and description is turned into a vector with `all-MiniLM-L6-v2` (`embeddings.npy`).
2. Your description is turned into a vector the same way, and the closest books are returned.
3. **Type** keeps only fiction, nonfiction or children's books.
4. **Mood** re-orders the 60 closest books, weighing closeness and emotion equally.

If nothing is close enough, it says so instead of showing unrelated books.

## Limits

- Fiction or nonfiction labels for less common categories were predicted by a model that was right about 70% of the time.
- Emotion scores come from a model reading each description, and most descriptions read as neutral, so a mood is a relative preference.
- The cut-off for "nothing close" was set from a handful of trial queries.
- The collection is fixed; newer books are missing.

## Run it

With Python 3.12:

```bash
pip install -r requirements-dev.txt
python app.py            # first run downloads the model
python -m pytest         # tests
python build_index.py    # only after changing the book list or model
```

No API keys are needed.

## Data preparation

`Books_Recommendation.ipynb` and `Sentiment_Analysis.ipynb` show how the book list, labels and emotion scores were produced. `Vector_Search.ipynb` is an earlier experiment with Google embeddings and is not used by the app.

## What was wrong in the first version

| # | What it did | Why that is a problem | What happens now |
|---|---|---|---|
| 1 | Left the search database and its build script out of the repository | A fresh copy could not run | Index file and `build_index.py` included |
| 2 | Kept results in one shared variable | One visitor could see another's results | Kept per visitor |
| 3 | Gave mood 15% of the ranking on raw scores | With any mood, 15 of 16 results were unchanged | Books compared with each other; mood weighs half |
| 4 | Offered genres with as few as 2 books | The filter did almost nothing | Fiction, nonfiction and children's |
| 5 | Returned 16 books for any text | Nonsense got confident answers | A minimum closeness |
| 6 | Had no tests | None of this was visible | Tests for relevance, filters, mood and visitors |
| 7 | Used LangChain and ChromaDB for 5,197 books | More to install and keep in step than needed | One array and a dot product |
