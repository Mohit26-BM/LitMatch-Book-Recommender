"""LitMatch: describe a book, get recommendations."""

import gradio as gr
import pandas as pd

from search import BASE_DIR, KINDS, MOODS, Library

library = Library()
NO_COVER = str(BASE_DIR / "cover-not-found.jpg")


def cover(book):
    return f"{book['thumbnail']}&fife=w800" if pd.notna(book["thumbnail"]) else NO_COVER


def details(book):
    authors = book["authors"] if pd.notna(book["authors"]) else "Unknown"
    year = int(book["published_year"]) if pd.notna(book["published_year"]) else "unknown"
    return (
        f"## {book['title']}\n**{authors}** · {year} · {book['average_rating']:.1f} ⭐\n\n"
        f"{book['description']}"
    )


def search(query, kind, mood):
    found, message = library.search(query, kind, mood)
    books = found.to_dict("records")  # kept per visitor in gr.State
    gallery = [(cover(book), book["title"]) for book in books]
    return gallery, message, "", books


def show(books, event: gr.SelectData):
    return details(books[event.index])


with gr.Blocks(title="LitMatch") as app:
    gr.Markdown("# 📚 LitMatch\nDescribe the book you want, in your own words.")
    results = gr.State([])
    with gr.Row():
        query = gr.Textbox(label="Describe a book", placeholder="a mystery set in Victorian London", scale=3)
        kind = gr.Dropdown(KINDS, value="All", label="Type")
        mood = gr.Dropdown(["All", *MOODS], value="All", label="Mood")
    button = gr.Button("Search", variant="primary")
    message = gr.Markdown()
    gallery = gr.Gallery(columns=4, height="auto", object_fit="contain", show_label=False, allow_preview=False)
    chosen = gr.Markdown()

    for trigger in (button.click, query.submit):
        trigger(search, [query, kind, mood], [gallery, message, chosen, results])
    gallery.select(show, results, chosen)

if __name__ == "__main__":
    app.launch()
