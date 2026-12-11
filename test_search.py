"""Run with:  python -m pytest"""

import numpy as np
import pytest

from search import MOODS, Library, book_text

library = Library()


@pytest.mark.parametrize(
    "query, words",
    [
        ("how to cook italian food", "Italy|Pasta|Italian|Cook"),
        ("space exploration and astronauts", "Space|Star|Moon|Rocket|Mars|Gravity"),
        ("training a pet dog", "Dog|Cesar|Pupp"),
        ("a detective solving a murder", "Murder|Detective|Death|Crime|Mystery"),
    ],
)
def test_known_queries_find_relevant_books(query, words):
    found, message = library.search(query)
    assert message == "" and len(found) == 16
    text = found.head(8)["title"] + " " + found.head(8)["description"]
    assert text.str.contains(words, case=False).sum() >= 4


@pytest.mark.parametrize("query", ["asdkjh qwpoei zmxncb", "blah blah nothing here", "12345", "", None])
def test_nonsense_returns_nothing(query):
    found, message = library.search(query)
    assert len(found) == 0 and message


def test_type_filter_is_strict():
    for kind in ["Fiction", "Nonfiction"]:
        assert set(library.search("a story about family", kind)[0]["simple_category"]) == {kind}
    children = library.search("a story about family", "Children's")[0]
    assert len(children) and children["categories"].str.contains("Juvenile").all()


@pytest.mark.parametrize("mood", list(MOODS))
def test_mood_changes_the_results(mood):
    plain = library.search("a story about family")[0]
    moody = library.search("a story about family", mood=mood)[0]
    columns = [f"{name}_rank" for name in MOODS[mood]]
    assert len(set(plain["isbn13"]) - set(moody["isbn13"])) >= 4
    assert moody[columns].mean().mean() > plain[columns].mean().mean() + 0.1


def test_no_repeated_books():
    found = library.search("a story about family")[0]
    assert not found.duplicated(["title", "authors"]).any()


def test_index_matches_the_books():
    sample = library.books.iloc[::500]
    fresh = library.model.encode(book_text(sample), normalize_embeddings=True)
    assert np.sum(fresh * library.index[sample.index], axis=1).min() > 0.99
