import gradio as gr

import app as litmatch


class Click:
    index = 0


def test_each_visitor_keeps_their_own_results():
    first = litmatch.search("how to cook italian food", "All", "All")[3]
    litmatch.search("space exploration and astronauts", "All", "All")  # someone else
    assert first[0]["title"] in litmatch.show(first, Click())
    assert isinstance(litmatch.app, gr.Blocks)
