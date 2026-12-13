"""The incremental detokenizer and the marks of a model's markers in its text (``detokenizer``). No NPU."""

from models.detokenizer import DATA, Marks, StreamDecoder, visible

MARKERS = ("<think>", "</think>", "<tool_call>", "<|channel>thought")


class Pieces:
    """A tokenizer of pieces: the markers a token each (but ``<|channel>thought``), other text a token per character;
    a piece fed by hand gets the next id."""

    def __init__(self) -> None:
        self.pieces = list(MARKERS[:3])

    def id(self, piece: str) -> int:
        if piece not in self.pieces:
            self.pieces.append(piece)
        return self.pieces.index(piece)

    def encode(self, text: str) -> list[int]:
        return [self.id(text)] if text in MARKERS[:3] else [self.id(c) for c in text]

    def decode_bytes(self, ids: list[int], *, special: bool = False) -> bytes:
        return "".join(self.pieces[i] for i in ids).encode()


def test_marks() -> None:
    """A marker that other tokens spell (over several, or inside one) is marked before its last character, its own
    token is not; a marker of several tokens stays text; ``visible`` gives the text back."""
    tok = Pieces()
    marks = Marks(tok, MARKERS)
    assert sorted(marks.ids.values()) == sorted(MARKERS[:3])
    pieces = ["a", "</", "thi", "nk>", "</think>", " <tool_call> ", "<tool_call>", "<", "|channel>thought", "<think"]
    dec = StreamDecoder(tok, marks=marks)
    out = [dec.feed(tok.id(p)) for p in pieces]
    assert out == ["a", "</", "thi", "nk" + DATA + ">", "</think>", " <tool_call" + DATA + "> ", "<tool_call>", "<",
                   "|channel>thought", "<think"]
    assert visible("".join(out)) == "".join(pieces)
    assert StreamDecoder(tok).feed(tok.id(" <tool_call> ")) == " <tool_call> "  # (no marks: the text as it is)
