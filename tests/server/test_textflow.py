"""The generated text's filters (``models.server.textflow``) on the host: the thought split (by markers, by blocks),
a thought's budget, the stop strings and the text held back until what follows decides."""

from models.server.textflow import (
    BlockSplitter,
    HarmonySplitter,
    HarmonyStops,
    ReasoningSplitter,
    StopMatcher,
    ThoughtBudget,
    held,
    thought_split,
)

from .fakes import BLOCKS, GEMMA, HARMONY, QWEN


def test_held() -> None:
    assert held("abc ST", ["STOP"]) == 2
    assert held("abc", ["STOP"]) == 0
    assert held("STO", ["STOP", "TOO"]) == 3
    assert held("STOP", ["STOP"]) == 0  # (all of a word is no start of one)


def test_splitter_and_stops() -> None:
    s = ReasoningSplitter(QWEN, inside=True)
    parts = [p for t in ["\nA", " b\n", "\n</th", "ink>", "\n", "\nC", "\n\nD", "\n"] for p in s.feed(t)] + s.flush()
    assert parts == [("reasoning_content", "A"), ("reasoning_content", " b"), ("content", "C"), ("content", "\n\nD")]
    s = ReasoningSplitter(GEMMA)
    parts = [p for t in ["Plain <|chan", "nel", " not a marker"] for p in s.feed(t)] + s.flush()
    assert "".join(t for _, t in parts) == "Plain <|channel not a marker" and {k for k, _ in parts} == {"content"}
    # a Qwen call that ends the thought without its close marker; a thought only begins the answer (Qwen's)
    s = ReasoningSplitter(QWEN, inside=True, ends=("<tool_call>",), once=True)
    parts = [p for t in ["Need to look.\n<tool", "_call>\n<function=f>", " text </think> <think> more"]
             for p in s.feed(t)] + s.flush()
    assert parts[0] == ("reasoning_content", "Need to look.") and {k for k, _ in parts[1:]} == {"content"}
    assert "".join(t for _, t in parts[1:]) == "<tool_call>\n<function=f> text </think> <think> more"
    s = ReasoningSplitter(QWEN, once=True)
    assert s.feed("</think>\n\nA <think>") + s.flush() == [("content", "A <think>")]
    m = StopMatcher(["STOP", "\n\n"])
    assert [m.feed(t) for t in ["Hello", " wor", "ld ST", "O"]] == [("Hello", False), (" wor", False), ("ld ", False),
                                                                     ("", False)]
    assert m.feed("P more") == ("", True) and m.word == "STOP"
    m = StopMatcher(["STOP"])
    assert m.feed("ST") == ("", False) and m.feed("ART") == ("START", False)


def test_blocks() -> None:
    """A turn of blocks, whatever its pieces: the thoughts, the text blocks' content without their markers or the white
    space around their text; another block (a call's) as it is; the thought the prompt opened; a budget counted inside
    thought blocks alone."""
    H, TH, TX, C, E = BLOCKS.header, BLOCKS.thought, BLOCKS.text, BLOCKS.call, BLOCKS.end
    text = f"{H}{TH} Hmm,\nyes. \n{E}{H}{TX}\nA {E}{H}{TX}B{E}{H}f{C}{{}}{E}"
    for step in (1, 2, 5, len(text)):
        s = BlockSplitter(BLOCKS)
        parts = [p for i in range(0, len(text), step) for p in s.feed(text[i:i + step])] + s.flush()
        joined = {k: "".join(v for kk, v in parts if kk == k) for k in ("reasoning_content", "content")}
        assert joined == {"reasoning_content": "Hmm,\nyes.", "content": f"AB{H}f{C}{{}}{E}"}, step
    s = BlockSplitter(BLOCKS, inside=True)
    assert s.inside and s.feed(f"still{E}") == [("reasoning_content", "still")] and s.answering and not s.inside
    b = ThoughtBudget(BlockSplitter(BLOCKS), budget=2)
    for piece, due in [(H, False), (TH, False), ("a", False), (" b", True)]:
        b.feed(piece)
        assert b.due() is due, piece
    b = ThoughtBudget(BlockSplitter(BLOCKS), budget=1)
    for piece in (H, TX, "a", " b"):
        b.feed(piece)
        assert not b.due()  # (a text block: no thought)


def harmony(text: str, step: int, **kw: bool) -> tuple[dict[str, str], HarmonySplitter]:
    s = thought_split((HARMONY.analysis, HARMONY.end), HARMONY, **kw)
    assert isinstance(s, HarmonySplitter)
    parts = [p for i in range(0, len(text), step) for p in s.feed(text[i:i + step])] + s.flush()
    return {k: "".join(v for kk, v in parts if kk == k) for k in {k for k, _ in parts}}, s


def test_harmony() -> None:
    """A turn of harmony messages, whatever its pieces: the analysis the thought, the final message and a commentary
    note the content, without their headers or the white space around them; a call in one form however its header names
    the recipient; a built-in tool's message dropped; a continued message; reasoning off; text where a header goes; a
    budget counted in the analysis alone, and its forced end."""
    ch, msg, end, con = HARMONY.channel, HARMONY.message, HARMONY.end, HARMONY.constrain
    turn = HARMONY.turn
    thought = f"{ch}analysis{msg} Hmm,\nyes. \n{end}{turn}"
    final = f"{ch}final{msg}\nDone. "
    head = f"{ch}commentary to=functions.f{msg}"
    cases = [  # (the turn's text, the content)
        (final, "Done."),
        (f"{ch}commentary{msg}Let me look.{end}{turn}{final}", "Let me look.Done."),
        (f"{ch}commentary to=functions.f {con}json{msg}{{}}", head + "{}"),
        (f" to=functions.f{ch}commentary json{msg}{{}}", head + "{}"),
        (f"{ch}analysis to=functions.f {con}json{msg}{{}}{end}", head + "{}" + end),
        (f"{ch}commentary to=assistant{ch}final{msg}Done.", "Done."),
        (f"{ch}final {con}json{msg}{{}}", "{}"),
        (f"{ch}analysis to=python code{msg}1 + 1{end}{turn}{final}", "Done."),
    ]
    for body, content in cases:
        for step in (1, 2, 5, len(thought + body)):
            got, s = harmony(thought + body, step)
            assert got == {"reasoning_content": "Hmm,\nyes.", "content": content} and s.answering, (body, step)
    for step in (1, 3, 100):
        assert harmony(f" still{end}{turn}{final}", step, inside=True)[0] == \
            {"reasoning_content": "still", "content": "Done."}
        assert harmony(" and more ", step, lead=False)[0] == {"content": " and more"}
        assert harmony(thought + final, step, reasoning=False)[0] == \
            {"content": f"{HARMONY.analysis}Hmm,\nyes.{end}Done."}
        assert harmony("Plain text.", step)[0] == {"content": "Plain text."}
        assert harmony(f"x y{end}", step)[0] == {"content": "x y"}  # (no header, ended: whatever the pieces)
        assert harmony(f"{ch}analysis{msg}cut", step)[0] == {"reasoning_content": "cut"}
        assert harmony(f"{ch}fin", step)[0] == {}  # (a header cut off)
    b = ThoughtBudget(HarmonySplitter(HARMONY), budget=2)
    for piece, due in [(ch, False), ("analysis", False), (msg, False), ("a", False), (" b", True)]:
        b.feed(piece)
        assert b.due() is due, piece
    b.feed(HARMONY.thought_end(calls=False))
    assert not b.due() and not b.split.inside and b.split.feed("42") == [("content", "42")]
    assert HARMONY.thought_end(calls=True) == end + turn


def test_harmony_stops() -> None:
    """A stop string is looked for in the messages' text and end markers, not in their headers; forced text moves the
    place too; a continued message starts in its text."""
    ch, msg, end, turn = HARMONY.channel, HARMONY.message, HARMONY.end, HARMONY.turn
    head = [ch, "analysis", msg]
    pieces = [*head, "T", end, HARMONY.start, "assistant", ch, "final", msg, "The", " answer"]
    m = HarmonyStops(["final", "assistant", "analysis", "swer"], HARMONY, header=True)
    got = [m.feed(p) for p in pieces]
    assert "".join(s for s, _ in got) == "".join(pieces).removesuffix("swer") and got[-1][1] and m.word == "swer"
    m = HarmonyStops([end], HARMONY, header=True)
    assert [m.feed(p) for p in (*head, "T", end)][-1] == ("", True)
    m = HarmonyStops(["TU", "final"], HARMONY, header=True)
    for p in (*head, "T"):
        m.feed(p)  # ("T" is held: it may begin "TU")
    assert m.skip(end + turn) == "T"
    assert [m.feed(p) for p in (ch, "final", msg)] == [(ch, False), ("final", False), (msg, False)]
    assert m.feed("final") == ("", True)
    m = HarmonyStops(["final"], HARMONY, header=False)
    assert m.feed("a final word") == ("a ", True)
    m = HarmonyStops(["plain"], HARMONY, header=True)
    assert m.feed("A plain answer.") == ("A ", True)  # (no header: the answer's text)
