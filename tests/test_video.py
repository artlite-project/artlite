"""A video's frames and soundtrack (models/video.py) and which of them a prompt takes (models/video_plan.py; LFM3-VL's)
against llama.cpp's mtmd video helper (``tests.goldens.media.video_items``: as llama-server reads a video's bytes) on
videos made by ffmpeg: the frames' indices, size and RGB bit for bit, the pairs' timestamps, the soundtrack's pieces'
samples bit for bit; LFM3-Omni's mmproj (frames and soundtrack) and LFM3-VL-2B's (frames only). No NPU."""

import os
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

from artlite.model_config import lfm3omni_gguf, lfm3omni_mmproj, lfm3vl_gguf, lfm3vl_mmproj
from models import video as VD
from models import video_plan as P
from models.lfm3vl import host as H
from models.qwen3vl import host as Q
from models.sequence import Sequence

from .common import video_file, video_frames
from .goldens.media import video_items
from .model_files import require


def _ours(path: str, heard: bool) -> list[dict]:
    """The items of a video as Artlite reads it: per pair its timestamp, its frames, its soundtrack piece."""
    data = VD.read(path)
    info = VD.probe(data)
    plan = H.video_plan(info.n_frames, info.fps, info.width, info.height, heard=heard)
    fr = video_frames(data, info, plan.indices, (plan.width, plan.height))
    assert len(fr) == len(plan.indices)
    st = VD.soundtrack(data, info) if heard else None
    sl = plan.slices(len(st)) if st is not None else None
    out = []
    for g, (pair, stamp) in enumerate(zip(plan.pairs(), plan.stamps(), strict=True)):
        out.append({"text": stamp})
        out += [{"frame": fr[f]} for f in pair]
        if sl is not None and sl[g][1] > sl[g][0]:
            out.append({"audio": st[sl[g][0]:sl[g][1]]})
    return out


# LFM3-Omni on the videos but the astronaut's variants of another size or without audio; LFM3-VL (frames only, with a
# separate mmproj and scaling) where its plan differs: an odd last pair, the pixel bound, a long video
ITEMS = [("omni", n) for n in ("odd-25fps", "ntsc-start", "short", "big-1080p", "silent", "astronaut")] + \
    [("vl", n) for n in ("odd-25fps", "big-1080p", "astronaut")]


@pytest.mark.parametrize("model,name", ITEMS, ids=[f"{m}-{n}" for m, n in ITEMS])
def test_items(model: str, name: str) -> None:
    """Artlite's frames, timestamps and soundtrack pieces are llama.cpp's, bit for bit (LFM3-Omni: with the
    soundtrack; LFM3-VL: frames only)."""
    m, mm = (lfm3omni_gguf(), lfm3omni_mmproj()) if model == "omni" else (lfm3vl_gguf(), lfm3vl_mmproj())
    require(m, mm)
    path = video_file(name)
    want = video_items(m, mm, path)
    got = _ours(path, heard=model == "omni")
    kinds = lambda items: [next(k for k in ("text", "frame", "audio") if k in it) for it in items]
    assert kinds(got) == kinds(want)
    for a, b in zip(got, want, strict=True):
        if "text" in a:
            assert a["text"] == b["text"]
        else:
            k = "frame" if "frame" in a else "audio"
            assert a[k].shape == b[k].shape and np.array_equal(a[k], b[k]), (k, a[k].shape, b[k].shape)


def test_plans() -> None:
    """The frame count's bounds (4; 768, or 384 with the soundtrack; the video's frames), the indices (round of
    linspace), the size's rule (the pixel bound over all frames; small sides scaled up; a frame over the tower's
    largest image takes an image's size)."""
    p = H.video_plan(9000, 30.0, 1280, 720, heard=True)  # (5 min at 30 fps: 600 frames at 2 fps)
    assert len(p.indices) == 384 and p.indices[0] == 0 and p.indices[-1] == 8999
    assert len(H.video_plan(9000, 30.0, 1280, 720, heard=False).indices) == 600
    assert len(H.video_plan(3, 30.0, 64, 64, heard=False).indices) == 3  # (fewer frames than 4)
    assert H.video_plan(30, 30.0, 64, 64, heard=False).indices == (0, 10, 19, 29)  # (round(9.67), round(19.33))
    w, h = P.video_size(1280, 720, 60)  # (a 30 s 720p video at 2 fps: its 60 frames over 25.2 Mpx)
    assert w % 32 == h % 32 == 0 and 60 * w * h <= P.VIDEO_PIXELS[1] and (w, h) == (832, 480)
    assert P.video_size(16, 600, 8) == (32, 1216)  # (the narrow side scaled up to 32 first)
    big = H.video_plan(120, 60.0, 3840, 2160, heard=True)  # (2 s of 4K: 4 frames of 6 Mpx under the video bound)
    assert len(big.indices) == 4 and big.grid.tokens <= H.MAX_TOKENS  # (the tower's largest image instead)
    rows = H.video_plan(65, 25.0, 320, 240, heard=True)
    sl = rows.slices(41600)
    assert sl == [(0, 20480), (20480, 40960), (40960, 41600)] and rows.rows(sl, 33) == [(0, 16), (16, 32), (32, 33)]


# (llama.cpp's test_video_sequence_vllm_d3, from d3's runner: a stream's (frames, fps, width, height) -> the frames' size,
# their count, the last pair's timestamp)
D3 = [((32, 8.0, 640, 360), (576, 320), 8, "<3.6 seconds>"), ((300, 30.0, 640, 360), (576, 320), 20, "<9.7 seconds>"),
      ((600, 30.0, 640, 360), (576, 320), 32, "<19.6 seconds>"), ((225, 30.0, 1920, 1080), (576, 320), 15, "<7.5 seconds>")]


def test_d3_plans() -> None:
    """vllm-d3's plan: at most 32 frames, each of at most 196 merged tokens (transformers' Qwen3VLProcessor as d3's
    runner calls it: llama.cpp's test values), the sizes over an even number of frames; a chat's: LFM3-VL's rules."""
    for (n, fps, w, h), size, count, last in D3:
        p = Q.video_plan(n, fps, w, h, d3=True)
        assert (p.width, p.height, len(p.indices), p.stamps()[-1]) == (*size, count, last), (n, fps, w, h)
        assert p.grid.tokens <= Q.D3_TOKENS
        assert Q.video_plan(n, fps, w, h) == H.video_plan(n, fps, w, h, heard=False)


def _clip(path: str, *args: str) -> str:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args, path], check=True)
    return path


def test_rotation() -> None:
    """A clip that its container turns (a phone's portrait one): ffmpeg gives its frames upright, and ``probe`` their
    size; the pixels' aspect ratio (an anamorphic clip's) counts in ``shown`` alone, turned too."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("no ffmpeg")
    with tempfile.TemporaryDirectory() as tmp:
        plain = _clip(os.path.join(tmp, "plain.mp4"), "-f", "lavfi", "-i", "testsrc=size=160x96:rate=4:duration=2",
                      "-vf", "setsar=2/1", "-c:v", "libx264", "-pix_fmt", "yuv420p")
        for turn, size, shown in ((0, (160, 96), (320, 96)), (90, (96, 160), (96, 320)), (-90, (96, 160), (96, 320)),
                                  (180, (160, 96), (320, 96))):
            data = VD.read(_clip(os.path.join(tmp, f"r{turn}.mp4"), "-display_rotation", str(turn), "-i", plain, "-c",
                                 "copy") if turn else plain)
            info = VD.probe(data)
            assert ((info.width, info.height), info.shown) == (size, shown), turn
            frames = video_frames(data, info, [0, 5], size).astype(np.int32)
            upright = video_frames(VD.read(plain), VD.probe(VD.read(plain)), [0, 5], (160, 96)).astype(np.int32)
            assert np.abs(frames - np.rot90(upright, turn // 90, (1, 2))).max() <= 8, turn  # (chroma halved after the turn)


def test_no_count() -> None:
    """A container that does not record the frame count (WebM): ``probe`` counts the stream's packets."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("no ffmpeg")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "v.webm")
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=12:duration=0.5",
                        "-c:v", "libvpx-vp9", "-deadline", "realtime", path], check=True)
        info = VD.probe(VD.read(path))
        assert info.n_frames == 6 and (info.width, info.height) == (160, 120)


def test_regular() -> None:
    """A regular stream's frames are picked before ffmpeg converts them (``Info.regular``), with the pixels of the whole
    way (llama.cpp's command: every frame converted, the indices' kept): a short and a long video; the one that starts
    late (ffmpeg's constant-rate output duplicates its first frame from the file's start), a variable-rate stream
    (frames off their slots) and a stream with discarded packets (an edit list's lead-in) go the whole way."""
    import dataclasses
    with tempfile.TemporaryDirectory() as tmp:
        vfr = os.path.join(tmp, "vfr.mp4")  # (every third frame 40% of a slot late)
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=192x128:rate=10:duration=3", "-vf",
                        "settb=1/1000,setpts='N*100+if(eq(mod(N\\,3)\\,2)\\,40\\,0)'", "-fps_mode", "passthrough",
                        "-enc_time_base:v", "1/1000", vfr], check=True)
        cut = os.path.join(tmp, "cut.mp4")  # (stream-copied from a mid-GOP time: discarded lead-in packets)
        subprocess.run(["ffmpeg", "-v", "error", "-ss", "1.55", "-i", video_file("astronaut"), "-t", "4",
                        "-c", "copy", cut], check=True)
        paths = {n: video_file(n) for n in ("short", "astronaut", "ntsc-start")} | {"vfr": vfr, "cut": cut}
        for name, path in paths.items():
            data = VD.read(path)
            info = VD.probe(data)
            assert info.regular == (name not in ("ntsc-start", "vfr", "cut")), name
            plan = H.video_plan(info.n_frames, info.fps, info.width, info.height, heard=True)
            size = (plan.width, plan.height)
            fast = video_frames(data, info, plan.indices, size)
            slow = video_frames(data, dataclasses.replace(info, regular=False), plan.indices, size)
            assert np.array_equal(fast, slow)


def test_frames_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Data ffmpeg cannot read is a VideoError with its message (its error pipe drained meanwhile), and a constructor that
    fails after ffmpeg started leaves no process behind."""
    data = VD.read(video_file("short"))
    info = VD.probe(data)
    with pytest.raises(VD.VideoError, match="decoded no frame: .*Invalid data"), \
            VD.Frames(b"not a video" * 100, info, [0, 1], (200, 120)) as fr:
        list(fr)
    started = []
    real = subprocess.Popen
    monkeypatch.setattr(VD.subprocess, "Popen", lambda *a, **kw: started.append(real(*a, **kw)) or started[-1])
    monkeypatch.setattr(VD, "widen_pipe", lambda *a: (_ for _ in ()).throw(OSError("pipe")))
    with pytest.raises(OSError, match="pipe"):
        VD.Frames(data, info, [0, 1], (200, 120))
    assert len(started) == 1 and started[0].poll() is not None


def test_videos_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """A conversation's videos run the encoders once while their rows fit ``KEEP_BYTES``; the newest is always kept."""
    runs = []
    rows = lambda n: Sequence.media(np.zeros((n, 4), np.float32))
    monkeypatch.setattr(P, "KEEP_BYTES", 4 * 4 * 100)
    kept = P.Videos()
    for _ in range(3):
        for k, n in ((b"a", 20), (b"b", 30), (b"c", 50)):
            assert len(kept.get(k, lambda k=k, n=n: runs.append(k) or rows(n))) == n
    assert runs == [b"a", b"b", b"c"]
    kept.get(b"d", lambda: rows(200))
    assert list(kept._kept) == [b"d"]
