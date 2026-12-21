#!/usr/bin/env python
"""Rebuild the media of the SepGen-Dataset segments that contain CelebV-HQ footage.

The CelebV-HQ agreement does not allow redistribution, so the dataset ships manifests for these
segments but no media. This script composes them from your own CelebV-HQ download, with the
compositing code of the paper's build, and writes the same files the released shards hold:

    <out>/<segment>.mp4          768x512, 113 frames at 25 fps, the audio mix as an AAC track
    <out>/<segment>.mix.wav      16 kHz mono 16-bit
    <out>/<segment>.stem0.wav    the source the manifest row calls stem0
    <out>/<segment>.stem1.wav    the source the manifest row calls stem1

    python scripts/build_celebvhq_segments.py \
        --manifest data/SepGen-Dataset/train.jsonl data/SepGen-Dataset/validation.jsonl \
        --celebvhq-dir data/CelebV-HQ/downloaded_celebvhq/processed \
        --shards data/SepGen-Dataset/media/urmp/*.tar \
                 data/SepGen-Dataset/media/generated_clips/*.tar \
                 data/SepGen-Dataset/media/urmp_player_cells/*.tar \
        --out data/celebvhq_segments

Segments built (every row that has CelebV-HQ footage):
  celebvhq / split-screen            two speakers side by side
  celebvhq / split-screen-augmented  the split-screen of `source.augmentation.base_segment` with
                                     both panels rescaled and moved (the base must be in the
                                     manifests given)
  generated with a celebvhq_speaker  a speaker panel next to a URMP player panel or next to a
                                     generated clip. The player comes from `media/urmp_player_cells`
                                     (key <origin_segment>__stem<k>) when it is there, and is cut
                                     from the released URMP segment otherwise. The generated clip
                                     comes from `media/generated_clips` (key <seed>).

How a CelebV-HQ source becomes a stem (per `source.stems[k]`):
  1. the clip `<celebvhq_clip_id>.mp4` is conformed to 25 fps and 512x512;
  2. its 121-frame window starts at `clip_window_start_s` (video: frame round(25 * t) of the
     25 fps clip; audio: the original clip, mono, resampled to 16 kHz);
  3. the span `source_start_s`..`source_end_s` of the window is placed at
     `in_segment_start_s`..`in_segment_end_s` of the 4.52 s segment. Video frames outside the
     span hold the span's first (before) or last (after) frame. The audio span is RMS-normalised
     to 0.08, faded out over its last 10 ms (and faded in over its first 10 ms when `lead_fade`),
     and is silent outside the span;
  4. split-screen: each speaker's track is resized to 384x288 and placed on its `side` of a
     768x288 frame, and the frame is letterboxed to 768x512 with `source.letterbox.top_px` black
     rows on top, encoded at `source.letterbox.crf`. The mix is stem0 + stem1, and all three are
     scaled by one gain when a peak exceeds 0.99.

Run with the venv of setup.sh (torch, torchaudio, PyAV, soundfile, scipy) and ffmpeg on PATH.
CPU only. Fail-fast: a segment whose inputs are missing is listed in <out>/build_report.json and
the script exits non-zero unless --allow-missing is given.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from scipy.signal import resample_poly
from tqdm import tqdm

FPS = 25.0
NUM_FRAMES = 113                     # 4.52 s
WIN_FRAMES = 121                     # one CelebV-HQ window (`chunk_index`)
SR = 16000
SEG_SAMPLES = int(NUM_FRAMES * SR / FPS)          # 72320
SAMPLES_PER_FRAME = int(SR / FPS)                 # 640
CLIP_WH = 512                        # CelebV-HQ clips are 512x512
SPLIT_W, SPLIT_H = 768, 288          # the split-screen frame
CELL_W = SPLIT_W // 2
CANVAS_W, CANVAS_H = 768, 512        # the training canvas
PAD_TOP = 96                         # the URMP split-screen origins: 96 px on top, 128 px below
TARGET_RMS = 0.08
MIX_PEAK_CEILING = 0.99
FADE_SAMPLES = int(round(0.010 * SR))


# ----------------------------------------------------------------------------- small helpers
def ffmpeg(*args: str, stdin: bytes | None = None) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", *args], check=True, input=stdin)


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = (int(x) for x in s["r_frame_rate"].split("/"))
    return {"w": int(s["width"]), "h": int(s["height"]), "fps": num / den}


def decode_frames(path: Path, first: int = 0, count: int | None = None) -> np.ndarray:
    """RGB frames [first, first + count) of the first video stream -> (N, H, W, 3) uint8."""
    out = []
    with av.open(str(path)) as c:
        for i, fr in enumerate(c.decode(video=0)):
            if i < first:
                continue
            if count is not None and i >= first + count:
                break
            out.append(fr.to_ndarray(format="rgb24"))
    if count is not None and len(out) != count:
        raise SystemExit(f"{path}: frames [{first}, {first + count}) past the end ({first + len(out)})")
    return np.stack(out)


def decode_audio_16k(path: Path) -> torch.Tensor:
    """The whole audio track, channels averaged, resampled to 16 kHz -> (samples,) float32."""
    chunks, rate = [], None
    with av.open(str(path)) as c:
        for fr in c.decode(audio=0):
            rate = fr.sample_rate
            chunks.append(fr.to_ndarray().reshape(len(fr.layout.channels), -1) if fr.format.is_planar
                          else fr.to_ndarray().reshape(-1, len(fr.layout.channels)).T)
    if not chunks:
        raise SystemExit(f"{path}: no audio")
    a = torch.from_numpy(np.concatenate(chunks, axis=1).astype(np.float32)).mean(dim=0, keepdim=True)
    return (torchaudio.functional.resample(a, rate, SR) if rate != SR else a)[0]


def encode_video(frames: np.ndarray, dst: Path, crf: int) -> None:
    """(F, H, W, 3) uint8 -> H.264 yuv420p at 25 fps."""
    ffmpeg("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{frames.shape[2]}x{frames.shape[1]}",
           "-r", str(int(FPS)), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
           "-movflags", "+faststart", str(dst), stdin=np.ascontiguousarray(frames).tobytes())


def letterbox(src: Path, dst: Path, row: dict) -> None:
    """The 768x288 frame on the 768x512 canvas, as the row's `source.letterbox` records it."""
    lb = row["source"]["letterbox"]
    ffmpeg("-i", str(src), "-vf", f"pad={CANVAS_W}:{CANVAS_H}:0:{int(lb['top_px'])}:black", "-an",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(int(lb["crf"])), "-movflags", "+faststart",
           str(dst))


def write_wavs(d: Path, mix: np.ndarray, s0: np.ndarray, s1: np.ndarray) -> None:
    for name, x in (("mix.wav", mix), ("stem0.wav", s0), ("stem1.wav", s1)):
        sf.write(d / name, x, SR, subtype="PCM_16")


def finalize(seg: str, video: Path, wav_dir: Path, out: Path) -> None:
    """<seg>.mp4 = the video stream + the mix as AAC, and the three wavs, into --out."""
    ffmpeg("-i", str(video), "-i", str(wav_dir / "mix.wav"), "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-ac", "2", "-ar", str(SR),
           "-movflags", "+faststart", str(out / f"{seg}.mp4"))
    for name in ("mix.wav", "stem0.wav", "stem1.wav"):
        shutil.copyfile(wav_dir / name, out / f"{seg}.{name}")


def rms_norm(w: torch.Tensor) -> torch.Tensor:
    return w * (TARGET_RMS / w.pow(2).mean().sqrt().clamp_min(1e-6))


def raised_cosine(n: int, rising: bool) -> torch.Tensor:
    ramp = 0.5 * (1.0 + torch.cos(math.pi * torch.arange(n, dtype=torch.float32) / n))
    return torch.flip(ramp, [0]) if rising else ramp


def peak_gain(*xs) -> float:
    peak = max(float(np.max(np.abs(x))) for x in xs)
    return min(1.0, MIX_PEAK_CEILING / peak) if peak > MIX_PEAK_CEILING else 1.0


# ----------------------------------------------------------------------------- CelebV-HQ sources
def conform_clip(src: Path, dst: Path) -> None:
    """The clip at 25 fps and 512x512, the frame rate conversion of the paper's build."""
    p = probe(src)
    vf = [] if (p["w"], p["h"]) == (CLIP_WH, CLIP_WH) else ["-vf", f"scale={CLIP_WH}:{CLIP_WH}"]
    tmp = dst.with_suffix(".part.mp4")
    ffmpeg("-i", str(src), *vf, "-r", str(int(FPS)), "-c:v", "libx264", "-crf", "18", "-c:a", "aac",
           str(tmp))
    tmp.replace(dst)


def span(st: dict) -> dict:
    """Frame and sample indices of one CelebV-HQ source, from its manifest fields."""
    s, e = round(st["source_start_s"] * FPS), round(st["source_end_s"] * FPS)
    o = round(st["in_segment_start_s"] * FPS)
    oe = round(st["in_segment_end_s"] * FPS)
    if e - s != oe - o or not (0 <= s < e <= WIN_FRAMES) or not (0 <= o < oe <= NUM_FRAMES):
        raise SystemExit(f"{st['celebvhq_clip_id']}: inconsistent span {st}")
    return {"start": s, "end": e, "out_start": o, "out_end": oe}


def load_window(ctx: dict, st: dict) -> tuple[np.ndarray, torch.Tensor]:
    """The 121-frame window this source was taken from: (121, 512, 512, 3) uint8 frames of the
    25 fps clip from `clip_window_start_s`, and the 16 kHz audio of the original clip from the
    same time."""
    t0 = float(st["clip_window_start_s"])
    cid = st["celebvhq_clip_id"]
    frames = decode_frames(ctx["clips25"] / f"{cid}.mp4", int(round(t0 * FPS)), WIN_FRAMES)
    audio = decode_audio_16k(ctx["celebvhq_dir"] / f"{cid}.mp4")
    a0 = int(round(t0 * SR))
    audio = audio[a0:a0 + WIN_FRAMES * SAMPLES_PER_FRAME]
    return frames, audio


def speaker_track(frames: np.ndarray, st: dict) -> torch.Tensor:
    """This speaker's 113-frame track at 384x288, float in [0, 1]: freeze, span, freeze."""
    sp = span(st)
    window = torch.from_numpy(frames[sp["start"]:sp["end"]]).permute(0, 3, 1, 2).float() / 255.0
    window = F.interpolate(window, size=(SPLIT_H, CELL_W), mode="bilinear", align_corners=False,
                           antialias=True)
    parts = []
    if sp["out_start"]:
        parts.append(window[:1].expand(sp["out_start"], -1, -1, -1))
    parts.append(window)
    if NUM_FRAMES - sp["out_end"]:
        parts.append(window[-1:].expand(NUM_FRAMES - sp["out_end"], -1, -1, -1))
    track = torch.cat(parts, dim=0)
    if track.shape[0] != NUM_FRAMES:
        raise SystemExit(f"{st['celebvhq_clip_id']}: built {track.shape[0]} frames")
    return track


def speaker_stem(audio: torch.Tensor, st: dict) -> torch.Tensor:
    """This speaker's 4.52 s stem: the RMS-normalised span at its offset, digital silence else."""
    sp = span(st)
    a, b = sp["start"] * SAMPLES_PER_FRAME, sp["end"] * SAMPLES_PER_FRAME
    utt = audio[a:b]
    if utt.shape[0] < b - a:
        utt = torch.cat([utt, torch.zeros(b - a - utt.shape[0])])
    window = rms_norm(utt).clone()
    n = window.shape[0]
    fade = min(FADE_SAMPLES, n)
    window[n - fade:] *= raised_cosine(fade, rising=False)
    if st["lead_fade"]:
        window[:fade] *= raised_cosine(fade, rising=True)
    stem = torch.zeros(SEG_SAMPLES)
    off = sp["out_start"] * SAMPLES_PER_FRAME
    stem[off:off + n] = window
    return stem


def to_uint8(track: torch.Tensor) -> np.ndarray:
    return (track.clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous().numpy()


# ----------------------------------------------------------------------------- segment builders
def build_split_screen(row: dict, ctx: dict, wd: Path) -> Path:
    """celebvhq split-screen. Returns the 768x288 composite (kept for augmented variants)."""
    stems = sorted(row["source"]["stems"], key=lambda s: s["stem"])
    tracks, audio = [], []
    for st in stems:
        frames, a = load_window(ctx, st)
        tracks.append(speaker_track(frames, st))
        audio.append(speaker_stem(a, st).numpy())
    g = peak_gain(audio[0], audio[1], audio[0] + audio[1])
    s0, s1 = audio[0] * g, audio[1] * g
    by_side = {st["side"]: tr for st, tr in zip(stems, tracks)}
    if sorted(by_side) != ["left", "right"]:
        raise SystemExit(f"{row['segment']}: sides {[st['side'] for st in stems]}")
    frame = to_uint8(torch.cat([by_side["left"], by_side["right"]], dim=3))
    write_wavs(wd, s0 + s1, s0, s1)
    base288 = ctx["base288"] / f"{row['segment']}.mp4"
    encode_video(frame, base288, crf=23)
    letterbox(base288, wd / "video.mp4", row)
    ctx["report"]["peak_gain"] = [round(g, 6), row["mix"].get("peak_gain")]
    return base288


def build_augmented(row: dict, ctx: dict, wd: Path) -> None:
    """The base split-screen with each speaker's half cropped, rescaled and placed at
    `dst_xywh_px` (on the 768x288 frame), then letterboxed."""
    aug = row["source"]["augmentation"]
    base = aug["base_segment"]
    base288 = ctx["base288"] / f"{base}.mp4"
    if not base288.is_file():
        raise SystemExit(f"{row['segment']}: base {base} was not built first")
    graph = [f"[0:v]drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill[bg]"]
    panels = aug["panels"]
    for i, p in enumerate(panels):
        x, y, w, h = p["dst_xywh_px"]
        src_x = 0 if p["side"] == "left" else CELL_W
        graph.append(f"[0:v]crop={CELL_W}:{SPLIT_H}:{src_x}:0,scale={w}:{h}:flags=bicubic[p{i}]")
    prev = "bg"
    for i, p in enumerate(panels):
        x, y, _, _ = p["dst_xywh_px"]
        graph.append(f"[{prev}][p{i}]overlay={x}:{y}[v{i}]")
        prev = f"v{i}"
    aug288 = wd / "aug288.mp4"
    ffmpeg("-i", str(base288), "-filter_complex", ";".join(graph), "-map", f"[{prev}]",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(aug288))
    letterbox(aug288, wd / "video.mp4", row)
    for name in ("mix.wav", "stem0.wav", "stem1.wav"):
        shutil.copyfile(ctx["wav_cache"] / base / name, wd / name)


def frame_index_map(src_frames: int, src_fps: float) -> list[int]:
    """Source frame of each of the 113 output frames at 25 fps."""
    return [min(src_frames - 1, int(round(j * src_fps / FPS))) for j in range(NUM_FRAMES)]


def load_audio_window(path: Path) -> np.ndarray:
    """First 4.52 s of a wav, resampled to 16 kHz, zero-padded if short."""
    a, sr = sf.read(path, dtype="float32")
    if a.ndim != 1:
        raise SystemExit(f"{path}: expected mono, got {a.shape}")
    a = a[:int(round(NUM_FRAMES / FPS * sr))]
    if sr != SR:
        if sr % SR:
            raise SystemExit(f"{path}: sample rate {sr} is not a multiple of {SR}")
        a = resample_poly(a, 1, sr // SR).astype(np.float32)
    return np.concatenate([a, np.zeros(max(0, SEG_SAMPLES - len(a)), np.float32)])[:SEG_SAMPLES]


def roundtrip(frames: np.ndarray, wd: Path, name: str, passes: int) -> np.ndarray:
    """Encode/decode `passes` times at CRF 23, as the panel sources of the paper's build were."""
    for i in range(passes):
        p = wd / f"{name}.rt{i}.mp4"
        encode_video(frames, p, crf=23)
        frames = decode_frames(p)
    return frames


def panel_source(st: dict, ctx: dict, wd: Path) -> tuple[np.ndarray, Path]:
    """(113, h, w, 3) uint8 frames of the panel's source before the subject crop, and its wav."""
    kind = st["kind"]
    if kind == "celebvhq_speaker":
        frames, a = load_window(ctx, st)
        track = to_uint8(speaker_track(frames, st))
        wav = wd / f"stem{st['stem']}.source.wav"
        sf.write(wav, speaker_stem(a, st).numpy(), SR, subtype="PCM_16")
        return roundtrip(track, wd, f"stem{st['stem']}", passes=2), wav
    if kind == "urmp_player":
        origin = st["origin_segment"]
        cell = f"{origin}__stem{st['origin_stem']}"
        if ctx["media"].has(cell, ("mp4", "wav")):
            src = ctx["media"].fetch(cell, wd / "origin", ("mp4", "wav"))
            return decode_frames(src["mp4"], 0, NUM_FRAMES), src["wav"]
        src = ctx["media"].fetch(origin, wd / "origin")
        frames = decode_frames(src["mp4"], 0, NUM_FRAMES)
        if frames.shape[1:3] != (CANVAS_H, CANVAS_W) or frames[:, :PAD_TOP].mean() > 2.0:
            raise SystemExit(f"{origin}: expected a letterboxed 768x512 split-screen video")
        x, _, w, h = st["origin_crop_xywh_px"]
        crop = np.ascontiguousarray(frames[:, PAD_TOP:PAD_TOP + h, x:x + w])
        return roundtrip(crop, wd, f"stem{st['stem']}", passes=1), src[f"stem{st['origin_stem']}.wav"]
    if kind == "generated":
        src = ctx["media"].fetch(str(st["seed"]), wd / "generated", ("mp4", "wav"))
        mp4, wav = src["mp4"], src["wav"]
        info = probe(mp4)
        frames = decode_frames(mp4)
        idx = frame_index_map(len(frames), info["fps"])
        start = round(st.get("window_start_s", 0.0) * info["fps"])
        return frames[[start + i for i in idx]], wav
    raise SystemExit(f"unknown panel kind {kind}")


def build_generated(row: dict, ctx: dict, wd: Path) -> None:
    """Two panels, each cut to its subject window, resized to `panel_wh` and pasted at `panel_xy`
    on a black 768x512 canvas frame by frame (stem1 over stem0). Each stem is the panel's
    source audio, RMS-normalised to 0.08, and all three are scaled by one gain at a peak > 0.99."""
    stems = sorted(row["source"]["stems"], key=lambda s: s["stem"])
    canvas = np.zeros((NUM_FRAMES, CANVAS_H, CANVAS_W, 3), np.uint8)
    audio, gains = [], []
    for st in stems:
        frames, wav = panel_source(st, ctx, wd)
        cw, ch = st["crop_wh"]
        crop = np.stack([frames[f, y:y + ch, x:x + cw] for f, (x, y) in enumerate(st["crop_xy"])])
        w, h = st["panel_wh"]
        t = torch.from_numpy(crop).permute(0, 3, 1, 2).float()
        r = F.interpolate(t, size=(h, w), mode="area").clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
        for f, (x, y) in enumerate(st["panel_xy"]):
            canvas[f, y:y + h, x:x + w] = r[f]
        a = load_audio_window(wav)
        g = TARGET_RMS / max(float(np.sqrt(np.mean(a ** 2))), 1e-9)
        audio.append((a * g).astype(np.float32))
        gains.append(round(20 * math.log10(g), 2))
    mix = audio[0] + audio[1]
    clamp = peak_gain(mix, audio[0], audio[1])
    write_wavs(wd, (mix * clamp).astype(np.float32), (audio[0] * clamp).astype(np.float32),
               (audio[1] * clamp).astype(np.float32))
    encode_video(canvas, wd / "video.mp4", crf=18)
    ctx["report"]["peak_gain"] = [round(clamp, 6), row["mix"].get("peak_gain")]
    ctx["report"]["stem_gain_db"] = [gains, row["mix"].get("stem_gain_db")]


# ----------------------------------------------------------------------------- media sources
class ReleasedMedia:
    """Samples of the released shards (--shards) or of loose-file folders (--media-dir), by key.

    A key is a segment id (members mp4, mix.wav, stem0.wav, stem1.wav), a generated-clip seed or a
    URMP player cell (members mp4, wav)."""

    SEGMENT = ("mp4", "mix.wav", "stem0.wav", "stem1.wav")

    def __init__(self, shards: list[Path], dirs: list[Path]):
        self.where: dict[str, tuple] = {}
        self.members: dict[str, set] = {}
        for sh in shards:
            with tarfile.open(sh) as t:
                for m in t.getmembers():
                    key, _, ext = m.name.partition(".")
                    self.members.setdefault(key, set()).add(ext)
                    self.where.setdefault(key, ("tar", sh))
        for d in dirs:
            for p in d.iterdir():
                key, _, ext = p.name.partition(".")
                if self.where.setdefault(key, ("dir", d)) == ("dir", d):
                    self.members.setdefault(key, set()).add(ext)

    def has(self, key: str, names: tuple = SEGMENT) -> bool:
        return set(names) <= self.members.get(key, set())

    def fetch(self, key: str, dst: Path, names: tuple = SEGMENT) -> dict:
        if not self.has(key, names):
            raise SystemExit(f"{key}: not in --shards/--media-dir (needs {names})")
        dst.mkdir(parents=True, exist_ok=True)
        kind, loc = self.where[key]
        if kind == "tar":
            with tarfile.open(loc) as t:
                for n in names:
                    (dst / f"{key}.{n}").write_bytes(t.extractfile(f"{key}.{n}").read())
            loc = dst
        return {n: loc / f"{key}.{n}" for n in names}


# ----------------------------------------------------------------------------- driver
def needs_build(row: dict) -> bool:
    return row["family"] == "celebvhq" or any(
        st.get("kind") == "celebvhq_speaker" for st in row["source"]["stems"])


BUILD_FIELDS = {"celebvhq_source": ("clip_window_start_s", "lead_fade"),
                "generated_panel": ("crop_wh", "crop_xy", "panel_wh", "panel_xy")}


def check_build_fields(row: dict) -> None:
    """Fail-fast when the manifest predates the compositing fields this script reads."""
    need = []
    if row["family"] == "celebvhq" and "letterbox" not in row["source"]:
        need.append("source.letterbox")
    for st in row["source"]["stems"]:
        if "celebvhq_clip_id" in st:
            need += [f"stems[{st['stem']}].{k}" for k in BUILD_FIELDS["celebvhq_source"] if k not in st]
        if row["family"] == "generated":
            need += [f"stems[{st['stem']}].{k}" for k in BUILD_FIELDS["generated_panel"] if k not in st]
            if st["kind"] in ("celebvhq_speaker", "urmp_player") and "origin_crop_xywh_px" not in st:
                need.append(f"stems[{st['stem']}].origin_crop_xywh_px")
    if need:
        raise SystemExit(f"{row['segment']}: the manifest lacks {need}. Download the current "
                         "train.jsonl and validation.jsonl of SepGen-Dataset.")


def missing_inputs(row: dict, ctx: dict) -> list[str]:
    miss = []
    for st in row["source"]["stems"]:
        if "celebvhq_clip_id" in st:
            if not (ctx["clips25"] / f"{st['celebvhq_clip_id']}.mp4").is_file():
                miss.append(f"CelebV-HQ clip {st['celebvhq_clip_id']}")
        if st.get("kind") == "urmp_player" and not (
                ctx["media"].has(f"{st['origin_segment']}__stem{st['origin_stem']}", ("mp4", "wav"))
                or ctx["media"].has(st["origin_segment"])):
            miss.append(f"URMP player {st['origin_segment']} (media/urmp or media/urmp_player_cells)")
        if st.get("kind") == "generated" and not ctx["media"].has(str(st["seed"]), ("mp4", "wav")):
            miss.append(f"generated clip {st['seed']} (media/generated_clips)")
    aug = row["source"].get("augmentation")
    if aug is not None and aug["base_segment"] in ctx["missing"]:
        miss.append(f"base segment {aug['base_segment']}")
    return miss


def build_one(job: tuple) -> dict:
    row, ctx = job
    torch.set_num_threads(ctx["threads"])
    seg = row["segment"]
    wd = ctx["work"] / "segments" / seg
    wd.mkdir(parents=True, exist_ok=True)
    ctx = {**ctx, "report": {"segment": seg}}
    if row["family"] == "celebvhq" and "augmentation" not in row["source"]:
        build_split_screen(row, ctx, wd)
        dst = ctx["wav_cache"] / seg
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("mix.wav", "stem0.wav", "stem1.wav"):
            shutil.copyfile(wd / name, dst / name)
    elif row["family"] == "celebvhq":
        build_augmented(row, ctx, wd)
    else:
        build_generated(row, ctx, wd)
    finalize(seg, wd / "video.mp4", wd, ctx["out"])
    if not ctx["keep_work"]:
        shutil.rmtree(wd)
    return ctx["report"]


def conform_job(job: tuple) -> str:
    src, dst = job
    if not dst.is_file():
        conform_clip(src, dst)
    return dst.name


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, nargs="+", required=True,
                   help="train.jsonl and/or validation.jsonl of SepGen-Dataset")
    p.add_argument("--celebvhq-dir", type=Path, required=True,
                   help="CelebV-HQ clips named <celebvhq_clip_id>.mp4 (download_and_process.py output)")
    p.add_argument("--shards", type=Path, nargs="*", default=[],
                   help="released shards: media/urmp, media/generated_clips, media/urmp_player_cells")
    p.add_argument("--media-dir", type=Path, nargs="*", default=[],
                   help="folders of loose released files, used like --shards")
    p.add_argument("--out", type=Path, required=True, help="output folder of loose segment files")
    p.add_argument("--work", type=Path, default=None, help="scratch folder (default <out>/../build_work)")
    p.add_argument("--segments", default=None, help="comma-separated subset of segment ids")
    p.add_argument("--limit", type=int, default=None, help="only the first N selected segments")
    p.add_argument("--workers", type=int, default=4, help="parallel segments")
    p.add_argument("--threads", type=int, default=2, help="torch threads per worker")
    p.add_argument("--allow-missing", action="store_true",
                   help="skip segments whose inputs are missing and exit 0")
    p.add_argument("--keep-work", action="store_true", help="keep per-segment intermediate files")
    p.add_argument("--overwrite", action="store_true", help="rebuild segments already in --out")
    p.add_argument("--check", action="store_true",
                   help="only list which segments can be built from the inputs given, build nothing")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    work = args.work or args.out.parent / "build_work"
    for d in (args.out, work / "clips25", work / "base288", work / "wavs"):
        if not args.check:
            d.mkdir(parents=True, exist_ok=True)
    rows = {}
    for m in args.manifest:
        for line in open(m):
            r = json.loads(line)
            if needs_build(r):
                rows[r["segment"]] = r
    wanted = sorted(rows) if args.segments is None else [s.strip() for s in args.segments.split(",")]
    for s in wanted:
        if s not in rows:
            raise SystemExit(f"{s}: not a segment with CelebV-HQ footage in {args.manifest}")
    # an augmented segment needs its base split-screen
    for s in list(wanted):
        aug = rows[s]["source"].get("augmentation")
        if aug is not None and aug["base_segment"] not in wanted:
            if aug["base_segment"] not in rows:
                raise SystemExit(f"{s}: base {aug['base_segment']} is not in the manifests given")
            wanted.append(aug["base_segment"])
    wanted = sorted(set(wanted))[: args.limit] if args.limit else sorted(set(wanted))
    for s in wanted:
        check_build_fields(rows[s])

    # 1. conform every CelebV-HQ clip used to 25 fps, 512x512
    clips = sorted({st["celebvhq_clip_id"] for s in wanted for st in rows[s]["source"]["stems"]
                    if "celebvhq_clip_id" in st})
    have = [c for c in clips if (args.celebvhq_dir / f"{c}.mp4").is_file()]
    print(f"[build] {len(wanted)} segments, {len(clips)} CelebV-HQ clips ({len(have)} found)", flush=True)
    if not args.check:
        with ProcessPoolExecutor(args.workers) as ex:
            list(tqdm(ex.map(conform_job, [(args.celebvhq_dir / f"{c}.mp4", work / "clips25" / f"{c}.mp4")
                                           for c in have]), total=len(have), desc="conform clips"))

    ctx = {"clips25": args.celebvhq_dir if args.check else work / "clips25",
           "celebvhq_dir": args.celebvhq_dir, "base288": work / "base288", "wav_cache": work / "wavs",
           "work": work, "out": args.out,
           "media": ReleasedMedia(args.shards, args.media_dir), "threads": args.threads,
           "keep_work": args.keep_work, "missing": set()}
    skipped = {}
    order = ([s for s in wanted if rows[s]["family"] == "celebvhq" and "augmentation" not in rows[s]["source"]],
             [s for s in wanted if rows[s]["family"] == "celebvhq" and "augmentation" in rows[s]["source"]],
             [s for s in wanted if rows[s]["family"] == "generated"])
    reports = []
    for phase, segs in zip(("split-screen", "augmented", "generated"), order):
        jobs = []
        for s in segs:
            miss = missing_inputs(rows[s], ctx)
            if miss:
                skipped[s] = miss
                ctx["missing"].add(s)
                continue
            done = (args.out / f"{s}.stem1.wav").is_file() and \
                (phase != "split-screen" or (ctx["base288"] / f"{s}.mp4").is_file())
            if (done and not args.overwrite) or args.check:
                continue
            jobs.append((rows[s], ctx))
        with ProcessPoolExecutor(args.workers) as ex:
            reports += list(tqdm(ex.map(build_one, jobs), total=len(jobs), desc=phase))
    if args.check:
        print(f"[check] {len(wanted) - len(skipped)} of {len(wanted)} segments can be built, "
              f"{len(skipped)} lack inputs", flush=True)
        for s, why in skipped.items():
            print(f"  missing {s}: {'; '.join(why)}")
        return
    (args.out / "build_report.json").write_text(json.dumps(
        {"built": reports, "skipped": skipped}, indent=1))
    print(f"[build] built {len(reports)}, skipped {len(skipped)} -> {args.out}", flush=True)
    for s, why in list(skipped.items())[:20]:
        print(f"  skipped {s}: {'; '.join(why)}")
    if skipped and not args.allow_missing:
        raise SystemExit(f"{len(skipped)} segments skipped for missing inputs (see build_report.json); "
                         "pass --allow-missing to accept")


if __name__ == "__main__":
    main()
