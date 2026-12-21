#!/usr/bin/env python
"""Build the precomputed training root that train.py reads from the SepGen-Dataset media and
manifest (docs/DATA.md lists the directories).

    python scripts/precompute.py \
        --manifest data/SepGen-Dataset/train.jsonl \
        --shards data/SepGen-Dataset/media/*/train-*.tar \
        --media-dir data/celebvhq_segments \
        --out data/precomputed_train

Inputs. Each segment's media is read from the released WebDataset shards (--shards) or from a
folder of loose files with the same names (--media-dir, the output of
scripts/build_celebvhq_segments.py): <segment>.mp4, <segment>.mix.wav, <segment>.stem0.wav,
<segment>.stem1.wav. Captions, source boxes and register availability come from the manifest row.

Stages (--stages, default all, each one resumable):
  stage     copy the media of each segment to --work and mux each wav into the video as a
            stereo AAC track (clip_mix.mp4, clip_stem0.mp4, clip_stem1.mp4) with the encoder
            settings of the paper's build. The audio latents are encoded from these tracks, as
            in the paper's build.
  meta      register_avail/ and stem_boxes/ from the manifest (CPU, seconds).
  latents   latents/ from clip_mix.mp4 with the LTX-2.5 video VAE, and audio_latents_mix/,
            audio_latents_stem0/, audio_latents_stem1/ from the three audio tracks with the
            LTX-2.5 audio VAE. Uses the loaders of the upstream ltx_trainer process_videos.py,
            so the frame handling, resizing, trimming and padding are upstream's.
  text      every distinct caption string through the Gemma-4 text encoder and the feature
            extractor (the stage before the embeddings connector), as upstream
            process_captions.py does. One encode per distinct string, cached in --work.
  assemble  the condition directories of all three caption registers. Identical blobs are
            hardlinked, so --work and --out should be on one filesystem for the cache, and
            every blob inside --out is written once.

Caption registers. A register missing from a row (its `captions` has no such key) gets
register_avail 0 and is never drawn in training, but its directories still need a file: the
trainer drops any segment that is absent from one of its data directories. Those slots hold a
copy of the first available register.

Stem caption mask. In the semantic register, the two stem captions of the published checkpoints
were passed through the embeddings connector with the attention mask of the scene caption (the
blobs carried no `audio_prompt_attention_mask`, and train.py falls back to the scene mask). The
default --semantic-stem-mask scene writes that mask into the blob, which reproduces this exactly.
--semantic-stem-mask own writes each caption's own mask.

Needs the LTX-2 checkout that setup.sh installs (--ltx-dir) and the LTX-2.5 weights
(download_weights.sh). Run from the repository root with the venv of setup.sh.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import torch
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[1]

FPS, NUM_FRAMES, WIDTH, HEIGHT = 25, 113, 768, 512
LATENT_FRAMES, LATENT_H, LATENT_W = 15, 16, 24        # video latent grid
RESOLUTION_BUCKET = (NUM_FRAMES, HEIGHT, WIDTH)         # (frames, height, width), upstream order
# AAC settings of the paper's build. Stereo, at the wav's own sample rate (48 kHz for URMP), except
# the geometric augmentations (rows with source.augmentation), which were muxed at 16 kHz. With
# these settings the CelebV-HQ, VGGSound and generated tracks come out bit-identical to the ones
# the published checkpoints were trained on.
AAC_DEFAULT = ["-c:a", "aac", "-ac", "2"]
AAC_AUGMENTED = ["-c:a", "aac", "-ar", "16000", "-ac", "2"]
AAC_BY_FAMILY = {"generated": ["-c:a", "aac", "-b:a", "192k", "-ac", "2"]}


def aac_options(row: dict) -> list[str]:
    if row["source"].get("augmentation"):
        return AAC_AUGMENTED
    return AAC_BY_FAMILY.get(row["family"], AAC_DEFAULT)

# Manifest register name -> directory suffix, in the order register_avail lists them.
REGISTERS = [("semantic", ""), ("positional", "_pos"), ("short", "_short")]
# Manifest caption slot -> directory prefix.
SLOTS = [("scene", "conditions"), ("scene_audio", "conditions_scene_audio"),
         ("stem0", "conditions_stem_audio0"), ("stem1", "conditions_stem_audio1")]
CONDITION_DIRS = [f"{d}{sfx}" for _, sfx in REGISTERS for _, d in SLOTS]
LATENT_DIRS = ["latents", "audio_latents_mix", "audio_latents_stem0", "audio_latents_stem1"]
META_DIRS = ["register_avail", "stem_boxes"]
ALL_DIRS = LATENT_DIRS + CONDITION_DIRS + META_DIRS

# Released file suffix -> staged file name.
MEDIA_FILES = {".mp4": "clip.mp4", ".mix.wav": "mix.wav", ".stem0.wav": "stem_0.wav",
               ".stem1.wav": "stem_1.wav"}
# Staged wav -> muxed mp4 -> audio latent directory.
AUDIO_TRACKS = [("mix.wav", "clip_mix.mp4", "audio_latents_mix"),
                ("stem_0.wav", "clip_stem0.mp4", "audio_latents_stem0"),
                ("stem_1.wav", "clip_stem1.mp4", "audio_latents_stem1")]
STAGES = ["stage", "meta", "latents", "text", "assemble"]
TRAJECTORY_METHOD = "panel trajectory (per latent frame)"     # stem_boxes.method of moving panels


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, required=True,
                   help="train.jsonl (or validation.jsonl) of SepGen-Dataset")
    p.add_argument("--shards", type=Path, nargs="*", default=[],
                   help="released WebDataset shards (media/<family>/<split>-NNNNN.tar)")
    p.add_argument("--media-dir", type=Path, nargs="*", default=[],
                   help="folders of loose <segment>.mp4/.mix.wav/.stem0.wav/.stem1.wav files")
    p.add_argument("--out", type=Path, required=True,
                   help="the precomputed root (train.py --data-root)")
    p.add_argument("--work", type=Path, default=None,
                   help="staged media and the text cache (default: <out>/../precompute_work)")
    p.add_argument("--models-dir", type=Path,
                   default=Path(os.environ.get("SEPGEN_MODELS", REPO / "models/ltx2.5")),
                   help="LTX-2.5 weights (download_weights.sh)")
    p.add_argument("--ltx-dir", type=Path,
                   default=Path(os.environ.get("LTX_DIR", REPO / "LTX-2")),
                   help="the LTX-2 checkout of setup.sh (for ltx-trainer's process_videos.py)")
    p.add_argument("--stages", default=",".join(STAGES),
                   help=f"comma-separated subset of {','.join(STAGES)}")
    p.add_argument("--segments", default=None,
                   help="comma-separated segment ids (default: every row of the manifest)")
    p.add_argument("--limit", type=int, default=None, help="only the first N selected segments")
    p.add_argument("--allow-missing-media", action="store_true",
                   help="skip manifest rows whose media is in no --shards/--media-dir (default: "
                        "fail). Without it, a partial root would train on a silent subset.")
    p.add_argument("--device", default="cuda", help="device for the VAEs and the text encoder")
    p.add_argument("--semantic-stem-mask", choices=["scene", "own"], default="scene",
                   help="attention mask stored with the semantic-register stem captions (see top)")
    p.add_argument("--overwrite", action="store_true", help="redo outputs that already exist")
    p.add_argument("--threads", type=int, default=8, help="CPU threads for torch")
    a = p.parse_args()
    a.stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    bad = sorted(set(a.stages) - set(STAGES))
    if bad:
        raise SystemExit(f"unknown stage(s) {bad}; choose from {STAGES}")
    if a.work is None:
        a.work = a.out.resolve().parent / "precompute_work"
    return a


# ---------------------------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------------------------
def load_rows(manifest: Path, segments: str | None, limit: int | None) -> list[dict]:
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    by_id = {r["segment"]: r for r in rows}
    if len(by_id) != len(rows):
        raise SystemExit(f"{manifest}: duplicate segment ids")
    if segments:
        want = [s.strip() for s in segments.split(",") if s.strip()]
        unknown = [s for s in want if s not in by_id]
        if unknown:
            raise SystemExit(f"segments not in {manifest.name}: {unknown}")
        rows = [by_id[s] for s in want]
    if limit:
        rows = rows[:limit]
    for r in rows:
        geo = (r["num_frames"], r["width"], r["height"], r["fps"])
        if geo != (NUM_FRAMES, WIDTH, HEIGHT, FPS):
            raise SystemExit(f"{r['segment']}: geometry {geo}, expected "
                             f"{(NUM_FRAMES, WIDTH, HEIGHT, FPS)}")
    return rows


def register_avail(row: dict) -> list[float]:
    return [1.0 if name in row["captions"] else 0.0 for name, _ in REGISTERS]


def caption_plan(row: dict) -> dict[str, dict]:
    """Condition directory -> {"prompt", "register", "slot", "available"} for one segment.

    An unavailable register takes the strings of the first available one (never drawn)."""
    caps = row["captions"]
    available = [name for name, _ in REGISTERS if name in caps]
    if not available:
        raise SystemExit(f"{row['segment']}: no caption register")
    plan = {}
    for name, sfx in REGISTERS:
        src = name if name in caps else available[0]
        for slot, d in SLOTS:
            text = caps[src].get(slot)
            if not text:
                raise SystemExit(f"{row['segment']}: register {src} has no {slot} caption")
            plan[f"{d}{sfx}"] = {"prompt": text, "register": src, "slot": slot,
                                 "available": name in caps}
    return plan


def snap(v: float, cells: int) -> float:
    """Undo the manifest's 4-decimal rounding of a box edge that sits on a latent-cell boundary.

    The positional mask selects the latent cells whose corner satisfies x0 <= x < x1, so an edge
    exactly on a cell boundary (1/24 = 0.041666...) that the manifest rounded up to 0.0417 would
    drop a whole column. Edges within the rounding error (5e-5) of a boundary are put back on it.
    Other edges keep their rounded value, which selects the same cells."""
    k = round(v * cells)
    return k / cells if abs(v - k / cells) <= 6e-5 else v


def stem_boxes(row: dict) -> dict:
    sb = row["stem_boxes"]
    if sb is None:      # validation rows without boxes
        return {"boxes": torch.zeros(2, LATENT_FRAMES, 4), "valid": torch.zeros(2, dtype=torch.bool),
                "source": "none"}
    if sb["method"] == TRAJECTORY_METHOD:
        # Moving panels have edges anywhere on the frame, often a hair off a cell boundary, and
        # snapping those would move them across it. They are used as written.
        boxes = torch.tensor(sb["boxes"], dtype=torch.float32)
    else:
        w, h = LATENT_W, LATENT_H
        boxes = torch.tensor([[[snap(x0, w), snap(y0, h), snap(x1, w), snap(y1, h)]
                               for x0, y0, x1, y1 in stem] for stem in sb["boxes"]],
                             dtype=torch.float32)
    if tuple(boxes.shape) != (2, LATENT_FRAMES, 4):
        raise SystemExit(f"{row['segment']}: stem boxes {tuple(boxes.shape)}")
    return {"boxes": boxes, "valid": torch.tensor(sb["valid"], dtype=torch.bool),
            "source": sb["method"]}


# ---------------------------------------------------------------------------------------------
# Stage: media
# ---------------------------------------------------------------------------------------------
def split_member(name: str) -> tuple[str, str] | None:
    base = Path(name).name
    for suffix in MEDIA_FILES:
        if base.endswith(suffix):
            return base[: -len(suffix)], suffix
    return None


def stage_media(rows: list[dict], shards: list[Path], media_dirs: list[Path], work: Path,
                allow_missing: bool, overwrite: bool) -> list[dict]:
    want = {r["segment"] for r in rows}
    found: dict[str, str] = {}

    def claim(seg: str, where: str) -> None:
        if found.setdefault(seg, where) != where:
            raise SystemExit(f"{seg}: media found in both {found[seg]} and {where}")

    for d in media_dirs:
        for seg in sorted(want):
            if (d / f"{seg}.mp4").is_file():
                claim(seg, str(d))
    in_shard: dict[str, Path] = {}
    for shard in tqdm(shards, desc="index shards"):
        with tarfile.open(shard) as tar:
            for m in tar:
                hit = split_member(m.name)
                if hit and hit[0] in want:
                    claim(hit[0], str(shard))
                    in_shard[hit[0]] = shard

    missing = sorted(want - set(found))
    if missing and not allow_missing:
        raise SystemExit(f"{len(missing)} segments have no media in --shards/--media-dir, e.g. "
                         f"{missing[:5]} (CelebV-HQ segments come from "
                         "scripts/build_celebvhq_segments.py; --allow-missing-media skips them)")
    if missing:
        print(f"[precompute] skipping {len(missing)} segments without media", flush=True)
    rows = [r for r in rows if r["segment"] in found]

    def done(seg: str) -> bool:
        return all((work / "media" / seg / f).is_file() for _, f, _ in AUDIO_TRACKS)

    todo = [r["segment"] for r in rows if overwrite or not done(r["segment"])]
    # Copy the released files.
    for d in media_dirs:
        for seg in [s for s in todo if found[s] == str(d)]:
            dst = work / "media" / seg
            dst.mkdir(parents=True, exist_ok=True)
            for suffix, name in MEDIA_FILES.items():
                src = d / f"{seg}{suffix}"
                if not src.is_file():
                    raise SystemExit(f"{seg}: {src} is missing")
                shutil.copyfile(src, dst / name)
    by_shard: dict[Path, set] = {}
    for seg in todo:
        if seg in in_shard:
            by_shard.setdefault(in_shard[seg], set()).add(seg)
    for shard, segs in tqdm(sorted(by_shard.items()), desc="extract shards"):
        got: dict[str, set] = {s: set() for s in segs}
        with tarfile.open(shard) as tar:
            for m in tar:
                hit = split_member(m.name)
                if not hit or hit[0] not in segs:
                    continue
                seg, suffix = hit
                dst = work / "media" / seg
                dst.mkdir(parents=True, exist_ok=True)
                (dst / MEDIA_FILES[suffix]).write_bytes(tar.extractfile(m).read())
                got[seg].add(suffix)
        short = {s: sorted(set(MEDIA_FILES) - g) for s, g in got.items() if g != set(MEDIA_FILES)}
        if short:
            raise SystemExit(f"{shard}: segments with missing members {short}")
    # Mux each wav into the video as the stereo AAC track the audio latents are read from.
    by_seg = {r["segment"]: r for r in rows}
    for seg in tqdm(todo, desc="mux audio tracks"):
        d = work / "media" / seg
        aac = aac_options(by_seg[seg])
        for wav, mp4, _ in AUDIO_TRACKS:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(d / "clip.mp4"),
                            "-i", str(d / wav), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                            *aac, "-shortest", "-movflags", "+faststart", str(d / mp4)], check=True)
    return rows


# ---------------------------------------------------------------------------------------------
# Stage: meta
# ---------------------------------------------------------------------------------------------
def write_meta(rows: list[dict], out: Path, overwrite: bool) -> None:
    for d in META_DIRS:
        (out / d).mkdir(parents=True, exist_ok=True)
    order = [sfx for _, sfx in REGISTERS]
    for r in tqdm(rows, desc="meta"):
        seg = r["segment"]
        p = out / "register_avail" / f"{seg}.pt"
        if overwrite or not p.is_file():
            torch.save({"avail": torch.tensor(register_avail(r), dtype=torch.float32),
                        "registers": order}, p)
        p = out / "stem_boxes" / f"{seg}.pt"
        if overwrite or not p.is_file():
            torch.save(stem_boxes(r), p)


# ---------------------------------------------------------------------------------------------
# Stage: latents
# ---------------------------------------------------------------------------------------------
def import_process_videos(ltx_dir: Path):
    scripts = ltx_dir / "packages/ltx-trainer/scripts"
    if not (scripts / "process_videos.py").is_file():
        raise SystemExit(f"{scripts}/process_videos.py not found: point --ltx-dir at the LTX-2 "
                         "checkout of setup.sh")
    sys.path.insert(0, str(scripts))
    import process_videos  # noqa: PLC0415
    return process_videos


def encode_latents(rows: list[dict], work: Path, out: Path, models: dict, ltx_dir: Path,
                   device: str, overwrite: bool) -> None:
    pv = import_process_videos(ltx_dir)
    from ltx_core.model.audio_vae import AudioProcessor  # noqa: PLC0415
    from ltx_core.types import Audio  # noqa: PLC0415
    from ltx_trainer.model_loader import (load_audio_vae_encoder,  # noqa: PLC0415
                                          load_video_vae_encoder, read_video_scale_factors)

    for d in LATENT_DIRS:
        (out / d).mkdir(parents=True, exist_ok=True)
    todo = [r["segment"] for r in rows
            if overwrite or not all((out / d / f"{r['segment']}.pt").is_file() for d in LATENT_DIRS)]
    if not todo:
        return
    # Upstream's own dataset class: frame reading, bucket resize/crop, [-1, 1] normalisation, and
    # the audio track trimmed or padded to the video's duration.
    listing = work / "media" / "_latents_dataset.json"
    listing.write_text(json.dumps([{"media_path": f"{s}/clip_mix.mp4"} for s in todo], indent=1))
    dataset = pv.MediaDataset(dataset_file=listing, main_media_column="media_path",
                              video_column="media_path", resolution_buckets=[RESOLUTION_BUCKET],
                              with_audio=True)
    if len(dataset) != len(todo):
        kept = {p.parent.name for p in dataset.video_paths}
        raise SystemExit(f"process_videos rejected {sorted(set(todo) - kept)[:5]} (fewer than "
                         f"{NUM_FRAMES} frames?)")

    dev = torch.device(device)
    scale_factors = read_video_scale_factors(models["video_vae"])
    vae = load_video_vae_encoder(models["video_vae"], device=dev, dtype=torch.bfloat16)
    audio_vae = load_audio_vae_encoder(checkpoint_path=models["audio_vae"], device=dev,
                                       dtype=torch.float32)
    audio_processor = AudioProcessor(target_sample_rate=audio_vae.sample_rate,
                                     mel_bins=audio_vae.mel_bins,
                                     mel_hop_length=audio_vae.mel_hop_length,
                                     n_fft=audio_vae.n_fft).to(dev)

    def audio_blob(waveform: torch.Tensor, sample_rate: int) -> dict:
        with torch.inference_mode():
            enc = pv._encode_audio(audio_vae, audio_processor,  # noqa: SLF001
                                   Audio(waveform=waveform, sampling_rate=int(sample_rate)))
        return {"latents": enc["latents"].cpu().contiguous(),
                "num_time_steps": enc["num_time_steps"], "frequency_bins": enc["frequency_bins"],
                "duration": enc["duration"]}

    for i in tqdm(range(len(dataset)), desc="latents"):
        item = dataset[i]
        seg = Path(item["main_media_relative_path"]).parent.name
        meta = item["video_metadata"]
        with torch.inference_mode():
            enc = pv._encode_video(vae=vae, video=item["video"].unsqueeze(0),  # noqa: SLF001
                                   use_tiling=False, scale_factors=scale_factors)
        torch.save({"latents": enc["latents"][0].cpu().contiguous(), "num_frames": enc["num_frames"],
                    "height": enc["height"], "width": enc["width"], "fps": float(meta["fps"])},
                   out / "latents" / f"{seg}.pt")
        if "audio" not in item:
            raise SystemExit(f"{seg}: clip_mix.mp4 has no audio track")
        torch.save(audio_blob(item["audio"]["waveform"], item["audio"]["sample_rate"]),
                   out / "audio_latents_mix" / f"{seg}.pt")
        duration = meta["num_frames"] / meta["fps"]
        for _, mp4, d in AUDIO_TRACKS[1:]:
            a = pv.MediaDataset._extract_audio(work / "media" / seg / mp4, duration)  # noqa: SLF001
            if a is None:
                raise SystemExit(f"{seg}: {mp4} has no audio track")
            torch.save(audio_blob(a["waveform"], a["sample_rate"]), out / d / f"{seg}.pt")
        steps = {torch.load(out / d / f"{seg}.pt", weights_only=False)["num_time_steps"]
                 for d in LATENT_DIRS[1:]}
        if len(steps) != 1:
            raise SystemExit(f"{seg}: audio latent lengths differ across mix/stems {steps}")
    del vae, audio_vae


# ---------------------------------------------------------------------------------------------
# Stage: text
# ---------------------------------------------------------------------------------------------
def text_key(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:40]


def encode_text(rows: list[dict], work: Path, models: dict, device: str) -> None:
    from ltx_trainer.model_loader import (embedding_weight_paths,  # noqa: PLC0415
                                          load_embeddings_processor, load_text_encoder)
    cache = work / "text"
    cache.mkdir(parents=True, exist_ok=True)
    prompts = sorted({v["prompt"] for r in rows for v in caption_plan(r).values()})
    todo = [t for t in prompts if not (cache / f"{text_key(t)}.pt").is_file()]
    print(f"[precompute] {len(prompts)} distinct caption strings, {len(todo)} to encode", flush=True)
    if not todo:
        return
    dev = torch.device(device)
    text_encoder = load_text_encoder(models["text_encoder"], device=dev, dtype=torch.bfloat16,
                                     load_in_8bit=False)
    processor = load_embeddings_processor(
        embedding_weight_paths(models["transformer"], models["text_encoder"]),
        gemma_model_path=models["text_encoder"], device=dev, dtype=torch.bfloat16)
    for prompt in tqdm(todo, desc="text"):
        # Exactly upstream process_captions.py: encode one prompt, then the feature extractor with
        # left padding. The connector runs at training time (train.py).
        with torch.inference_mode():
            hidden, mask = text_encoder.encode([prompt])[0]
            video_feats, audio_feats = processor.feature_extractor(hidden, mask, "left")
        if audio_feats is None:
            raise SystemExit("the feature extractor returned no audio features")
        torch.save({"video_prompt_embeds": video_feats[0].cpu().contiguous(),
                    "audio_prompt_embeds": audio_feats[0].cpu().contiguous(),
                    "prompt_attention_mask": mask[0].cpu().contiguous(), "prompt": prompt},
                   cache / f"{text_key(prompt)}.pt")
    del text_encoder, processor


# ---------------------------------------------------------------------------------------------
# Stage: assemble
# ---------------------------------------------------------------------------------------------
def condition_blob(entry: dict, feats: dict, scene_feats: dict, semantic_mask: str) -> dict:
    """One condition blob, in the layout train.py and the strategy read."""
    if entry["slot"] == "scene":
        return {"video_prompt_embeds": feats["video_prompt_embeds"],
                "prompt_attention_mask": feats["prompt_attention_mask"],
                "audio_prompt_embeds": feats["audio_prompt_embeds"], "prompt": entry["prompt"]}
    mask = feats["prompt_attention_mask"]
    if entry["slot"] in ("stem0", "stem1") and entry["register"] == "semantic" \
            and semantic_mask == "scene":
        mask = scene_feats["prompt_attention_mask"]
    return {"audio_prompt_embeds": feats["audio_prompt_embeds"], "audio_prompt_attention_mask": mask,
            "prompt": entry["prompt"], "is_padding": False}


def assemble(rows: list[dict], work: Path, out: Path, semantic_mask: str, overwrite: bool) -> None:
    for d in CONDITION_DIRS:
        (out / d).mkdir(parents=True, exist_ok=True)
    first: dict[tuple, Path] = {}       # blob identity -> first file holding it (for hardlinks)
    loaded: dict[str, dict] = {}

    def feats_of(prompt: str) -> dict:
        k = text_key(prompt)
        if k not in loaded:
            p = work / "text" / f"{k}.pt"
            if not p.is_file():
                raise SystemExit(f"no text features for {prompt[:60]!r}: run the text stage")
            loaded[k] = torch.load(p, map_location="cpu", weights_only=False)
            if loaded[k]["prompt"] != prompt:
                raise SystemExit(f"text cache collision for {prompt[:60]!r}")
            if len(loaded) > 64:
                loaded.pop(next(iter(loaded)))
        return loaded[k]

    for r in tqdm(rows, desc="assemble"):
        seg = r["segment"]
        plan = caption_plan(r)
        for d, entry in plan.items():
            dst = out / d / f"{seg}.pt"
            if dst.exists() and not overwrite:
                continue
            sfx = next(s for s in ("_pos", "_short", "") if d.endswith(s))
            scene_prompt = plan[f"conditions{sfx}"]["prompt"]
            layout = "scene" if entry["slot"] == "scene" else "audio"
            scene_masked = entry["slot"] in ("stem0", "stem1") and entry["register"] == "semantic" \
                and semantic_mask == "scene"
            ident = (layout, entry["prompt"], scene_prompt if scene_masked else None)
            if dst.exists():
                dst.unlink()
            if ident in first:
                os.link(first[ident], dst)
                continue
            blob = condition_blob(entry, feats_of(entry["prompt"]), feats_of(scene_prompt),
                                  semantic_mask)
            torch.save(blob, dst)
            first[ident] = dst


# ---------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------
def verify(rows: list[dict], out: Path) -> None:
    segs = {r["segment"] for r in rows}
    short = {d: len(segs - {p.stem for p in (out / d).glob("*.pt")}) for d in ALL_DIRS
             if (out / d).is_dir()}
    absent = [d for d in ALL_DIRS if not (out / d).is_dir()]
    incomplete = {d: n for d, n in short.items() if n}
    if absent or incomplete:
        print(f"[precompute] not complete yet: missing dirs {absent}, segments missing per dir "
              f"{incomplete}", flush=True)
        return
    lat = torch.load(out / "latents" / f"{rows[0]['segment']}.pt", weights_only=False)
    aud = torch.load(out / "audio_latents_mix" / f"{rows[0]['segment']}.pt", weights_only=False)
    print(f"[precompute] complete: {len(segs)} segments in all {len(ALL_DIRS)} directories; video "
          f"latent {tuple(lat['latents'].shape)}, audio latent {tuple(aud['latents'].shape)}",
          flush=True)


def main() -> None:
    a = parse_args()
    torch.set_num_threads(a.threads)
    rows = load_rows(a.manifest, a.segments, a.limit)
    print(f"[precompute] {len(rows)} segments from {a.manifest.name}; stages {a.stages}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    a.work.mkdir(parents=True, exist_ok=True)
    md = a.models_dir
    models = {"transformer": str(md / "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors"),
              "text_encoder": str(md / "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"),
              "video_vae": str(md / "vae/ltx-2.5-video-vae-bf16.safetensors"),
              "audio_vae": str(md / "vae/ltx-2.5-audio-vae-bf16.safetensors")}
    if {"latents", "text"} & set(a.stages):
        missing = [p for p in models.values() if not Path(p).is_file()]
        if missing:
            raise SystemExit(f"weights not found: {missing} (download_weights.sh, --models-dir)")

    if "stage" in a.stages:
        rows = stage_media(rows, a.shards, a.media_dir, a.work, a.allow_missing_media, a.overwrite)
    elif a.allow_missing_media:
        rows = [r for r in rows if (a.work / "media" / r["segment"] / "clip_mix.mp4").is_file()]
    if "meta" in a.stages:
        write_meta(rows, a.out, a.overwrite)
    if "latents" in a.stages:
        encode_latents(rows, a.work, a.out, models, a.ltx_dir, a.device, a.overwrite)
    if "text" in a.stages:
        encode_text(rows, a.work, models, a.device)
    if "assemble" in a.stages:
        assemble(rows, a.work, a.out, a.semantic_stem_mask, a.overwrite)
    verify(rows, a.out)


if __name__ == "__main__":
    main()
