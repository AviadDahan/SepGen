# Training data format

`train.py` reads a precomputed dataset: one `.pt` file per training segment in each of the
directories below, all under `data.preprocessed_data_root`. A segment is used only if it is
present in every directory. The paper's set has 4,843 two-source segments of 113 frames at 25 fps,
encoded at 768×512. They come from four families:
- CelebV-HQ talking-head pairs;
- URMP two-instrument recordings;
- generated two-source clips;
- VGGSound / MUSIC-21 composites.

Each audio-mix is the sum of its two sources. Its manifests (captions in every register, source boxes,
and where each source comes from) are at
[AviadDahan/SepGen-Dataset](https://huggingface.co/datasets/AviadDahan/SepGen-Dataset), together with
the video, audio-mix and both stems of every segment without CelebV-HQ footage. The CelebV-HQ
agreement does not allow redistribution, so the media of the 2,058 segments with CelebV-HQ footage
is not included. The dataset holds every other source these segments need, the generated clips and
URMP player panels among them. Download CelebV-HQ from its
[official repository](https://github.com/CelebV-HQ/CelebV-HQ) and rebuild these segments with
`scripts/build_celebvhq_segments.py` (see [Preparing the training data](#preparing-the-training-data)).

Latents are produced by the LTX-2.5 encoders, and text features by the LTX-2.5 text encoder
(Gemma-4) before the embeddings connector. Of the upstream `ltx_trainer` preprocessing scripts,
`process_videos.py` writes the `latents` and audio-latent formats and `process_captions.py` writes
the `conditions` format. `scripts/precompute.py` uses the same encoders to write every directory
below, including the per-source audio latents, all three caption registers, `register_avail` and
`stem_boxes`.

## Preparing the training data

Four steps turn the public release into the root that `train.py` reads. Run them from the
repository root after `bash setup.sh`, `source activate.sh` and `bash download_weights.sh`.
Steps 1 to 3 run on CPU. Step 4 encodes on one GPU, in about 3 GPU-hours for the full set, and
writes about 210 GB.

**1. Download the dataset.** The manifests, the released media shards and the list of CelebV-HQ
clips:
```bash
hf download AviadDahan/SepGen-Dataset --repo-type dataset --local-dir data/SepGen-Dataset
```

**2. Download the CelebV-HQ clips.** Accept the CelebV-HQ agreement first (non-commercial research
use). The official script downloads each source video with `yt-dlp` (and `aria2c`) and cuts each
clip with `ffmpeg`. Its cutting call is commented out, and it walks every clip of CelebV-HQ. The
commands below point it at the 158 clips SepGen uses and turn the cutting on:
```bash
git clone https://github.com/CelebV-HQ/CelebV-HQ.git data/CelebV-HQ
python scripts/celebvhq_subset_info.py --info data/CelebV-HQ/celebvhq_info.json \
    --clips data/SepGen-Dataset/celebvhq_clips_needed.txt \
    --out data/CelebV-HQ/celebvhq_info.sepgen.json
cd data/CelebV-HQ
sed -i "s/^    json_path = 'celebvhq_info.json'/    json_path = 'celebvhq_info.sepgen.json'/; \
        s/^        # process_ffmpeg(/        process_ffmpeg(/" download_and_process.py
pip install yt-dlp opencv-python
python download_and_process.py
cd ../..
```
The clips land in `data/CelebV-HQ/downloaded_celebvhq/processed/<clip_id>.mp4`. Some YouTube videos
may no longer be available. Current `yt-dlp` releases need a JavaScript runtime such as `deno` to
download from YouTube (see the `yt-dlp` wiki), and a video that fails to download is skipped.

**3. Build the CelebV-HQ segments.** This composes the 2,058 training segments and 3 validation
segments with CelebV-HQ footage, with the compositing code of the paper's build, and writes the
same four files per segment as the released shards. Each clip is first brought to 25 fps and
512×512. The `source` fields of each manifest row give the window of the clip, the speech span and
where it goes in the segment, the side of each speaker, the augmentation placement, and for the
generated composites the subject crop and the per-frame panel path. The other panel of a generated
composite comes from the dataset's `media/` folder. A generated clip is read from
`media/generated_clips` (keyed by its `seed`), and a URMP player from `media/urmp` or
`media/urmp_player_cells`.
```bash
python scripts/build_celebvhq_segments.py \
    --manifest data/SepGen-Dataset/train.jsonl data/SepGen-Dataset/validation.jsonl \
    --celebvhq-dir data/CelebV-HQ/downloaded_celebvhq/processed \
    --shards data/SepGen-Dataset/media/urmp/*.tar \
             data/SepGen-Dataset/media/generated_clips/*.tar \
             data/SepGen-Dataset/media/urmp_player_cells/*.tar \
    --out data/celebvhq_segments --workers 8 --allow-missing
```
Add `--check` to list which segments your inputs cover without building anything. With every
CelebV-HQ clip present, all 2,061 segments build. A segment whose CelebV-HQ clip could not be
downloaded is skipped and listed in `data/celebvhq_segments/build_report.json`. Without
`--allow-missing` the script ends with an error when it skipped any segment.

The build runs on CPU in about an hour for the full set.

**4. Encode.** The VAEs and the text encoder write every directory below. Media comes from the
released shards and from the folder of step 3:
```bash
python scripts/precompute.py --manifest data/SepGen-Dataset/train.jsonl \
    --shards data/SepGen-Dataset/media/*/train-*.tar \
    --media-dir data/celebvhq_segments \
    --out data/precomputed_train --allow-missing-media
```
Then train as in the README:
```bash
python train.py configs/train_sep12k.yaml --data-root data/precomputed_train
```
`train.py` uses every segment that is present in all directories. The validation segments are not
needed for training.

## Directories

| Directory | Content per segment |
|---|---|
| `latents` | `{"latents": [128, 15, 16, 24] bf16, "num_frames": 15, "height": 16, "width": 24, "fps": 25.0}`: video latent |
| `audio_latents_mix` | `{"latents": [8, T, 16] f32, "num_time_steps": T, "frequency_bins": 16, "duration": s}`: audio-mix latent (T = 114 for 4.52 s) |
| `audio_latents_stem0`, `audio_latents_stem1` | same format, one per source; mix = stem0 + stem1 in the waveform domain |
| `conditions` | scene caption: `{"video_prompt_embeds": [1024, 4096] bf16, "audio_prompt_embeds": [1024, 2048] bf16, "prompt_attention_mask": [1024] int64, "prompt": str}` |
| `conditions_scene_audio` | scene caption for the audio-mix span: `{"audio_prompt_embeds", "audio_prompt_attention_mask", "prompt", "is_padding"}` |
| `conditions_stem_audio0`, `conditions_stem_audio1` | one caption per source: `{"audio_prompt_embeds", "audio_prompt_attention_mask", "prompt", "is_padding"}` |
| `*_pos`, `*_short` variants of the five caption directories | the positional and short caption registers (below) |
| `register_avail` | `{"avail": [3] f32, "registers": ["", "_pos", "_short"]}`: which registers exist for this segment |
| `stem_boxes` | `{"boxes": [2, 15, 4] f32, "valid": [2] bool, "source": str}`: per source, per latent frame, the source's region as normalized xyxy |

## Caption registers

Each segment carries up to three caption registers. One register is drawn per training sample, with
the probabilities in `joint_stem.register_mix`:
- **semantic** (no suffix): describes the source, e.g. "A flute, playing.";
- **positional** (`_pos`): describes where the source is, e.g. "The instrument on the left, playing.";
- **short** (`_short`): a noun phrase, e.g. "A flute.".

When the positional register is drawn, `stem_boxes` restricts each stem's audio queries in
video-to-audio attention to the video tokens inside its box (`joint_stem.positional_spatial_mask`).
The bias is training-only: no box is given at inference.
