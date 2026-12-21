#!/usr/bin/env python
"""Write a copy of CelebV-HQ's celebvhq_info.json that keeps only the clips SepGen uses, so the
official download_and_process.py fetches and cuts only those.

    python scripts/celebvhq_subset_info.py \
        --info CelebV-HQ/celebvhq_info.json \
        --clips data/SepGen-Dataset/celebvhq_clips_needed.txt \
        --out CelebV-HQ/celebvhq_info.sepgen.json
"""
import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--info", type=Path, required=True, help="celebvhq_info.json of the official repository")
    ap.add_argument("--clips", type=Path, required=True, help="celebvhq_clips_needed.txt of SepGen-Dataset")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    info = json.loads(a.info.read_text())
    want = [c.strip() for c in a.clips.read_text().splitlines() if c.strip()]
    missing = [c for c in want if c not in info["clips"]]
    if missing:
        raise SystemExit(f"{len(missing)} clip ids are not in {a.info}: {missing[:5]}")
    info["clips"] = {c: info["clips"][c] for c in want}
    a.out.write_text(json.dumps(info))
    n_videos = len({v["ytb_id"] for v in info["clips"].values()})
    print(f"wrote {len(want)} clips from {n_videos} YouTube videos to {a.out}")


if __name__ == "__main__":
    main()
