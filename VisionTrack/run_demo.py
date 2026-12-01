"""Run from any directory: python run_demo.py --video path/to/video.mp4."""

import argparse
from pathlib import Path
from src.pipeline import run_pipeline
from src.video import ROOT, SAMPLE, prepare_sample


def main():
    parser = argparse.ArgumentParser(description="VisionTrack: custom filtering + sparse optical flow")
    parser.add_argument("--video", type=Path, default=SAMPLE)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--max-frames", type=int, default=None, help="Default: whole input video")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--prepare-sample", type=Path, metavar="SOURCE", help="Extract a 150-frame sample, then run it")
    args = parser.parse_args()
    if args.prepare_sample is not None:
        metadata = prepare_sample(args.prepare_sample, SAMPLE)
        print(f"Prepared {metadata['frames']} frames from {metadata['source']}")
    summary = run_pipeline(args.video, args.output, args.max_frames, args.width)
    print(f"Processed {summary['frames_processed']} frames")
    print(f"Mean processing time: {summary['mean_processing_ms']:.2f} ms/frame")
    retention = summary['weighted_retention']
    print(f"Track retention: {retention:.1%}" if retention is not None else "Track retention: N/A (no trackable features)")
    print(f"Numerical comparisons passed: {sum(r['passed'] for r in summary['numerical_comparisons'])}/{len(summary['numerical_comparisons'])}")
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
