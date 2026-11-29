import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np


def visual_features(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError("Video has no usable frame-rate metadata")
    # Decode sequentially and analyze approximately five frames per second.
    stride = max(1, round(fps / 5))
    previous_gray = previous_hist = None
    differences, cut_times = [], []
    decoded = sampled = 0
    last_cut = -math.inf
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index = decoded
            decoded += 1
            if frame_index % stride:
                continue
            frame = cv2.resize(frame, (320, 180))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
            hist /= max(float(hist.sum()), 1.0)
            if previous_gray is not None:
                differences.append(float(np.mean(np.abs(gray - previous_gray))) / 255)
                distance = cv2.compareHist(previous_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
                timestamp = frame_index / fps
                if distance > 0.5 and timestamp - last_cut >= 0.4:
                    cut_times.append(timestamp)
                    last_cut = timestamp
            previous_gray, previous_hist = gray, hist
            sampled += 1
    finally:
        capture.release()
    if decoded < 2 or not differences:
        raise ValueError("Too few decoded frames to calculate visual features")
    duration = decoded / fps
    return {
        "video_duration_seconds": duration,
        "decoded_frames": decoded,
        "sampled_frames": sampled,
        "effective_visual_sample_fps": fps / stride,
        "detected_cut_count": len(cut_times),
        "cuts_per_minute": len(cut_times) * 60 / duration,
        "mean_visual_change": float(np.mean(differences)),
        "candidate_cut_timestamps_seconds": cut_times,
    }


def audio_features(path):
    executable = shutil.which("ffmpeg")
    if not executable:
        import imageio_ffmpeg
        executable = imageio_ffmpeg.get_ffmpeg_exe()
    result = subprocess.run(
        [executable, "-v", "error", "-i", str(path), "-map", "0:a:0",
         "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
        capture_output=True, check=False,
    )
    if result.returncode:
        raise ValueError("Audio extraction failed: " + result.stderr.decode(errors="replace"))
    samples = np.frombuffer(result.stdout, dtype="<f4")
    window_size = 1600  # 100 milliseconds at 16 kHz
    windows = len(samples) // window_size
    if windows < 1:
        raise ValueError("Clip has less than 100 ms of usable audio")
    # Ignore the final incomplete window consistently.
    framed = samples[:windows * window_size].reshape(windows, window_size).astype(np.float64)
    rms = np.sqrt(np.mean(framed ** 2, axis=1))
    dbfs = 20 * np.log10(np.maximum(rms, 1e-4))  # Floor: -80 dBFS
    return {
        "audio_duration_seconds": len(samples) / 16000,
        "audio_window_count": windows,
        "audio_level_std_db": float(np.std(dbfs)),
        "quiet_audio_proportion": float(np.mean(dbfs < -40)),
        "mean_audio_level_dbfs": float(np.mean(dbfs)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"File not found: {args.video}")
    print("Measuring video frames...", flush=True)
    visual = visual_features(args.video)
    print("Measuring audio windows...", flush=True)
    audio = audio_features(args.video)
    names = ["cuts_per_minute", "mean_visual_change", "audio_level_std_db", "quiet_audio_proportion"]
    measurements = {**visual, **audio}
    report = {
        "clip": args.video.name,
        "extractor_version": "0.1",
        "measurements": measurements,
        "feature_order": names,
        "feature_vector": [measurements[name] for name in names],
        "settings": {
            "target_visual_sample_fps": 5,
            "resize_width": 320, "resize_height": 180,
            "cut_histogram": "HSV hue/saturation/value, 8x8x8 bins, L1 normalized",
            "cut_bhattacharyya_threshold": 0.5,
            "minimum_cut_gap_seconds": 0.4,
            "audio_sample_rate": 16000, "audio_channels": 1,
            "audio_window_seconds": 0.1,
            "audio_dbfs_floor": -80, "quiet_threshold_dbfs": -40,
        },
        "limitations": [
            "Cut detection is approximate and its threshold is not validated.",
            "Visual change includes motion, edits, lighting changes, and compression effects.",
            "Audio level is digital signal level, not calibrated perceived loudness.",
            "No intensity classifier has been trained by this script.",
        ],
    }
    output = args.output or Path("results") / (args.video.stem + "_features.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Saved measurements to {output}")


if __name__ == "__main__":
    main()
