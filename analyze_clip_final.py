import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from analyze_clip import visual_features, audio_features


EXTRACTOR_VERSION = "0.2"

ORIGINAL_FEATURES = [
    "cuts_per_minute",
    "mean_visual_change",
    "audio_level_std_db",
    "quiet_audio_proportion",
]

VISUAL_FEATURES = [
    "cuts_per_minute",
    "mean_visual_change",
]

AUDIO_FEATURES = [
    "audio_level_std_db",
    "quiet_audio_proportion",
    "mean_audio_level_dbfs",
    "audio_onsets_per_minute",
]

FEATURES = VISUAL_FEATURES + AUDIO_FEATURES


def audio_onset_features(path):
    executable = shutil.which("ffmpeg")

    if not executable:
        import imageio_ffmpeg
        executable = imageio_ffmpeg.get_ffmpeg_exe()

    sample_rate = 16000

    result = subprocess.run(
        [
            executable, "-v", "error",
            "-i", str(path),
            "-map", "0:a:0",
            "-ac", "1",
            "-ar", str(sample_rate),
            "-f", "f32le", "pipe:1",
        ],
        capture_output=True,
        check=True,
    )

    samples = np.frombuffer(
        result.stdout, dtype="<f4"
    ).astype(np.float64)

    frame_size = 512
    hop_size = 160

    if len(samples) < frame_size + hop_size:
        raise ValueError("Insufficient audio for onset detection")

    frames = np.lib.stride_tricks.sliding_window_view(
        samples, frame_size
    )[::hop_size]

    window = np.hanning(frame_size)

    spectrum = np.abs(
        np.fft.rfft(frames * window, axis=1)
    ) / window.sum()

    spectrum = np.log1p(100 * spectrum)

    flux = np.maximum(
        np.diff(spectrum, axis=0), 0
    ).mean(axis=1)

    median = np.median(flux)
    mad = np.median(np.abs(flux - median))

    threshold = max(
        0.001,
        float(median + 3 * mad)
    )

    peaks, _ = find_peaks(
        flux,
        height=threshold,
        prominence=0.001,
        distance=10,
    )

    duration = len(samples) / sample_rate

    return {
        "detected_audio_onset_count": int(len(peaks)),
        "audio_onsets_per_minute":
            float(len(peaks) * 60 / duration),
        "audio_onset_threshold": threshold,
    }


def extract_features(path):
    visual = visual_features(path)
    audio = audio_features(path)
    onsets = audio_onset_features(path)

    measurements = {
        **visual,
        **audio,
        **onsets,
    }

    vector = [
        measurements[name] for name in FEATURES
    ]

    if not np.isfinite(vector).all():
        raise ValueError("Non-finite feature values")

    return {
        "clip": Path(path).name,
        "extractor_version": EXTRACTOR_VERSION,
        "feature_order": FEATURES,
        "feature_vector": vector,
        "measurements": measurements,
        "onset_settings": {
            "sample_rate": 16000,
            "frame_size": 512,
            "hop_size": 160,
            "window": "Hann",
            "method": "Positive spectral flux",
            "threshold": "Median + 3 MAD, floor 0.001",
            "minimum_peak_distance_seconds": 0.1,
            "minimum_prominence": 0.001,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = extract_features(args.video)

    output = args.output or (
        Path("results/final_v1/features")
        / f"{args.video.stem}.json"
    )

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    output.write_text(
        json.dumps(
            report, indent=2, allow_nan=False
        ) + "\n"
    )

    for name, value in zip(
        FEATURES, report["feature_vector"]
    ):
        print(f"{name}: {value:.6f}")

    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
