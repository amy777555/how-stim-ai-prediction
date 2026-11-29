import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

import joblib
import numpy as np

from analyze_clip_final import extract_features
from extract_speech_rate import extract_speech_rate
from train_final import ALL_FEATURES, LABELS


ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT / "results/final_v1/final_model.joblib"
)


def measure_segment(video, start=0):
    video = Path(video)

    if not video.is_file():
        raise FileNotFoundError(video)

    if not math.isfinite(start) or start < 0:
        raise ValueError("Invalid segment start time")

    with tempfile.TemporaryDirectory() as folder:
        segment = Path(folder) / "segment.mp4"

        subprocess.run([
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-nostdin",
            "-y",
            "-ss", str(start),
            "-i", str(video),
            "-t", "60",
            "-map", "0:v:0",
            "-map", "0:a:0",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-movflags", "+faststart",
            str(segment),
        ], check=True, capture_output=True)

        audiovisual = extract_features(segment)

        measurements = audiovisual["measurements"]

        for key in [
            "video_duration_seconds",
            "audio_duration_seconds",
        ]:
            if not 59 <= measurements[key] <= 61:
                raise ValueError(
                    "Select a segment with at least "
                    "60 seconds of video and audio."
                )

        speech = extract_speech_rate(segment)

        measurements["words_per_minute"] = (
            speech["words_per_minute"]
        )

    features = {
        name: float(measurements[name])
        for name in ALL_FEATURES
    }

    if not np.isfinite(
        list(features.values())
    ).all():
        raise ValueError("Invalid feature measurements")

    return {
        "segment_start_seconds": start,
        "segment_duration_seconds":
            measurements["video_duration_seconds"],
        "features": features,
    }


def classify_measurements(
    result, model_path=MODEL_PATH
):
    model_path = Path(model_path)

    if not model_path.is_file():
        raise FileNotFoundError(
            "Final trained model is not available yet."
        )

    bundle = joblib.load(model_path)

    if bundle.get("synthetic") is not False:
        raise ValueError(
            "Synthetic models cannot be used "
            "for final predictions."
        )

    if bundle.get("extractor_version") != "0.2":
        raise ValueError("Extractor version mismatch")

    if bundle.get("speech_extractor_version") != "1.0":
        raise ValueError("Speech extractor version mismatch")

    model = bundle["model"]
    order = bundle["feature_order"]

    if not set(order).issubset(ALL_FEATURES):
        raise ValueError("Unknown model features")

    vector = np.array([
        result["features"][name]
        for name in order
    ]).reshape(1, -1)

    label = str(model.predict(vector)[0])

    if label not in LABELS:
        raise ValueError("Unexpected predicted label")

    probabilities = model.predict_proba(vector)[0]

    probability_map = {
        str(name): float(probability)
        for name, probability
        in zip(model.classes_, probabilities)
    }

    return {
        **result,
        "prediction": label,
        "probabilities": probability_map,
        "model_name": bundle["model_name"],
        "model_features": order,
        "model_training_clips":
            bundle["training_clips"],
        "model_training_groups":
            bundle["training_groups"],
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("video", type=Path)

    parser.add_argument(
        "--start", type=float, default=0
    )

    parser.add_argument(
        "--features-only", action="store_true"
    )

    args = parser.parse_args()

    print("Extracting audiovisual features...")

    result = measure_segment(
        args.video, args.start
    )

    if not args.features_only:
        result = classify_measurements(result)

    print(json.dumps(
        result, indent=2, allow_nan=False
    ))


if __name__ == "__main__":
    main()
