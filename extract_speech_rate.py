import argparse
import json
import re
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parent
WHISPER = ROOT / "tools/whisper.cpp"
CLI = WHISPER / "build/bin/whisper-cli"
MODEL = WHISPER / "models/ggml-tiny.en.bin"

OUTPUT = ROOT / "results/final_v1"
CACHE = OUTPUT / "speech"
VERSION = "1.0"


def extract_speech_rate(video):
    started = time.perf_counter()

    with tempfile.TemporaryDirectory() as folder:
        audio = Path(folder) / "audio.wav"
        transcript_path = Path(folder) / "transcript"

        subprocess.run([
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-nostdin",
            "-y",
            "-i", str(video),
            "-map", "0:a:0",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            str(audio),
        ], check=True)

        with wave.open(str(audio), "rb") as wav:
            duration = (
                wav.getnframes() / wav.getframerate()
            )

        if not 59 <= duration <= 61:
            raise ValueError(
                f"Unexpected audio duration: {duration}"
            )

        process = subprocess.run([
            str(CLI),
            "-m", str(MODEL),
            "-f", str(audio),
            "-t", "2",
            "-l", "en",
            "-ng",
            "-otxt",
            "-of", str(transcript_path),
        ], capture_output=True, text=True)

        if process.returncode:
            raise RuntimeError(process.stderr)

        transcript = transcript_path.with_suffix(
            ".txt"
        ).read_text(encoding="utf-8").strip()

    # Remove annotations such as [Music] or (Laughter).
    cleaned = re.sub(
        r"\[[^\]]*\]|\([^)]*\)", " ", transcript
    )

    # Count contractions as single words.
    words = re.findall(
        r"\b\w+(?:['’]\w+)*\b", cleaned
    )

    return {
        "speech_extractor_version": VERSION,
        "whisper_version": "1.7.6",
        "whisper_model": "tiny.en",
        "audio_duration_seconds": duration,
        "recognized_word_count": len(words),
        "words_per_minute": len(words) * 60 / duration,
        "transcript": transcript,
        "processing_seconds": (
            time.perf_counter() - started
        ),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit", type=int,
        help="Process only this many development clips"
    )

    args = parser.parse_args()

    for path in [CLI, MODEL]:
        if not path.is_file():
            raise FileNotFoundError(path)

    manifest = json.loads(
        (ROOT / "data/final_v1/manifest.json").read_text()
    )

    clips = manifest["clips"]

    if len(clips) != 100:
        raise ValueError("Expected 100 clips")

    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("Limit must be positive")

        clips = [
            c for c in clips
            if c["dataset_split"] == "development"
        ][:args.limit]

    CACHE.mkdir(parents=True, exist_ok=True)

    rows = []

    for index, clip in enumerate(clips, start=1):
        clip_id = clip["clip_id"]
        video = ROOT / clip["clip_path"]
        saved = CACHE / f"{clip_id}.json"

        print(
            f"\n[{index}/{len(clips)}] "
            f"{clip_id} | {clip['series']}",
            flush=True,
        )

        metadata = {
            "source_size": video.stat().st_size,
            "source_mtime_ns": video.stat().st_mtime_ns,
        }

        report = None

        if saved.exists():
            candidate = json.loads(saved.read_text())

            if (
                candidate.get("speech_extractor_version")
                    == VERSION
                and all(
                    candidate.get(k) == v
                    for k, v in metadata.items()
                )
            ):
                report = candidate
                print("Using saved transcription")

        if report is None:
            report = extract_speech_rate(video)

            report.update(metadata)

            temporary = saved.with_suffix(".tmp")

            temporary.write_text(
                json.dumps(
                    report, indent=2, allow_nan=False
                ) + "\n"
            )

            temporary.replace(saved)

        print(
            f"Recognized words: "
            f"{report['recognized_word_count']}"
        )

        print(
            f"Words per minute: "
            f"{report['words_per_minute']:.2f}"
        )

        print(
            f"Processing time: "
            f"{report['processing_seconds']:.2f}s"
        )

        if args.limit is not None:
            print("Transcript:", report["transcript"])

        rows.append({
            "clip_id": clip_id,
            "words_per_minute": report["words_per_minute"],
            "recognized_word_count":
                report["recognized_word_count"],
        })

    speech = pd.DataFrame(rows)

    if not np.isfinite(speech["words_per_minute"]).all():
        raise ValueError("Invalid speech-rate values")

    if args.limit is not None:
        print("\nSpeech-rate test complete.")
        return

    features = pd.read_csv(
        OUTPUT / "feature_dataset.csv"
    )

    if set(features["clip_id"]) != set(speech["clip_id"]):
        raise ValueError("Clip IDs do not match")

    merged = features.merge(
        speech[["clip_id", "words_per_minute"]],
        on="clip_id",
        validate="one_to_one",
    )

    if len(merged) != 100 or merged.isna().any().any():
        raise ValueError("Incomplete merged dataset")

    speech.to_csv(
        OUTPUT / "speech_features.csv", index=False
    )

    destination = OUTPUT / "feature_dataset_7.csv"

    merged.to_csv(destination, index=False)

    print("\nSPEECH EXTRACTION COMPLETE")
    print("Clips:", len(merged))
    print("Features: 7")

    print("\nSpeech-rate statistics:")
    print(merged["words_per_minute"].describe())

    print(f"\nSaved {destination}")


if __name__ == "__main__":
    main()
