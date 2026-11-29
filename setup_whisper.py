import subprocess
from pathlib import Path
from threading import Lock


ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / "tools"
WHISPER = TOOLS / "whisper.cpp"

CLI = WHISPER / "build/bin/whisper-cli"
MODEL = WHISPER / "models/ggml-tiny.en.bin"

LOCK = Lock()


def ensure_whisper():

    with LOCK:

        if CLI.is_file() and MODEL.is_file():
            return

        TOOLS.mkdir(parents=True, exist_ok=True)

        if not WHISPER.exists():

            subprocess.run([
                "git", "clone",
                "--depth", "1",
                "--branch", "v1.7.6",
                "https://github.com/ggml-org/whisper.cpp.git",
                str(WHISPER),
            ], check=True)

        if not CLI.is_file():

            subprocess.run([
                "cmake",
                "-S", str(WHISPER),
                "-B", str(WHISPER / "build"),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DGGML_METAL=OFF",
                "-DGGML_ACCELERATE=OFF",
                "-DGGML_BLAS=OFF",
                "-DGGML_NATIVE=OFF",
            ], check=True)

            subprocess.run([
                "cmake",
                "--build", str(WHISPER / "build"),
                "--config", "Release",
                "-j", "1",
            ], check=True)

        if not MODEL.is_file():

            subprocess.run([
                "bash",
                "models/download-ggml-model.sh",
                "tiny.en",
            ], cwd=WHISPER, check=True)

        if not CLI.is_file() or not MODEL.is_file():
            raise RuntimeError(
                "Whisper installation incomplete."
            )


if __name__ == "__main__":
    ensure_whisper()
    print("Whisper is ready.")
