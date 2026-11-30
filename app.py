import sys
import tempfile
from pathlib import Path

import streamlit as st
import pandas as pd


ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))

from predict_final import (
    measure_segment,
    classify_measurements,
    MODEL_PATH,
)


from setup_whisper import ensure_whisper

st.set_page_config(
    page_title="How-Stim-AI",
    layout="centered",
)

st.title("How-Stim-AI")

st.subheader(
    "Audiovisual Sensory Intensity Analyzer"
)

st.write(
    "Analyze the measurable audiovisual "
    "characteristics of children's video content."
)

model_ready = MODEL_PATH.is_file()

if not model_ready:
    st.info(
        "Feature analysis is available. "
        "Classification will become available "
        "after final model training."
    )

st.divider()

uploaded = st.file_uploader(
    "Upload a video",
    type=["mp4", "mov", "mkv", "webm"],
)

start = st.number_input(
    "Segment start time (seconds)",
    min_value=0.0,
    value=0.0,
    step=1.0,
)

st.caption(
    "The application analyzes a single "
    "60-second segment beginning at this time."
)

if uploaded is not None:
    st.video(uploaded)

if st.button(
    "Analyze video",
    type="primary",
    disabled=uploaded is None,
    use_container_width=True,
):
    st.session_state.pop("analysis", None)

    try:
        with st.spinner(
            "Extracting visual, audio, "
            "and speech characteristics..."
        ):
            with tempfile.TemporaryDirectory() as folder:

                suffix = Path(uploaded.name).suffix

                video = (
                    Path(folder) / f"input{suffix}"
                )

                video.write_bytes(
                    uploaded.getbuffer()
                )

                ensure_whisper()

                result = measure_segment(
                    video, start
                )

                if model_ready:
                    result = classify_measurements(
                        result
                    )

                result["filename"] = uploaded.name

                st.session_state["analysis"] = result

    except Exception as error:
        st.error(f"Analysis failed: {error}")

result = st.session_state.get("analysis")

if result is not None:

    st.divider()

    st.header("Analysis results")

    st.caption(
        f"{result['filename']} | "
        f"Start: {result['segment_start_seconds']:g}s | "
        f"Duration: "
        f"{result['segment_duration_seconds']:.2f}s"
    )

    if "prediction" in result:

        st.subheader("Predicted sensory intensity")
        st.caption(
            "Classification is based on the two visual "
            "features selected through grouped cross-validation."
        )

        label = result["prediction"]

        if label == "low":
            st.info("LOW INTENSITY")

        elif label == "medium":
            st.info("MEDIUM INTENSITY")

        else:
            st.info("HIGH INTENSITY")

        st.subheader("Classification probabilities")

        for label in ["low", "medium", "high"]:

            probability = result[
                "probabilities"
            ].get(label, 0.0)

            st.progress(
                probability,
                text=(
                    f"{label.capitalize()}: "
                    f"{probability:.1%}"
                ),
            )

        st.caption(
            "Model-estimated probabilities; "
            "not independently calibrated."
        )

        with st.expander("Model information"):

            st.write(
                "Selected model:",
                "Multinomial Logistic Regression (Visual Only)",
            )

            st.write(
                "Training clips:",
                result["model_training_clips"],
            )

            st.write(
                "Training groups:",
                result["model_training_groups"],
            )

            st.write("Features used by classifier:")

            for feature in result["model_features"]:
                st.write({
                    "cuts_per_minute": "Shot transitions per minute",
                    "mean_visual_change": "Mean visual change",
                }.get(feature, feature))

    else:
        st.info(
            "Measurements only. "
            "No classification has been generated."
        )

    f = result["features"]

    st.subheader("Visual characteristics")

    first, second = st.columns(2)

    first.metric(
        "Shot transitions/min",
        f"{f['cuts_per_minute']:.2f}",
    )

    second.metric(
        "Mean visual change",
        f"{f['mean_visual_change']:.4f}",
    )

    st.subheader("Audio characteristics")
    st.caption(
        "These measurements are provided for descriptive "
        "analysis and are not used by the selected classifier."
    )

    first, second = st.columns(2)

    first.metric(
        "Audio level variation",
        f"{f['audio_level_std_db']:.2f} dB",
    )

    second.metric(
        "Quiet audio",
        f"{f['quiet_audio_proportion']:.1%}",
    )

    first.metric(
        "Mean audio level",
        f"{f['mean_audio_level_dbfs']:.2f} dBFS",
    )

    second.metric(
        "Audio onsets/min",
        f"{f['audio_onsets_per_minute']:.2f}",
    )

    st.metric(
        "Estimated words/min",
        f"{f['words_per_minute']:.2f}",
    )

    with st.expander("Feature explanations"):

        explanations = [
            (
                "Visual pacing",
                "Estimated frequency of shot transitions."
            ),
            (
                "Visual activity",
                "Mean grayscale differences between "
                "consecutively sampled frames."
            ),
            (
                "Audio variation",
                "Standard deviation of digital "
                "audio levels."
            ),
            (
                "Quiet audio",
                "Proportion of 100 ms audio windows "
                "below -40 dBFS."
            ),
            (
                "Mean audio level",
                "Average window-level digital "
                "audio measurements."
            ),
            (
                "Audio onsets",
                "Estimated frequency of changes "
                "in the audio spectrum."
            ),
            (
                "Speech rate",
                "Recognized words per minute "
                "estimated using Whisper."
            ),
        ]

        st.table(pd.DataFrame(
            explanations,
            columns=["Characteristic", "Description"],
        ))

st.divider()

st.caption(
    "Academic research prototype. "
    "Sensory intensity predictions describe "
    "audiovisual characteristics and do not "
    "establish developmental appropriateness, "
    "educational quality, or potential harm."
)
