from pathlib import Path
import tempfile
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

YOLO_IMPORT_ERROR = None

try:
    from ultralytics import YOLO
except Exception as exc:
    YOLO = None
    YOLO_IMPORT_ERROR = exc


BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Florodye Cell Detection",
    page_icon=":microscope:",
    layout="wide",
)


def find_model_path() -> Path | None:
    search_roots = [
        BASE_DIR,
        BASE_DIR / "models",
        BASE_DIR / "weights",
        BASE_DIR.parent,
    ]

    for root in search_roots:
        if not root.exists():
            continue

        direct_match = root / "best.pt"
        if direct_match.exists():
            return direct_match

        matches = sorted(root.rglob("best.pt"))
        if matches:
            return matches[0]

    return None


@st.cache_resource(show_spinner=False)
def load_model() -> Any:
    if YOLO is None:
        st.error(
            "Ultralytics could not be imported. Install the dependencies from requirements.txt, then reboot the app."
        )
        if YOLO_IMPORT_ERROR is not None:
            st.code(
                f"{type(YOLO_IMPORT_ERROR).__name__}: {YOLO_IMPORT_ERROR}",
                language="text",
            )
        return None

    model_path = find_model_path()

    if model_path is None:
        st.error("No best.pt file was found. Put best.pt in this deployment folder.")
        return None

    st.caption(f"Model loaded from: {model_path.name}")
    return YOLO(str(model_path))


def detect_cells(model: Any, image_path: str, conf: float):
    if model is None:
        raise RuntimeError("Model is not available")

    results = model(
        image_path,
        conf=conf,
        imgsz=640,
        stream=False,
        verbose=False,
    )

    result = results[0]
    count = len(result.boxes)
    annotated_image = result.plot(labels=False, conf=False)

    return count, annotated_image


def main():
    st.title(":microscope: Florodye Cell Detection")
    st.write(
        "Upload up to **36 images** and detect the total number of cells using the trained YOLO model."
    )

    model = load_model()
    if model is None:
        st.stop()

    uploaded_files = st.file_uploader(
        "Choose up to 36 images",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        accept_multiple_files=True,
    )

    if not uploaded_files:
        st.info("No images selected.")
        st.stop()

    if len(uploaded_files) > 36:
        st.warning("More than 36 images selected. Only the first 36 images will be processed.")

    selected_files = uploaded_files[:36]
    uploaded_count = len(selected_files)
    remaining_count = 36 - uploaded_count

    st.caption(
        f"Uploaded Images: **{uploaded_count}** | Remaining Slots: **{remaining_count}**"
    )

    conf_threshold = st.slider(
        "Detection Confidence Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.25,
        step=0.05,
    )

    show_output_images = st.checkbox(
        "Show detected output images",
        value=True,
        help="Display YOLO annotated images after detection.",
    )

    if st.button("Run Detection", type="primary"):
        with st.spinner("Running cell detection..."):
            total_cells = 0
            per_image_results = []
            temp_files = []

            try:
                for uploaded_file in selected_files:
                    suffix = Path(uploaded_file.name).suffix or ".png"

                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        temp_path = Path(tmp_file.name)

                    temp_files.append(temp_path)

                    count, annotated_image = detect_cells(
                        model,
                        str(temp_path),
                        conf_threshold,
                    )

                    total_cells += count
                    per_image_results.append(
                        {
                            "Image": uploaded_file.name,
                            "Detected Cells": count,
                            "Annotated Image": annotated_image,
                        }
                    )

                st.success(
                    f"Total cells detected across {len(selected_files)} images: **{total_cells}**"
                )

                summary_df = pd.DataFrame(
                    [
                        {
                            "Image": item["Image"],
                            "Detected Cells": item["Detected Cells"],
                        }
                        for item in per_image_results
                    ]
                )

                st.subheader("Detection Summary")
                st.dataframe(summary_df, use_container_width=True)

                if not summary_df.empty:
                    fig, ax = plt.subplots(figsize=(10, 4))
                    ax.bar(summary_df["Image"], summary_df["Detected Cells"])
                    ax.set_title("Detected Cells per Image")
                    ax.set_xlabel("Image")
                    ax.set_ylabel("Cell Count")
                    plt.xticks(rotation=45, ha="right")
                    plt.tight_layout()
                    st.pyplot(fig)

                st.subheader("Per Image Results")
                for item in per_image_results:
                    st.write(f"**{item['Image']}**: {item['Detected Cells']} cells detected")

                if show_output_images:
                    st.divider()
                    st.subheader("Detected Output Images")
                    cols = st.columns(3)

                    for idx, item in enumerate(per_image_results):
                        with cols[idx % 3]:
                            st.image(
                                item["Annotated Image"],
                                caption=f"{item['Image']} ({item['Detected Cells']} cells)",
                                channels="BGR",
                                use_container_width=True,
                            )
            finally:
                for temp_file in temp_files:
                    try:
                        temp_file.unlink(missing_ok=True)
                    except Exception:
                        pass


if __name__ == "__main__":
    main()
