import io
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from src.explainability.gradcam import create_gradcam_for_image
from src.inference.predictor import predict_one_image
from src.utils.config import get_config
from src.utils.model_io import resolve_best_checkpoint


def _load_best_metrics() -> dict:
    project_config = get_config()
    metrics_path = project_config.reports_dir / "resnet18_weighted_standard" / "test_metrics.json"
    if not metrics_path.exists():
        metrics_path = project_config.reports_dir / "resnet18_weighted_standard" / "test_metrics_eval.json"
    return pd.read_json(metrics_path, typ="series").to_dict()


def _get_example_images(limit: int = 3) -> list[str]:
    project_config = get_config()
    predictions_path = project_config.predictions_dir / "resnet18_weighted_standard" / "test_predictions.csv"
    if not predictions_path.exists():
        return []
    dataframe = pd.read_csv(predictions_path)
    return dataframe["filepath"].head(limit).tolist()


def _render_sidebar(metrics: dict) -> None:
    st.sidebar.header("About The Model")
    st.sidebar.markdown(
        "\n".join(
            [
                "- Dataset: NIH/NLM `cell_images`",
                "- Best model: `ResNet18`",
                f"- Test accuracy: `{metrics['accuracy']:.4f}`",
                f"- Test macro F1: `{metrics['f1_macro']:.4f}`",
                f"- Infected recall: `{metrics['infected_recall']:.4f}`",
                "- Explainability: Grad-CAM on final convolutional features",
            ]
        )
    )
    st.sidebar.header("How It Works")
    st.sidebar.write(
        "The app resizes the image, normalizes it the same way as validation data, runs the saved CNN model, and then highlights the image regions that influenced the prediction."
    )
    st.sidebar.warning(
        "For academic demonstration only. Not a substitute for professional medical diagnosis."
    )


def _predict_and_show(image_source, image_label: str, checkpoint_path: str, config_path: str) -> None:
    history = st.session_state.setdefault("prediction_history", [])
    prediction = predict_one_image(image_source, checkpoint_path, config_path)

    st.subheader("Prediction")
    st.success(f"Predicted class: {prediction['predicted_class']}")
    st.write(f"Confidence: `{prediction['confidence']:.4f}`")
    st.write("Class probabilities:")
    st.json(prediction["probabilities"])

    history.append(
        {
            "image": image_label,
            "predicted_class": prediction["predicted_class"],
            "confidence": round(prediction["confidence"], 4),
        }
    )
    st.session_state["prediction_history"] = history[-10:]

    try:
        result = create_gradcam_for_image(image_source, checkpoint_path, config_path)
        st.subheader("Grad-CAM")
        col1, col2 = st.columns(2)
        with col1:
            st.image(result.original_rgb, caption="Original Image", use_container_width=True)
        with col2:
            st.image(result.overlay, caption="Grad-CAM Overlay", use_container_width=True)
        st.info(result.note)

        buffer = io.BytesIO()
        Image.fromarray(result.overlay).save(buffer, format="PNG")
        st.download_button(
            label="Download Grad-CAM Overlay",
            data=buffer.getvalue(),
            file_name="gradcam_overlay.png",
            mime="image/png",
        )
    except Exception as error:
        st.warning(f"Prediction succeeded, but Grad-CAM could not be generated: {error}")


def run() -> None:
    project_config = get_config()
    checkpoint_path = str(resolve_best_checkpoint(project_config))
    config_path = str(project_config.configs_dir / "experiments" / "resnet18_weighted.json")
    metrics = _load_best_metrics()

    st.set_page_config(page_title="Malaria Detection Demo", layout="wide")
    st.title("Explainable CNN-Based Malaria Detection")
    st.caption("Red blood cell image classification with prediction confidence and Grad-CAM explanation.")
    _render_sidebar(metrics)

    tab_upload, tab_examples = st.tabs(["Upload Image", "Example Images"])

    with tab_upload:
        uploaded_file = st.file_uploader("Upload an RBC image", type=["png", "jpg", "jpeg"])
        if uploaded_file is not None:
            try:
                image = Image.open(uploaded_file).convert("RGB")
                st.image(image, caption="Uploaded Image", use_container_width=False, width=320)
                uploaded_file.seek(0)
                _predict_and_show(io.BytesIO(uploaded_file.read()), uploaded_file.name, checkpoint_path, config_path)
            except Exception as error:
                st.error(f"Could not process the uploaded image: {error}")

    with tab_examples:
        example_images = _get_example_images()
        if not example_images:
            st.info("No example images were found yet. Run evaluation first to populate saved predictions.")
        else:
            selected_example = st.selectbox("Choose an example image", example_images)
            if selected_example:
                st.image(selected_example, caption=Path(selected_example).name, width=320)
                if st.button("Run Example Prediction", type="primary"):
                    _predict_and_show(selected_example, Path(selected_example).name, checkpoint_path, config_path)

    st.subheader("Prediction History")
    history = st.session_state.get("prediction_history", [])
    if history:
        st.dataframe(pd.DataFrame(history), use_container_width=True)
    else:
        st.write("No predictions yet in this session.")
