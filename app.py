# ---------------------------
# app.py (revised to match training preprocessing)
# ---------------------------

import streamlit as st
import numpy as np
import joblib
from PIL import Image
import tempfile
import os

# Optional: only needed if you use it elsewhere; not required for the preprocessing below
import cv2  # You can remove this import if you're not using OpenCV anywhere else

st.set_page_config(page_title="🩸 Blood Cell Classification", page_icon="🩸", layout="centered")

# ---------------------------
# UI Header
# ---------------------------
st.markdown("<h1 class='main-header'>🩸 Blood Cell Classification 🩸</h1>", unsafe_allow_html=True)
st.write("This app expects a model trained on **grayscale 64×64 flattened pixels** (4096 features).")


# ---------------------------
# Classifier wrapper
# ---------------------------
class BloodCellClassifier:
    def __init__(self):
        self.model = None
        self.model_path = None
        self.expected_features = 4096  # 64 x 64

    def load_model(self, uploaded_file):
        """
        Load a scikit-learn Pipeline saved with joblib.
        Supports Streamlit's UploadedFile by writing it to a temp file first.
        """
        try:
            # Save uploaded file to a temporary path for joblib
            with tempfile.NamedTemporaryFile(delete=False, suffix=".sav") as tmp:
                tmp.write(uploaded_file.getbuffer())
                self.model_path = tmp.name

            self.model = joblib.load(self.model_path)

            # Optional info: try to display expected n_features_in_ if available
            expected = None
            try:
                # If it's a Pipeline with a StandardScaler, it may store n_features_in_
                if hasattr(self.model, "named_steps") and "scaler" in self.model.named_steps:
                    expected = getattr(self.model.named_steps["scaler"], "n_features_in_", None)
            except Exception:
                expected = None

            if expected is not None and expected != self.expected_features:
                st.warning(
                    f"Note: Model reports it was fit with {expected} features. "
                    f"This app will send {self.expected_features} features (64×64 grayscale)."
                )

            return True
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return False

    @staticmethod
    def _preprocess_grayscale_64x64(image: Image.Image) -> np.ndarray:
        """
        Training-consistent preprocessing:
          - Convert to grayscale (1 channel)
          - Resize to 64x64
          - Normalize to [0,1]
          - Flatten to (1, 4096)
        """
        if not isinstance(image, Image.Image):
            raise ValueError("Input must be a PIL Image.")

        # 1) Grayscale
        img = image.convert("L")

        # 2) Resize to 64x64
        img = img.resize((64, 64))

        # 3) To numpy float32 in [0,1]
        arr = np.array(img, dtype=np.float32) / 255.0  # shape (64, 64)

        # 4) Flatten -> (1, 4096)
        arr = arr.flatten().reshape(1, -1)
        return arr

    def predict(self, image: Image.Image):
        """
        Preprocess and predict. Returns:
          - predicted label (string if the model was trained with string labels)
          - probability (float) for the predicted class, if predict_proba is available
          - dictionary of class -> probability (if available)
        """
        if self.model is None:
            st.error("Model not loaded. Please upload a model file.")
            return None, None, None

        try:
            X = self._preprocess_grayscale_64x64(image)

            # Safety check on feature count
            if X.shape[1] != self.expected_features:
                raise ValueError(
                    f"Preprocessed features = {X.shape[1]}, but expected {self.expected_features}. "
                    "Please ensure grayscale 64×64 preprocessing."
                )

            # Predict label
            pred = self.model.predict(X)
            predicted_label = pred[0]

            # Predict probabilities if available
            prob = None
            prob_dict = None
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(X)[0]
                # Get class order from the model (works for scikit-learn pipelines)
                if hasattr(self.model, "classes_"):
                    classes = list(self.model.classes_)
                else:
                    # Try to infer classes from the final step of the pipeline
                    try:
                        classes = list(self.model.named_steps["clf"].classes_)
                    except Exception:
                        classes = [str(i) for i in range(len(probs))]

                # Map class -> probability
                prob_dict = {str(c): float(p) for c, p in zip(classes, probs)}

                # Probability for the predicted label
                if str(predicted_label) in prob_dict:
                    prob = prob_dict[str(predicted_label)]
                else:
                    prob = float(np.max(probs))

            # If labels were numeric, map to string names commonly used
            # (Only applies if your model was trained with numeric labels 0/1)
            if isinstance(predicted_label, (int, np.integer)):
                predicted_label = "SickleCell" if int(predicted_label) == 1 else "Normal"

            return predicted_label, prob, prob_dict

        except Exception as e:
            st.error(f"Error making prediction: {e}")
            return None, None, None


# ---------------------------
# App layout & interactions
# ---------------------------
classifier = BloodCellClassifier()

# Section: upload model
st.markdown("<h2 class='section-header'>Model Configuration</h2>", unsafe_allow_html=True)
model_file = st.file_uploader("Upload your trained model (.sav file)", type=["sav"])

if model_file is not None:
    if classifier.load_model(model_file):
        st.success("✅ Model loaded successfully!")
    else:
        st.stop()

# Section: upload and classify image
st.markdown("<h2 class='section-header'>Image Classification</h2>", unsafe_allow_html=True)
image_file = st.file_uploader("Upload a blood cell image", type=["jpg", "jpeg", "png"])

# (Optional) We keep a note instead of a toggle to avoid mismatches
st.info("Preprocessing is fixed to **grayscale 64×64** to match training. No RGB is used.")

if image_file is not None:
    # Open image with PIL and display
    pil_image = Image.open(image_file)
    st.image(pil_image, caption="Uploaded Image", use_column_width=True)

    if st.button("Classify Image"):
        if classifier.model is None:
            st.warning("Please upload and load a model first.")
        else:
            with st.spinner("Classifying..."):
                label, prob, prob_dict = classifier.predict(pil_image)

                if label is None:
                    st.error("Prediction failed.")
                else:
                    st.markdown("<h3 class='section-header'>Prediction Result:</h3>", unsafe_allow_html=True)
                    # Show main result with color
                    if str(label).lower() == "sicklecell":
                        st.error(f"Predicted class: **{label}**")
                    else:
                        st.success(f"Predicted class: **{label}**")

                    # Show confidence if available
                    if prob is not None:
                        st.write(f"Confidence for predicted class: **{prob:.3f}**")

                    # Show full probability table if available
                    if prob_dict is not None:
                        st.write("Class probabilities:")
                        for cls_name, p in prob_dict.items():
                            st.write(f"- {cls_name}: {p:.3f}")

# (Optional) Footer/help
st.caption(
    "Note: If you ever see 'X has 12288 features, but StandardScaler is expecting 4096', "
    "it means the input was RGB (64×64×3). This app now **forces grayscale** so you should not encounter that mismatch."
)
