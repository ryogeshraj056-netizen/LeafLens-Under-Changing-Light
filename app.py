import streamlit as st
import cv2
import numpy as np
import joblib
from skimage.feature import hog

st.set_page_config(
    page_title="LeafLens AI",
    page_icon="🌿"
)

st.title("🌿 LeafLens Under Changing Light")
st.subheader("AI-Based Leaf Image Classification")

st.write("Upload a leaf image to predict its visual category.")

MODEL_PATH = "models/leaflens_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()

    uploaded_file = st.file_uploader(
        "Upload Leaf Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image_bytes = np.frombuffer(
            uploaded_file.read(),
            np.uint8
        )

        image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)

        if image is not None:
            st.image(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                caption="Uploaded Leaf Image",
                use_container_width=True
            )

            image = cv2.resize(image, (128, 128))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            features = hog(
                image,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2)
            )

            features = np.array(features).reshape(1, -1)

            prediction = model.predict(features)[0]

            if prediction == 0:
                st.success("Prediction: Healthy")
            else:
                st.warning("Prediction: Diseased")

        else:
            st.error("Unable to read this image.")

except Exception as e:
    st.error(f"Error loading model: {e}")

st.warning(
    "Educational demonstration only. "
    "Not a substitute for agricultural diagnosis."
)