import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

IMG_SIZE = (224, 224)

st.set_page_config(page_title="Vehicle Classification", page_icon="🚗")


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("vehicle_classifier.keras")
    with open("classes.json") as f:
        classes = json.load(f)
    return model, classes


model, classes = load_model()

st.title("🚗 Vehicle Classification")
st.write("Gaari ki photo upload karein, model bataye ga ke yeh kaun si gaari hai.")
st.caption("Model sirf in classes ko jaanta hai: " + ", ".join(classes))

file = st.file_uploader("Photo chunein", type=["jpg", "jpeg", "png"])

if file is not None:
    image = Image.open(file).convert("RGB")
    st.image(image, caption="Aap ki photo", use_container_width=True)

    arr = np.array(image.resize(IMG_SIZE), dtype="float32")
    probs = model.predict(arr[None], verbose=0)[0]
    best = int(np.argmax(probs))

    st.subheader(f"Nateeja: {classes[best]}")
    st.write(f"Confidence: {probs[best] * 100:.1f}%")
    if probs[best] < 0.6:
        st.warning("Model is photo par pura yaqeen nahi rakhta. Saaf, poori gaari wali photo try karein.")

    st.bar_chart({c: float(p) for c, p in zip(classes, probs)})
