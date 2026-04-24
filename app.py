import streamlit as st
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

# Load model
processor = AutoImageProcessor.from_pretrained("my_model")
model = AutoModelForImageClassification.from_pretrained("my_model")

model.eval()

st.title("Dog vs Cat Classifier")

file = st.file_uploader("Upload image", type=["jpg","png","jpeg"])

if file:
    image = Image.open(file).convert("RGB")
    st.image(image)

    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
        pred = outputs.logits.argmax(-1).item()

    label = model.config.id2label[pred]

    st.write("Prediction:", label)