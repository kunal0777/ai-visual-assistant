
import streamlit as st
from transformers import pipeline
from PIL import Image

st.set_page_config(
    page_title="AI Visual Assistant",
    page_icon="👁️"
)

st.title("AI Visual Assistant")
st.subheader("Helping people understand images")

st.write(
    "Upload an image and let AI describe "
    "what it can see."
)

@st.cache_resource
def load_model():
    return pipeline(
        "image-to-text",
        model="Salesforce/blip-image-captioning-base"
    )

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    st.image(uploaded_file, use_container_width=True)

    if st.button("Describe Image"):
        with st.spinner("Understanding your image..."):
            model = load_model()
            result = model(uploaded_file)

        description = result[0]["generated_text"]

        st.subheader("Image description")
        st.write(description)

        st.caption(
            "AI-generated descriptions may contain errors. "
            "Do not rely on this tool for safe navigation."
        )
