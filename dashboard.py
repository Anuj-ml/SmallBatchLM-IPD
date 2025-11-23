"""
dashboard.py
Simple Streamlit dashboard for SmallBatchLM demo.
Run:
    streamlit run dashboard.py
"""
import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

st.set_page_config(page_title="SmallBatchLM Demo", layout="wide")
st.title("SmallBatchLM — Demo Dashboard")

model_name = st.sidebar.selectbox("Model", ["gpt2", "gpt2-medium"])
dataset = st.sidebar.selectbox("Dataset", ["wikitext", "tiny_shakespeare"])
batch_size = st.sidebar.number_input("Batch size", min_value=1, max_value=256, value=1)

@st.cache_resource
def load_model(name):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name)
    return tok, model

if st.button("Load Model"):
    with st.spinner("Loading model..."):
        tokenizer, model = load_model(model_name)
    st.success("Model loaded — ready for demo")

prompt = st.text_area("Prompt", value="The future of efficient LM training is", height=120)
gen_len = st.slider("Generation length", 10, 200, 40)

if st.button("Generate text"):
    try:
        tokenizer, model
    except NameError:
        st.error("Load a model first.")
    else:
        inputs = tokenizer(prompt, return_tensors="pt")
        with st.spinner("Generating..."):
            out = model.generate(**inputs, max_new_tokens=gen_len)
            st.text_area("Output", value=tokenizer.decode(out[0], skip_special_tokens=True), height=200)

st.sidebar.markdown("**Notes:** Small-batch training settings will be integrated into the trainer.")
