"""
model_factory.py
Centralized loader for models (HuggingFace adapters + custom small models).
"""
from transformers import AutoModelForCausalLM, AutoTokenizer

def load_hf_model(model_name, device="cpu"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    return model, tokenizer


