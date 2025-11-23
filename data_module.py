"""
data_module.py
Tokenized Dataset wrapper and helper utilities.
"""
from torch.utils.data import Dataset
import numpy as np

class TokenizedDataset(Dataset):
    def __init__(self, hf_dataset, tokenizer, max_length=128, text_key="text"):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.texts = hf_dataset[text_key]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])[:10000]
        enc = self.tokenizer(text, truncation=True, padding="max_length", max_length=self.max_length, return_tensors="pt")
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }
