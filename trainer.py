"""
trainer.py
Core training loop for SmallBatchLM.
Usage:
    python trainer.py --config configs/training.yaml
"""
import argparse
import yaml
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import DataLoader
from datasets import load_dataset
from optimizer_scaling import scale_beta2, make_optimizer
from data_module import TokenizedDataset
from utils import save_checkpoint, setup_logging

def train(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    setup_logging(config)

    # Model + tokenizer
    model_name = config["model"]["hf_model"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)

    # Dataset
    ds = load_dataset(config["dataset"]["name"], config["dataset"].get("config", None), split=config["dataset"]["split"])
    tokenized = TokenizedDataset(ds, tokenizer, max_length=config["dataset"]["max_length"])
    loader = DataLoader(tokenized, batch_size=config["training"]["batch_size"], shuffle=True)

    # Optimizer with β2 scaling
    base_beta2 = config["optimizer"]["base_beta2"]
    batch_size = config["training"]["batch_size"]
    beta2 = scale_beta2(batch_size, base_beta2=base_beta2, reference_batch=config["optimizer"]["reference_batch"])
    optimizer = make_optimizer(model.parameters(), lr=config["training"]["lr"], beta2=beta2)

    model.train()
    global_step = 0
    for epoch in range(config["training"]["epochs"]):
        for batch in loader:
            inputs = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(inputs, attention_mask=attention_mask, labels=inputs)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            global_step += 1

            if global_step % config["logging"]["log_steps"] == 0:
                print(f"Epoch {epoch} Step {global_step} Loss {loss.item():.4f}")

            if global_step % config["checkpoint"]["save_steps"] == 0:
                save_checkpoint(model, optimizer, config["checkpoint"]["dir"], step=global_step)

    # final save
    save_checkpoint(model, optimizer, config["checkpoint"]["dir"], step=global_step, final=True)
    print("Training complete.")


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    train(cfg)
