# 🚀 SmallBatchLM  
### Low-Compute Language Model Training Toolkit  
Train Transformer language models efficiently on **low-compute devices** using small-batch optimization, β₂ scaling, and memory-aware adaptive training.

Inspired by the research paper:  
**“Small Batch Size Training for Language Models: When Vanilla SGD Works, and Why Gradient Accumulation Is Wasteful.”**

---

## 📌 Overview

Modern LLM training requires:
- Large batch sizes  
- Gradient accumulation  
- Multi-GPU systems  

**SmallBatchLM** provides a lightweight toolkit that enables stable training on **single low-end GPUs (4–8GB VRAM)** through:
- **Small batch sizes (1–4)**  
- **β₂ token half-life scaling**  
- **VRAM-based batch auto-fitting**  
- **Minimal training loop**  
- **Dashboard UI prototype**  

---

## 🎯 Features

### 🔥 Small-Batch Training Engine
- Works with extremely small batches (1–4).  
- Avoids gradient accumulation overhead.  
- Uses stable AdamW or SGD variants.

### ⚙️ Optimizer Scaling Engine
- Implements token half-life → β₂ scaling.  
- Batch-size-dependent learning rate.  
- Warmup and cosine scheduling.

### 🧠 Model Support
- GPT-style decoder-only models.  
- HuggingFace transformer models.  
- Small custom models (5M–150M params).

### 🗂 Data Module
- Tokenizers integration.  
- Streaming dataset support.  
- WikiText, TinyStories, custom text.

### 🖥 Dashboard UI (Streamlit/Gradio)
- Select model.  
- Select dataset.  
- Start demonstration training.  
- Live (mock or real) loss curve.  

### 💾 Logging & Checkpointing
- Console logs  
- CSV logs  
- TensorBoard  
- WandB (optional)  
- Checkpoint saving  

---

## 🏗 Project Architecture

```
User UI (Dashboard / CLI)
          │
          ▼
 Configuration Manager
          │
          ▼
     Trainer Core ────────────────┐
          │                      │
          ▼                      ▼
  Data Module             Optimizer Scaling Engine
          │                      │
          ▼                      ▼
     Tokenized Data      β₂ Scaling + LR Schedule
          │                      │
          └──────────────► Model Engine
                             │
                             ▼
              Logging, Checkpointing, Analytics
```

---

## 📁 Repository Structure

```
smallbatchlm/
 ├── trainer.py                # Core training loop
 ├── optimizer_scaling.py      # β₂ scaling & LR adaptation
 ├── data_module.py            # Dataset loading & tokenization
 ├── model_factory.py          # GPT/HF model loader
 ├── dashboard.py              # Streamlit/Gradio interface
 ├── utils.py                  # Memory tools, logging helpers
 ├── configs/
 │    ├── model.yaml
 │    ├── training.yaml
 │    └── dataset.yaml
 ├── examples/
 │    ├── training_demo.ipynb
 │    └── minimal_train.py
 ├── checkpoints/              # Saved model weights
 ├── logs/                     # Training logs (TensorBoard/WandB)
 ├── README.md
 └── requirements.txt
```

---

## 🛠 Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR-USERNAME/smallbatchlm.git
cd smallbatchlm
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

---

## ▶ Usage

### Train a model
```bash
python trainer.py --config configs/training.yaml
```

### Launch the dashboard
```bash
streamlit run dashboard.py
```

### Minimal demo
```bash
python examples/minimal_train.py
```

---

## 📊 Logging & Analytics

SmallBatchLM logs:

- Training loss  
- Learning rate schedule  
- β₂ scaled values  
- GPU memory usage  
- Training time per iteration  

Supports:

- TensorBoard  
- WandB  
- CSV/console  

---

## 🧪 Demo Outputs

### 🔥 Training Output (example)
```
Step 1 | Loss: 3.42
Step 2 | Loss: 3.21
Step 3 | Loss: 2.98
Training demo completed!
```

### 🔢 β₂ Scaling Output
```
Scaled β₂ for batch=1  → 0.99997
Scaled β₂ for batch=4  → 0.99990
Scaled β₂ for batch=32 → 0.99900
```

### 🖥 UI Prototype Output
- Model selector  
- Dataset selector  
- Start Training button  
- Loss curve placeholder  

---

## 🧱 Requirements

### Software
- Python 3.9+  
- PyTorch  
- Transformers  
- Datasets  
- Streamlit or Gradio  
- YAML  

### Hardware
- CPU (works, slow)  
- **GPU recommended (4–8GB VRAM)**  
- Tested on:  
  - RTX 3050/3060  
  - T4  
  - Colab GPU  

---

## 🔮 Roadmap

### ✔ Phase 1 — Core Engine (completed)
- Minimal trainer  
- Optimizer scaling  
- Repo skeleton  

### ⏳ Phase 2 — Dashboard UI
- Real-time loss  
- VRAM usage monitor  
- Training control  

### ⏳ Phase 3 — Training Features
- Dynamic batch auto-scaling  
- Mixed precision  
- Adafactor, Lion support  

### ⏳ Phase 4 — Dataset Tools
- FineWeb, TinyStories  
- Cleaning and augmentation  

### ⏳ Phase 5 — Final Release
- pip package  
- Documentation site  
- Benchmarks  

---

## 🤝 Contributing

1. Fork the repo  
2. Create a branch (`feature-xyz`)  
3. Commit changes  
4. Submit a pull request  

We welcome contributions in:
- Training optimizations  
- UI improvements  
- Dataset modules  
- Model improvements  

---

## 📄 License
MIT License

---

## 📬 Contact
For help, issues, or collaboration:
- Open a GitHub Issue  
- Start a Discussion  
- Email: your-email@example.com  

---