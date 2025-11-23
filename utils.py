"""
utils.py
Small helpers: logging, checkpointing, memory utils.
"""
import os
import torch

def setup_logging(config):
    print("==== SmallBatchLM Logging ====")
    print("Config:", config.get("project_name", "smallbatchlm"))

def save_checkpoint(model, optimizer, out_dir, step=None, final=False):
    os.makedirs(out_dir, exist_ok=True)
    name = "final.pt" if final else f"ckpt_step_{step}.pt"
    path = os.path.join(out_dir, name)
    state = {
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict()
    }
    torch.save(state, path)
    print(f"Saved checkpoint to {path}")

def get_free_gpu_memory_mb():
    if not torch.cuda.is_available():
        return 0
    free, total = torch.cuda.mem_get_info()
    return free // (1024**2)
