
import numpy as np, random, torch

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def to_device(x, device="cpu"):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, (list,tuple)):
        return type(x)(to_device(v, device) for v in x)
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    return x
