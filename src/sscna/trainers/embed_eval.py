
import torch, numpy as np, torch.nn.functional as F
from collections import deque
from ..eval.metrics import evaluate_scores

def build_memory(ts_encoder, log_encoder, loader, frac=0.5, device="cpu"):
    ts_encoder.eval(); log_encoder.eval()
    mem = []
    with torch.no_grad():
        n = 0
        for Xm, Xl, y in loader:
            Xm, Xl = Xm.to(device), Xl.to(device)
            recon, z_m = ts_encoder(Xm, mask=None)
            z_l = log_encoder(Xl)
            z = F.normalize((z_m + z_l)/2, dim=-1)
            for i in range(z.shape[0]):
                if n/(n+1e-9) < frac:  # simple early fraction
                    mem.append(z[i].cpu().numpy())
                n += 1
    return np.stack(mem)

def score_batches(ts_encoder, log_encoder, loader, memory, device="cpu"):
    ts_encoder.eval(); log_encoder.eval()
    scores, labels = [], []
    with torch.no_grad():
        for Xm, Xl, y in loader:
            Xm, Xl = Xm.to(device), Xl.to(device)
            recon, z_m = ts_encoder(Xm, mask=None)
            z_l = log_encoder(Xl)
            recon_err = ((Xm - recon)**2).mean(dim=(1,2))
            z = F.normalize((z_m + z_l)/2, dim=-1)
            # kNN distance
            Z = z.cpu().numpy()
            dists = ((Z[:,None,:] - memory[None,:,:])**2).sum(axis=-1)**0.5
            knn = np.sort(dists, axis=1)[:, :5].mean(axis=1)
            s = 0.6*knn + 0.4*recon_err.cpu().numpy()
            scores.extend(s.tolist())
            labels.extend(y.numpy().tolist())
    return np.array(scores), np.array(labels)

def evaluate(ts_encoder, log_encoder, train_loader, test_loader, device="cpu", threshold="auto"):
    memory = build_memory(ts_encoder, log_encoder, train_loader, frac=0.5, device=device)
    scores, labels = score_batches(ts_encoder, log_encoder, test_loader, memory, device=device)
    return evaluate_scores(scores, labels, threshold=threshold)
