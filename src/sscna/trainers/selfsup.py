
import torch, torch.nn.functional as F, torch.optim as optim
import numpy as np
from ..losses.contrastive import nt_xent

def random_mask(shape, ratio, device):
    B,T,_ = shape
    m = torch.zeros(B,T, dtype=torch.bool, device=device)
    k = max(1, int(T*ratio))
    for b in range(B):
        idx = torch.randperm(T, device=device)[:k]
        m[b, idx] = True
    return m

def pretrain(ts_encoder, log_encoder, loader, cfg, device="cpu"):
    ts_encoder.to(device); log_encoder.to(device)
    opt = optim.Adam(list(ts_encoder.parameters())+list(log_encoder.parameters()), lr=cfg["learning_rate"])
    ts_encoder.train(); log_encoder.train()
    for ep in range(cfg["epochs_pretrain"]):
        losses = []
        for Xm, Xl, _ in loader:
            Xm, Xl = Xm.to(device), Xl.to(device)
            m = random_mask(Xm.shape, cfg["model"]["mask_ratio"], device)
            recon, z_m = ts_encoder(Xm, mask=m)
            # reconstruction only on masked positions
            loss_recon = F.mse_loss(recon[m], Xm[m])
            # logs contrastive (two views via dropout noise implicit in encoder)
            z_l = log_encoder(Xl)
            loss_contrast = nt_xent(z_l, z_l, tau=cfg["losses"]["contrastive_tau"])
            # cross-modal alignment
            loss_align = nt_xent(z_m, z_l, tau=cfg["losses"]["contrastive_tau"])
            loss = loss_recon + 0.1*loss_contrast + 0.5*loss_align
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss.item()))
        print(f"[pretrain] epoch {ep} loss={np.mean(losses):.4f}")
