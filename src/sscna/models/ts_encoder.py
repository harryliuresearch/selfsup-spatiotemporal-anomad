
import torch, torch.nn as nn

class TSEncoder(nn.Module):
    def __init__(self, input_dim=10, d_model=64, nhead=4, num_layers=2, proj_dim=32):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head_recon = nn.Linear(d_model, input_dim)
        self.head_proj = nn.Linear(d_model, proj_dim)

    def forward(self, x, mask=None):
        h = self.proj(x)                         # (B,T,d)
        if mask is not None:
            h = h.masked_fill(mask.unsqueeze(-1), 0.0)
        h = self.encoder(h)                      # (B,T,d)
        recon = self.head_recon(h)               # (B,T,F)
        z = self.head_proj(h.mean(dim=1))        # (B,proj)
        return recon, z
