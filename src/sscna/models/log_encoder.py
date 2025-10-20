
import torch, torch.nn as nn

class LogEncoder(nn.Module):
    def __init__(self, vocab_size, d_model=64, proj_dim=32, max_len=128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Embedding(max_len, d_model)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=4, batch_first=True), num_layers=2
        )
        self.proj = nn.Linear(d_model, proj_dim)

    def forward(self, toks):
        B,T = toks.shape
        pos_ids = torch.arange(T, device=toks.device).unsqueeze(0).expand(B,T)
        h = self.emb(toks) + self.pos(pos_ids)
        h = self.encoder(h)
        z = self.proj(h.mean(dim=1))
        return z
