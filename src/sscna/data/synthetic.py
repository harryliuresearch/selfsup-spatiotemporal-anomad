
import numpy as np, torch, re
from torch.utils.data import Dataset

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

def tokenize(s, vocab):
    return [vocab.get(tok, vocab["<unk>"]) for tok in TOKEN_RE.findall(s.lower())]

class SyntheticMultiSignal(Dataset):
    def __init__(self, T=300, seq_len=48, feature_dim=10, anomaly_rate=0.07, seed=7):
        rng = np.random.default_rng(seed)
        t = np.linspace(0, 20, T)
        base = np.sin(t)[:,None] + 0.05*rng.normal(size=(T,1))
        metrics = base + 0.05*rng.normal(size=(T, feature_dim))
        labels = np.zeros(T, dtype=int)
        anom_idx = rng.choice(T, size=max(1,int(T*anomaly_rate)), replace=False)
        labels[anom_idx] = 1
        # logs
        raw_logs = []
        for i in range(T):
            lvl = "error" if labels[i] else "info"
            raw_logs.append(f"{lvl} svc{i%5} latency={int(10+abs(100*np.sin(i/10)))} req={i}")
        # vocab
        vocab = {"<pad>":0, "<unk>":1}
        for line in raw_logs:
            for tok in TOKEN_RE.findall(line.lower()):
                if tok not in vocab: vocab[tok] = len(vocab)
        # windows
        Xm, Xl, Y = [], [], []
        for i in range(T-seq_len):
            Xm.append(metrics[i:i+seq_len])
            toks = tokenize(raw_logs[i], vocab)
            toks = toks[:seq_len] + [0]*max(0, seq_len-len(toks))
            Xl.append(toks)
            Y.append(labels[i+seq_len-1])
        import torch
        self.metrics = torch.tensor(np.array(Xm), dtype=torch.float32) # (N,T,F)
        self.logs = torch.tensor(np.array(Xl), dtype=torch.long)       # (N,T)
        self.labels = torch.tensor(np.array(Y), dtype=torch.float32)
        self.vocab = vocab
        self.seq_len = seq_len

    def __len__(self): return len(self.labels)
    def __getitem__(self, idx):
        return self.metrics[idx], self.logs[idx], self.labels[idx]
