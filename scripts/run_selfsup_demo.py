
import argparse, yaml, torch
from torch.utils.data import DataLoader, random_split
from sscna.utils.common import set_seed
from sscna.data.synthetic import SyntheticMultiSignal
from sscna.models.ts_encoder import TSEncoder
from sscna.models.log_encoder import LogEncoder
from sscna.trainers.selfsup import pretrain
from sscna.trainers.embed_eval import evaluate

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    set_seed(cfg.get("seed", 7))
    device = cfg.get("device","cpu")

    ds = SyntheticMultiSignal(T=cfg["data"]["T"], seq_len=cfg["data"]["seq_len"],
                              feature_dim=cfg["data"]["feature_dim"],
                              anomaly_rate=cfg["data"]["anomaly_rate"],
                              seed=cfg.get("seed",7))
    n = len(ds)
    n_train = int(0.6*n)
    n_val = int(0.2*n)
    train_ds, val_ds, test_ds = random_split(ds, [n_train, n_val, n - n_train - n_val],
                                             generator=torch.Generator().manual_seed(cfg.get("seed",7)))
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False)

    ts = TSEncoder(input_dim=cfg["data"]["feature_dim"], d_model=cfg["model"]["d_model"],
                   nhead=cfg["model"]["nhead"], num_layers=cfg["model"]["num_layers"],
                   proj_dim=cfg["model"]["proj_dim"])
    log = LogEncoder(vocab_size=len(ds.dataset.vocab) if hasattr(ds, "dataset") else len(ds.vocab),
                     d_model=cfg["model"]["d_model"], proj_dim=cfg["model"]["proj_dim"],
                     max_len=cfg["data"]["seq_len"])

    pretrain(ts, log, train_loader, cfg, device=device)
    metrics = evaluate(ts.to(device), log.to(device), train_loader, test_loader,
                       device=device, threshold=cfg["eval"]["threshold"])
    print("Evaluation:", metrics)

if __name__ == "__main__":
    main()
