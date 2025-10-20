
from sscna.data.synthetic import SyntheticMultiSignal

def test_dataset_len():
    ds = SyntheticMultiSignal(T=120, seq_len=16, feature_dim=6, anomaly_rate=0.1, seed=3)
    assert len(ds) == 120-16
