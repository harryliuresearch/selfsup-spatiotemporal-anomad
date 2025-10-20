
# Objectives and Scoring
- **Reconstruction error**: MSE on masked positions.
- **Embedding distance**: kNN distance to memory bank collected from normal windows.
- **Forecast deviation**: optional linear temporal head predict x_{t+1}; use residual as anomaly signal.
Combined via weighted sum (set in code defaults).
