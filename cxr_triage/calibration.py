"""Temperature scaling (Guo et al., 2017).

Fine-tuned CNNs tend to be overconfident, and the class weighting in training
shifts probabilities further. A single temperature fit on the validation set
fixes most of that without changing the ranking, so AUROC stays the same.
"""

import torch
from torch import nn


T_MIN, T_MAX = 0.05, 20.0


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 200) -> float:
    # Optimize log(T) so T stays positive. Clamp it too: if validation is perfectly
    # separated, NLL keeps falling as T -> 0, and dividing by ~0 produces NaNs.
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)
    loss_fn = nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad()
        loss = loss_fn(logits / log_t.exp().clamp(T_MIN, T_MAX), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp().clamp(T_MIN, T_MAX))


def apply_temperature(logits: torch.Tensor, t: float) -> torch.Tensor:
    return torch.sigmoid(logits / t)
