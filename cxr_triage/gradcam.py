"""Grad-CAM (Selvaraju et al., 2017) for a single-logit classifier."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class GradCAM:
    def __init__(self, model: nn.Module, layer: nn.Module):
        self.model = model
        self._acts = self._grads = None
        layer.register_forward_hook(lambda m, i, o: setattr(self, "_acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "_grads", go[0]))

    def __call__(self, x: torch.Tensor) -> tuple[np.ndarray, float]:
        """x: (1, 3, H, W). Returns a heatmap in [0, 1] at input size, and the raw logit."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        x = x.requires_grad_(True)  # some backbones use in-place ops that need this for hooks
        logit = self.model(x).squeeze()
        logit.backward()
        weights = self._grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / cam.max() if cam.max() > 0 else cam
        return cam.detach().cpu().numpy(), float(logit.detach())


def overlay(gray: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a heatmap over a grayscale image. Both HxW in [0, 1]. Returns HxWx3 uint8."""
    import matplotlib

    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    base = np.repeat(gray[..., None], 3, axis=2)
    return (np.clip((1 - alpha) * base + alpha * heat, 0, 1) * 255).astype(np.uint8)
