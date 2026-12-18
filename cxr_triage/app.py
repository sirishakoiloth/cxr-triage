"""Demo UI: upload a chest X-ray, get a calibrated score, a triage tier, and a Grad-CAM overlay.

    python -m cxr_triage.app --run runs/densenet121

The written finding is a fixed template filled from the model output, not
free text from an LLM. In a clinical tool, a generated sentence that sounds
confident but isn't backed by the model is worse than a plain one that is.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cxr_triage.calibration import apply_temperature
from cxr_triage.data import build_transforms
from cxr_triage.evaluate import load_checkpoint
from cxr_triage.gradcam import GradCAM, overlay
from cxr_triage.model import cam_layer

DISCLAIMER = ("Research demo on a public pediatric dataset. Not a medical device and not for "
              "clinical use. Every study still needs a radiologist's read.")


class Triage:
    def __init__(self, run: Path, device: str = "cpu"):
        self.model, ckpt = load_checkpoint(run, device)
        cfg = json.loads((run / "deploy.json").read_text())
        self.t, self.threshold, self.size, self.device = cfg["temperature"], cfg["threshold"], ckpt["size"], device
        self.tf = build_transforms(self.size, train=False)
        self.cam = GradCAM(self.model, cam_layer(self.model, ckpt["arch"]))

    def __call__(self, img) -> tuple[np.ndarray, str, str]:
        x = self.tf(img).unsqueeze(0).to(self.device)
        heat, logit = self.cam(x)
        p = float(apply_temperature(torch.tensor([logit]), self.t))
        gray = np.asarray(img.convert("L").resize((self.size, self.size)), dtype=np.float32) / 255

        if p >= self.threshold:
            tier = "PRIORITIZE: read next"
            finding = (f"Model score {p:.2f} is above the operating threshold ({self.threshold:.2f}). "
                       "Pattern consistent with pneumonia per model. Highlighted regions drove the score. "
                       "Radiologist review required.")
        else:
            tier = "ROUTINE"
            finding = (f"Model score {p:.2f} is below the operating threshold ({self.threshold:.2f}). "
                       "No pneumonia pattern detected by the model. This does not rule out pneumonia "
                       "or other findings. Radiologist review required.")
        return overlay(gray, heat), f"{tier}  ·  calibrated probability {p:.2f}", finding


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/densenet121")
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()

    import gradio as gr

    triage = Triage(Path(args.run), "cuda" if torch.cuda.is_available() else "cpu")
    with gr.Blocks(title="CXR pneumonia triage") as demo:
        gr.Markdown(f"## Chest X-ray pneumonia triage\n{DISCLAIMER}")
        with gr.Row():
            inp = gr.Image(type="pil", label="Frontal chest X-ray", image_mode="L")
            out_img = gr.Image(label="Grad-CAM: regions that drove the score")
        tier = gr.Textbox(label="Triage")
        finding = gr.Textbox(label="Draft note (template)", lines=3)
        gr.Button("Analyze").click(triage, inp, [out_img, tier, finding])
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
