"""Web demo: upload a leaf photo -> disease prediction + heat-map of where the model looked.

Run locally:  python app/app.py   (then open http://127.0.0.1:7860)
"""

import sys
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # so "import plantdx" works without installing

from plantdx.evaluate import load_model
from plantdx.explain import Explainer, pretty
from plantdx.leafcheck import LeafCheck

MODEL_NAME = "field_ready"
model, classes = load_model(MODEL_NAME, torch.device("cpu"))
explainer = Explainer(model, classes)
is_leaf = LeafCheck()  # "is this even a leaf?" (see plantdx/leafcheck.py)
EXAMPLES = sorted(str(p) for p in (ROOT / "app" / "examples").glob("*.jpg"))


def diagnose(image: Image.Image):
    if image is None:
        return None, None, ""
    if not is_leaf(model, explainer.tf(image.convert("RGB")).unsqueeze(0)):
        return None, None, "🚫 **This doesn't look like a leaf.** The model only knows plant leaves."
    predictions, heatmap = explainer(image, top_k=3)
    label, confidence = predictions[0]
    if confidence < 0.5:
        note = "⚠️ Low confidence: try a closer, well-lit photo of a single leaf."
    elif "healthy" in label:
        note = "🌿 This leaf looks **healthy**."
    else:
        note = f"Most likely **{pretty(label)}** ({confidence:.0%} confident)."
    return {pretty(c): p for c, p in predictions}, heatmap, note


with gr.Blocks(title="Plant Disease Detector") as demo:
    gr.Markdown(
        "# 🌱 Plant Disease Detector\n"
        "Upload a photo of a **single leaf** (apple, tomato, potato, grape, corn, pepper…). "
        "The model names one of 38 classes and shows **where it looked** to decide.\n\n"
        "_Portfolio project — not a substitute for an agronomist._"
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Leaf photo")
            btn = gr.Button("Diagnose", variant="primary")
        with gr.Column():
            note = gr.Markdown()
            out_labels = gr.Label(num_top_classes=3, label="Top 3 predictions")
            out_heat = gr.Image(label="Where the model looked (Grad-CAM)")
    if EXAMPLES:
        gr.Examples(EXAMPLES, inputs=inp, label="Real field photos to try")
    btn.click(diagnose, inp, [out_labels, out_heat, note])
    inp.upload(diagnose, inp, [out_labels, out_heat, note])

if __name__ == "__main__":
    demo.launch()
