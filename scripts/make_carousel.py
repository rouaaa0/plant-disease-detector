"""Build the LinkedIn carousel (a multi-page PDF, 1080x1350 per slide) from the real results.

Usage:  .venv/bin/python scripts/make_carousel.py  -> linkedin/carousel.pdf + PNG slides
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "linkedin"
FIG = ROOT / "reports" / "figures"

BG, INK, MUTED = "#0f1f17", "#f4f1e8", "#a9b8ae"
GREEN, RED = "#4cc38a", "#ff7a59"
W, H = 10.8, 13.5  # inches at 100 dpi -> 1080x1350 px

m = json.loads((ROOT / "reports" / "metrics.json").read_text())
LAB_LAB = m["lab_only"]["lab"]["accuracy"] * 100
LAB_FIELD = m["lab_only"]["field"]["accuracy"] * 100
FR_LAB = m["field_ready"]["lab"]["accuracy"] * 100
FR_FIELD = m["field_ready"]["field"]["accuracy"] * 100
FR_TOP3 = m["field_ready"]["field"]["top3_accuracy"] * 100


def new_slide(n: int, total: int):
    fig = plt.figure(figsize=(W, H), dpi=100, facecolor=BG)
    fig.text(0.07, 0.04, "Plant Disease Detector · deep learning project", color=MUTED, fontsize=15)
    fig.text(0.93, 0.04, f"{n}/{total}", color=MUTED, fontsize=15, ha="right")
    return fig


def text(fig, x, y, s, size=30, color=INK, weight="normal", **kw):
    fig.text(x, y, s, fontsize=size, color=color, weight=weight, va="top", **kw)


def image_ax(fig, rect, img):
    ax = fig.add_axes(rect)
    ax.imshow(img)
    ax.axis("off")
    return ax


def square(path, size=600):
    im = Image.open(path).convert("RGB")
    s = min(im.size)
    left, top = (im.width - s) // 2, (im.height - s) // 2
    return im.crop((left, top, left + s, top + s)).resize((size, size))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    manifest = pd.read_csv(ROOT / "data" / "manifest.csv")
    total = 7
    slides = []

    # 1. Hook -----------------------------------------------------------------
    fig = new_slide(1, total)
    text(fig, 0.07, 0.86, "My AI diagnosed\nplant diseases with", 48, weight="bold")
    text(fig, 0.07, 0.68, f"{LAB_LAB:.1f}%", 140, GREEN, weight="bold")
    text(fig, 0.07, 0.50, "accuracy.", 48, weight="bold")
    text(fig, 0.07, 0.38, "Then I tested it on real photos\nfrom real fields.", 36, MUTED)
    text(fig, 0.07, 0.20, "Swipe →", 34, RED, weight="bold")
    slides.append(fig)

    # 2. Lab vs field photos --------------------------------------------------
    fig = new_slide(2, total)
    text(fig, 0.07, 0.92, "Same disease. Two worlds.", 46, weight="bold")
    label = "Tomato___Septoria_leaf_spot"
    pv = manifest[(manifest.source == "plantvillage") & (manifest.label == label)
                  & (manifest.split == "test")].path.iloc[3]
    field = manifest[(manifest.source == "plantdoc") & (manifest.label == label)
                     & (manifest.split == "test")].path
    pdoc = max(field, key=lambda p: min(Image.open(ROOT / p).size))  # sharpest crop
    image_ax(fig, [0.06, 0.40, 0.42, 0.42], square(ROOT / pv))
    image_ax(fig, [0.52, 0.40, 0.42, 0.42], square(ROOT / pdoc))
    text(fig, 0.07, 0.38, "LAB  (training data)", 24, GREEN, weight="bold")
    text(fig, 0.53, 0.38, "FIELD  (real life)", 24, RED, weight="bold")
    text(fig, 0.07, 0.33, "One leaf, plain background,\nstudio light.", 22, MUTED)
    text(fig, 0.53, 0.33, "Shadows, soil, other leaves,\nphone camera.", 22, MUTED)
    text(fig, 0.07, 0.20, "Both: tomato, Septoria leaf spot.", 28)
    slides.append(fig)

    # 3. The drop -------------------------------------------------------------
    fig = new_slide(3, total)
    text(fig, 0.07, 0.92, "Tested on 445 real field leaves:", 38, weight="bold")
    text(fig, 0.07, 0.82, f"{LAB_LAB:.1f}%", 110, GREEN, weight="bold")
    text(fig, 0.08, 0.715, "on lab photos", 28, MUTED)
    text(fig, 0.07, 0.64, f"{LAB_FIELD:.1f}%", 110, RED, weight="bold")
    text(fig, 0.08, 0.535, "on field photos", 28, MUTED)
    text(fig, 0.07, 0.42, "Right less than 1 time in 5.", 38, weight="bold")
    text(fig, 0.07, 0.32, "The model didn't learn the disease.\nIt learned what the dataset looks like:\n"
                          "a centered leaf on a grey background.", 28, MUTED)
    slides.append(fig)

    # 4. The fix --------------------------------------------------------------
    fig = new_slide(4, total)
    text(fig, 0.07, 0.92, "What I changed", 46, weight="bold")
    text(fig, 0.07, 0.84, "① Added 8.2k leaves cropped from real field photos\n"
                          "② Augmentation that imitates phone photos:\n"
                          "    random crops, rotation, lighting, blur, occlusion", 26)
    ax = fig.add_axes([0.12, 0.17, 0.80, 0.46], facecolor=BG)
    x = [0, 1]
    lab = ax.bar([i - 0.2 for i in x], [LAB_LAB, FR_LAB], 0.38, color=GREEN, label="Lab photos")
    fld = ax.bar([i + 0.2 for i in x], [LAB_FIELD, FR_FIELD], 0.38, color=RED, label="Field photos")
    for bars in (lab, fld):
        ax.bar_label(bars, fmt="%.1f%%", color=INK, fontsize=20, padding=6)
    ax.set_xticks(x, ["Before", "After"], color=INK, fontsize=24)
    ax.set_ylim(0, 112)
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.legend(frameon=False, labelcolor=INK, fontsize=18, loc="upper center", ncol=2,
              bbox_to_anchor=(0.5, 1.12))
    summary = f"Field: {LAB_FIELD:.0f}% → {FR_FIELD:.0f}%  ·  right answer in top 3: {FR_TOP3:.0f}%"
    text(fig, 0.07, 0.12, summary, 24, INK, weight="bold")
    slides.append(fig)

    # 5. Honest evaluation ----------------------------------------------------
    fig = new_slide(5, total)
    text(fig, 0.07, 0.92, "Making sure the numbers\naren't lying (again)", 44, weight="bold")
    items = [
        ("Split by leaf, not by photo",
         "54,305 photos show only 21,339 leaves.\nThe same leaf in train AND test = cheating."),
        ("Removed duplicates",
         "11 photos sat in both the public train\nand test sets. Dropped from training."),
        ("Never picked a model on the test set",
         "Fixed training schedule, last epoch kept."),
        ("CI quality gate",
         "The build fails if the field model stops\nbeating the lab model on real photos."),
    ]
    y = 0.74
    for title, body in items:
        text(fig, 0.07, y, "✓", 32, GREEN, weight="bold")
        text(fig, 0.14, y, title, 28, weight="bold")
        text(fig, 0.14, y - 0.045, body, 22, MUTED)
        y -= 0.165
    slides.append(fig)

    # 6. Demo -----------------------------------------------------------------
    fig = new_slide(6, total)
    text(fig, 0.07, 0.92, "Try it: upload a leaf photo", 44, weight="bold")
    text(fig, 0.07, 0.86, "Top-3 diagnosis + a heat-map of WHERE the model looked.\n"
                          "And it says \"I'm not sure\" when it isn't.", 24, MUTED)
    demo = Image.open(FIG / "demo_screenshot.jpg")
    image_ax(fig, [0.04, 0.14, 0.92, 0.92 * demo.height / demo.width * W / H], demo)
    slides.append(fig)

    # 7. Lessons --------------------------------------------------------------
    fig = new_slide(7, total)
    text(fig, 0.07, 0.92, "What I learned", 46, weight="bold")
    lessons = [
        "A test set that looks like your training set\nonly tells you half the story.",
        "Test on data from where the model will\nactually be used.",
        "Real-world data beats more of the same\nclean data.",
        "Explainability (Grad-CAM) helps you see\nwhat the model is really using.",
    ]
    y = 0.80
    for i, lesson in enumerate(lessons, 1):
        text(fig, 0.07, y, f"{i}", 40, GREEN, weight="bold")
        text(fig, 0.15, y, lesson, 28)
        y -= 0.135
    text(fig, 0.07, 0.18, "Code, results & demo: link in the post", 28, RED, weight="bold")
    text(fig, 0.07, 0.12, "PyTorch · EfficientNet · Grad-CAM · Gradio · GitHub Actions", 20, MUTED)
    slides.append(fig)

    with PdfPages(OUT / "carousel.pdf") as pdf:
        for i, fig in enumerate(slides, 1):
            pdf.savefig(fig, facecolor=BG)
            fig.savefig(OUT / f"slide_{i}.png", facecolor=BG)
            plt.close(fig)
    print(f"Saved {len(slides)} slides to {OUT}")


if __name__ == "__main__":
    main()
