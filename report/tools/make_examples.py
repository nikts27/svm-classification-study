"""Larger CIFAR-10 examples figure: image cells cropped from the notebook 07 output
(cifar10_examples_rbf.png); labels re-typed from that figure's titles (no new predictions)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

src = Image.open(sys.argv[1]).convert("RGB")
img = np.asarray(src).astype(int)
frame = (img.sum(axis=2) < 200)[:, int(img.shape[1] * 0.06):int(img.shape[1] * 0.2)].mean(axis=1) > 0.9
lines = np.where(frame)[0]
starts = [lines[0]] + [y for p, y in zip(lines[:-1], lines[1:]) if y - p > 3]
tops = [t for t in starts if any(270 <= u - t <= 290 for u in lines)]
band = (img.sum(axis=2) < 200)[tops[0] + 5:tops[0] + 270].mean(axis=0) > 0.9
xs = np.where(band)[0]
edges = [x for i, x in enumerate(xs) if i == 0 or x - xs[i - 1] > 3]   # left edges of the frame lines
cols = [(edges[2 * k] + 3, edges[2 * k + 1] - 1) for k in range(4)]
classes = "airplane automobile bird cat deer dog frog horse ship truck".split()

def cell(cls, col):
    t = tops[classes.index(cls)]
    x0, x1 = cols[col]
    return src.crop((x0, t + 3, x1, t + 279))

# (true class, column in the source grid, predicted class) — columns 0-1: correct, 2-3: errors
correct = [("airplane", 0, "airplane"), ("automobile", 1, "automobile"), ("cat", 0, "cat"),
           ("dog", 0, "dog"), ("truck", 0, "truck")]
errors = [("airplane", 2, "ship"), ("automobile", 2, "truck"), ("cat", 2, "dog"),
          ("dog", 2, "horse"), ("truck", 2, "automobile")]
fig, axes = plt.subplots(2, 5, figsize=(7.0, 3.5))
for ax, (true, col, pred) in zip(axes[0], correct):
    ax.imshow(cell(true, col)); ax.set_title(f"σωστό: {pred}", color="#1a7f37", fontsize=9)
for ax, (true, col, pred) in zip(axes[1], errors):
    ax.imshow(cell(true, col)); ax.set_title(f"πραγμ.: {true}\nπρόβλ.: {pred}", color="#c62828", fontsize=9)
for ax in axes.ravel():
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(pad=0.3, h_pad=0.9)
fig.savefig(sys.argv[2], dpi=220)
