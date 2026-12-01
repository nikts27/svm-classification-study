"""Build the report figures from the saved results of the final Kaggle runs (no training)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

RES, NB01, NB06, OUT = map(Path, sys.argv[1:5])
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "figure.dpi": 200})

# 1. CIFAR-10: RBF C-gamma map on the 10,000-image subset (notebook 01).
r = pd.read_csv(NB01 / "cifar10_01_results.csv")
rbf = r[r.exp_id.str.startswith("rbf_")]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.15))
for ax, col, title in zip(axes, ["eval_acc", "train_acc", "sv_fraction"],
                          ["Validation accuracy", "Training accuracy", "Support-vector fraction"]):
    piv = rbf.pivot(index="C", columns="gamma_mult", values=col).sort_index(ascending=False)
    im = ax.imshow(piv.values, cmap="viridis", aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{100*v:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v < piv.values.mean() else "black")
    ax.set_xticks(range(piv.shape[1]), [f"{g:g}" for g in piv.columns])
    ax.set_yticks(range(piv.shape[0]), [f"{c:g}" for c in piv.index])
    ax.set_xlabel(r"$\gamma / \gamma_{ref}$"); ax.set_title(title + " (%)")
axes[0].set_ylabel("C")
plt.tight_layout(); fig.savefig(OUT / "cifar_rbf_grid.pdf"); plt.close(fig)


# 3. FC 27: RBF 5-fold CV map (notebook 06).
cv = pd.read_csv(NB06 / "fc27_cv_rbf.csv")
piv = cv.pivot(index="param_svc__C", columns="param_svc__gamma", values="mean_test_score").sort_index(ascending=False)
fig, ax = plt.subplots(figsize=(3.4, 2.8))
im = ax.imshow(100 * piv.values, cmap="viridis", aspect="auto", vmin=60)
ax.set_xticks(range(piv.shape[1]), [f"{int(np.log2(g))}" for g in piv.columns])
ax.set_yticks(range(piv.shape[0]), [f"{int(np.log2(c))}" for c in piv.index])
ax.set_xlabel(r"$\log_2 \gamma$"); ax.set_ylabel(r"$\log_2 C$")
best = np.unravel_index(np.argmax(piv.values), piv.shape)
ax.plot(best[1], best[0], "r*", ms=9)
ax.axvline(np.log2(1 / 37) - np.log2(piv.columns[0]), color="red", ls="--", lw=1)
ax.set_title("FC 27, RBF: CV accuracy (%)")
fig.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout(); fig.savefig(OUT / "fc27_rbf_grid.pdf"); plt.close(fig)

# 4. CIFAR-10: accuracy and training time versus data size (same data as nb 07 §5, larger fonts).
RAW = Path(sys.argv[5]) if len(sys.argv) > 5 else None
if RAW is not None:
    lc = r[r.exp_id.str.startswith("lc_sgd")].groupby("n_train").agg(
        acc=("eval_acc", "mean"), sd=("eval_acc", "std"), t=("fit_s", "mean"))
    sc = pd.read_csv(RAW / "04" / "cifar10_04_results.csv")
    sc = sc[sc.exp_id.str.startswith("scale_rbf")].set_index("n_train").sort_index()
    rbf = pd.read_csv(RAW / "03c" / "rbf_final_results.csv")
    lin = pd.read_csv(RAW / "03a" / "linear_final_results.csv")
    dev = rbf[(rbf.stage == "dev") & (rbf.C == 10)].iloc[0]
    full = rbf[rbf.stage == "full"].iloc[0]
    lin_full = lin[lin.stage == "full"].iloc[0]
    n_acc = list(sc.index) + [45000]; a_acc = list(sc.eval_acc) + [dev.eval_acc]
    n_t = list(sc.index) + [50000]; t_t = list(sc.fit_s) + [full.fit_s]
    slope_rbf = np.polyfit(np.log(n_t), np.log(t_t), 1)[0]
    slope_sgd = np.polyfit(np.log(lc.index), np.log(lc.t), 1)[0]
    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45))
    ax = axes[0]
    ax.plot(n_acc, 100 * np.array(a_acc), "s-", color="#d95f02", label="RBF SVM (validation)")
    ax.errorbar(lc.index, 100 * lc.acc, yerr=100 * lc.sd, fmt="o-", color="#1b6ca8", capsize=2,
                label="Γραμμικό SVM, SGD (validation)")
    ax.plot([50000], [100 * full.eval_acc], "*", ms=11, color="#d95f02", label="RBF (test, 50k)")
    ax.plot([50000], [100 * lin_full.eval_acc], "^", ms=8, color="#1b9e77", label="Γραμμικός SVC (test, 50k)")
    ax.set_xscale("log"); ax.set_xlabel("Εικόνες εκπαίδευσης"); ax.set_ylabel("Ακρίβεια (%)")
    ax.set_ylim(25, 76); ax.set_title("Ακρίβεια"); ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="upper left", framealpha=0.9)
    ax = axes[1]
    ax.loglog(lc.index, lc.t, "o-", color="#1b6ca8", label=f"SGD, 3 παράλληλα (κλίση {slope_sgd:.2f})")
    ax.loglog(n_t, t_t, "s-", color="#d95f02", label=f"RBF, σειριακά (κλίση {slope_rbf:.2f})")
    ax.set_xlabel("Εικόνες εκπαίδευσης"); ax.set_ylabel("Χρόνος εκπαίδευσης (s)")
    ax.set_title("Χρόνος εκπαίδευσης"); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7.5, loc="upper left")
    plt.tight_layout(); fig.savefig(OUT / "cifar_scaling.pdf"); plt.close(fig)
    print("slopes", round(slope_rbf, 2), round(slope_sgd, 2))
