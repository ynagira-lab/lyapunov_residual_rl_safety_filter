"""Redraw Publication 03 figures from existing numerical results.

Run from the repository root:
    python src/plot_figures.py

No RL rollout, training, Lyapunov search, or validation is performed.
The only new model evaluations are on grids for drawing contour lines.
Keep the original CSVs and checkpoint unchanged.
Load only the trusted local checkpoint created by neural_reoptimization.py.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


COLORS = {"quadratic": "#2366A2", "neural": "#D87A20",
          "LQR": "#2366A2", "RL": "#D87A20", "SF": "#27834A"}
STYLES = {"LQR": "--", "RL": "-.", "SF": "-"}
TOL = 1e-8


def read_metrics(path, keys):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(keys) or {r["method"] for r in rows} != set(keys):
        raise ValueError(f"Unexpected method rows in {path}")
    result = {r["method"]: r for r in rows}
    for m, r in result.items():
        for key in ("area", "c_eval", "c_violation", "x1", "x2"):
            v = float(r[key])
            if not np.isfinite(v):
                raise ValueError(f"Non-finite {m}/{key} in {path}")
        if r.get("quick", "").lower() == "true":
            raise ValueError(f"Quick-mode output is not for publication: {path}")
        if int(r["margin_violations"]) or int(r["invariance_violations"]):
            raise ValueError(f"Numerical verification failed for {m} in {path}")
        if float(r["c_eval"]) <= 0 or float(r["area"]) <= 0:
            raise ValueError(f"Nonpositive level/area for {m} in {path}")
        if not np.isclose(float(r["c_eval"]), .99 * float(r["c_violation"]),
                          rtol=1e-10, atol=1e-10):
            raise ValueError(f"Unexpected evaluation-level ratio for {m} in {path}")
    return result


def read_curves(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        key = (r["method"], float(r["scale"]))
        groups.setdefault(key, []).append((float(r["lam"]), float(r["margin"])))
    expect = {(m, s) for m in ("LQR", "RL", "SF") for s in (.99, 1., 1.01)}
    if set(groups) != expect:
        raise ValueError(f"Missing or unexpected curve groups in {path}")
    for key in groups:
        a = np.asarray(sorted(groups[key]), dtype=float)
        if a.shape != (1001, 2) or not np.all(np.isfinite(a)):
            raise ValueError(f"Expected 1001 finite points for {key}")
        if not np.allclose(a[:, 0], np.linspace(0, 1, 1001), rtol=0, atol=1e-12):
            raise ValueError(f"Unexpected lambda grid for {key}")
        groups[key] = a
    return groups


def validate_consistency(qn, sf, curves):
    for key in ("area", "c_eval", "c_violation", "x1", "x2"):
        if not np.isclose(float(qn["neural"][key]), float(sf["RL"][key]),
                          rtol=1e-10, atol=1e-10):
            raise ValueError(f"Neural and RL CSV rows disagree: {key}")
    if int(sf["SF"]["corrected_inside"]) != 0:
        print("NOTE: corrected_inside differs from the draft; review before publishing.")
    intervals = {int(r["lambda_intervals"]) for r in sf.values()}
    if intervals != {1000}:
        raise ValueError("Expected 1000 lambda intervals for the final results.")
    # These are the sampled limiting-state curves, not global certificates.
    rl = curves[("RL", 1.)]
    f = curves[("SF", 1.)]
    print("RL limiting point: m(lambda=1) =", rl[-1, 1])
    ok = rl[rl[:, 1] <= TOL, 0]
    print("  max sampled feasible lambda:", ok.max() if len(ok) else "none")
    print("SF limiting point: min sampled margin =", f[:, 1].min())
    print("  feasible grid points:", np.count_nonzero(f[:, 1] <= TOL))
    print("Quadratic/neural strict-margin counts:",
          {m: r.get("strict_margin_violations") for m, r in qn.items()})


def load_field(root, checkpoint):
    import torch
    sys.path.insert(0, str(root / "src"))
    from train_neural_lyapunov import ResidualV
    from system import load_checkpoint

    torch.set_num_threads(min(4, torch.get_num_threads()))
    ck = load_checkpoint(checkpoint)
    p = np.asarray(ck["P"], dtype=float)
    if p.shape != (2, 2) or not np.allclose(p, p.T) or np.min(np.linalg.eigvalsh(p)) <= 0:
        raise ValueError("Checkpoint P must be symmetric positive definite.")
    model = ResidualV(p)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    # Match the frozen model evaluation in new_neural_safety_filter.py.
    z = torch.zeros((1, 2), dtype=torch.float64, requires_grad=True)
    g0 = model.net(z)
    j = torch.autograd.grad(g0.sum(), z)[0].detach()
    g0 = g0.detach()

    def field(x):
        chunks = []
        with torch.no_grad():
            for i in range(0, len(x), 8192):
                t = torch.as_tensor(x[i:i+8192], dtype=torch.float64)
                h = model.net(t).flatten() - g0.flatten() - (t*j).sum(1)
                v = (t @ model.P * t).sum(1) + h.square()
                chunks.append(v.numpy())
        v = np.concatenate(chunks)
        if not np.all(np.isfinite(v)):
            raise ValueError("Non-finite neural field on plotting grid.")
        return v

    return p, field


def global_grid(p, field, n):
    # The original validation used q <= 900. The square in transformed
    # coordinates is only a visualization mesh; reported areas are from CSV.
    eig, axes = np.linalg.eigh(p)
    t = (axes / np.sqrt(eig)) @ axes.T
    u = np.linspace(-np.sqrt(900.), np.sqrt(900.), n)
    a, b = np.meshgrid(u, u)
    x = np.column_stack([a.ravel(), b.ravel()]) @ t.T
    return (x[:, 0].reshape(a.shape), x[:, 1].reshape(a.shape),
            a*a + b*b, field(x).reshape(a.shape))


def local_grid(field, xlim, ylim, n=301):
    x, y = np.meshgrid(np.linspace(*xlim, n), np.linspace(*ylim, n))
    v = field(np.column_stack([x.ravel(), y.ravel()])).reshape(x.shape)
    return x, y, v


def finish(fig, out, filename):
    fig.savefig(out / filename, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out / filename)


def plot_lyapunov(grid, qn, out):
    x, y, q, v = grid
    fig, ax = plt.subplots(figsize=(6.2, 7.0))
    handles = []
    for m, f, label in (("quadratic", q, "Optimized quadratic"), ("neural", v, "Neural")):
        r = qn[m]
        color = COLORS[m]
        cs = ax.contour(x, y, f, levels=[float(r["c_eval"])], colors=[color], linewidths=2.2)
        if not len(cs.allsegs[0]) or not any(len(z) for z in cs.allsegs[0]):
            raise ValueError(f"No {m} contour on plotting grid.")
        handles.append(Line2D([], [], color=color, lw=2.2, label=f"{label}: {float(r['area']):.1f}"))
        ax.scatter(float(r["x1"]), float(r["x2"]), color=color, marker="x", s=48, zorder=6)
    delta = 100*(float(qn["neural"]["area"])/float(qn["quadratic"]["area"])-1)
    ax.set(xlabel=r"$x_1$", ylabel=r"$x_2$", aspect="equal",
           title=f"Fixed residual RL: +{delta:.2f}% sampled area")
    ax.set_xlim(-13, 13)
    ax.set_ylim(-59, 59)
    handles.append(Line2D([], [], color="#555555", marker="x", ls="None", label="Detected limiting point"))
    # Move outside the narrow physical-axis plot to avoid covering contours.
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.10), frameon=False)
    ax.grid(alpha=.13)
    fig.subplots_adjust(bottom=.24, top=.91)
    finish(fig, out, "lyapunov_comparison.png")


def plot_policies(grid, field, sf, out):
    x, y, _, v = grid
    fig = plt.figure(figsize=(10.0, 6.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=(.84, 1.45), height_ratios=(1.15, .85))
    ax = fig.add_subplot(gs[:, 0])
    zoom = fig.add_subplot(gs[0, 1])
    tab = fig.add_subplot(gs[1, 1])
    methods = ("LQR", "RL", "SF")
    labels = {"LQR": "LQR", "RL": "Residual RL", "SF": "Safety filter"}
    contours = {}
    for m in methods:
        r = sf[m]
        cs = ax.contour(x, y, v, levels=[float(r["c_eval"])],
                        colors=[COLORS[m]], linestyles=[STYLES[m]], linewidths=2)
        contours[m] = [z for z in cs.allsegs[0] if len(z)]
        if not contours[m]:
            raise ValueError(f"No {m} contour on plotting grid.")
        ax.scatter(float(r["x1"]), float(r["x2"]), color=COLORS[m],
                   marker="x", s=45, zorder=6)
    pts = np.concatenate(contours["RL"])
    tip = pts[np.argmax(pts[:, 1])]
    # Re-evaluate on a fine local grid near the upper RL contour tip rather
    # than enlarging pixels or interpolating an existing raster graphic.
    # Estimate observed local separation to guarantee a useful view.
    tips = {m: np.max(np.concatenate(contours[m])[:, 1]) for m in methods}
    half_y = max(.33, 1.8 * (max(tips.values()) - min(tips.values())))
    half_x = max(.55, half_y*1.2)
    xlim = (tip[0]-half_x, tip[0]+half_x)
    ylim = (tip[1]-half_y, tip[1]+half_y)
    xx, yy, vv = local_grid(field, xlim, ylim)
    for m in methods:
        cs = zoom.contour(xx, yy, vv, levels=[float(sf[m]["c_eval"])],
                          colors=[COLORS[m]], linestyles=[STYLES[m]], linewidths=2.0)
        if not any(len(z) for z in cs.allsegs[0]):
            print("WARNING: local contour not visible:", m, "review the zoom.")
        zoom.plot([], [], color=COLORS[m], linestyle=STYLES[m], lw=2, label=labels[m])
    ax.add_patch(Rectangle((xlim[0], ylim[0]), 2*half_x, 2*half_y,
                           fill=False, edgecolor="#333333", lw=1.2, zorder=8))
    ax.set(xlabel=r"$x_1$", ylabel=r"$x_2$", aspect="equal",
           title="(a) Full contours")
    ax.set_xlim(-13, 13)
    ax.set_ylim(-59, 59)
    ax.grid(alpha=.13)
    zoom.set(xlim=xlim, ylim=ylim, xlabel=r"$x_1$", ylabel=r"$x_2$",
             title="(b) Local detail (fine-grid evaluation)")
    zoom.grid(alpha=.18)
    zoom.legend(loc="upper right", fontsize=9, frameon=True)
    tab.axis("off")
    tab.set_title("(c) Sampled area", loc="left")
    prev = None
    cell = []
    for m in methods:
        area = float(sf[m]["area"])
        gain = "—" if prev is None else f"+{100*(area/prev-1):.3f}%"
        cell.append([labels[m], f"{area:.4f}", gain])
        prev = area
    table = tab.table(cellText=cell, colLabels=["Policy", "Area", "vs. previous"],
                      loc="center", cellLoc="center", colWidths=[.38,.31,.31])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.7)
    for i in range(1, 4):
        table[i, 0].get_text().set_color(COLORS[methods[i-1]])
    for c in range(3):
        table[0, c].set_facecolor("#EDF1F4")
    tab.text(.0, .02, "Same frozen neural Lyapunov function.\n"
             "Areas are from the validation CSV; crosses mark detected limiting points.",
             transform=tab.transAxes, fontsize=9, va="bottom")
    fig.suptitle("Sampled stability-assessment regions by policy", fontsize=15)
    finish(fig, out, "policy_comparison.png")


def plot_margins(curves, sf, out):
    fig = plt.figure(figsize=(12.5, 7.3), constrained_layout=True)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 1.0])
    scales = (.99, 1., 1.01)
    sc_colors = {0.99: "#2366A2", 1.: "#D87A20", 1.01: "#27834A"}
    all_vals = np.concatenate([v[:,1] for v in curves.values()])
    lo, hi = min(all_vals), max(all_vals)
    pad = .08*(hi-lo)
    names = {"LQR": "LQR", "RL": "Residual RL", "SF": "Safety filter"}
    for i, m in enumerate(("LQR", "RL", "SF")):
        ax = fig.add_subplot(gs[0, 2*i:2*i+2])
        for s in scales:
            arr = curves[(m, s)]
            ax.plot(arr[:,0], arr[:,1], color=sc_colors[s], lw=2, label=f"s = {s:g}")
        ax.axhline(TOL, color="#333333", lw=1.0)
        ax.set(xlim=(0, 1), ylim=(lo-pad, hi+pad), xlabel=r"$\lambda$",
               ylabel="margin" if i == 0 else "",
               title=f"{names[m]}\n$x^*=({float(sf[m]['x1']):.4f}, {float(sf[m]['x2']):.4f})$")
        ax.grid(alpha=.18)
        if i == 0:
            ax.legend(frameon=False, loc="best")
    for j, m in enumerate(("RL", "SF")):
        ax = fig.add_subplot(gs[1, 3*j:3*j+3])
        arr = curves[(m,1.)]
        close = arr[arr[:,0]>=.995]
        ax.plot(close[:,0], close[:,1], color=sc_colors[1.], lw=2, marker="o", ms=4)
        ax.axhline(TOL, color="#333333", lw=1.0)
        ax.scatter([1],[arr[-1,1]], color="#B42318", zorder=5)
        ax.set(xlim=(.9948, 1.0002), xlabel=r"$\lambda$ (near 1)", ylabel="margin",
               title=f"{names[m]} limiting point, s = 1")
        a = arr[arr[:,0]==.999][0,1] if np.any(arr[:,0]==.999) else arr[-2,1]
        vals = f"m(0.999) = {a:+.3e}\nm(1) = {arr[-1,1]:+.3e}"
        ax.text(.03,.96 if m=="RL" else .05, vals, transform=ax.transAxes,
                va="top" if m=="RL" else "bottom", fontsize=10,
                bbox={"facecolor":"white","edgecolor":"#CCCCCC","alpha":.9})
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2,2))
        ax.grid(alpha=.18)
    fig.suptitle(r"Margin vs. residual multiplier at $x=sx^*$; acceptance tolerance $10^{-8}$",
                 fontsize=14)
    finish(fig, out, "lambda_margin.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Repository root")
    parser.add_argument("--results-dir", type=Path, default=None, help="Default: results/reference")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Default: models/neural_reoptimization_best.pt")
    parser.add_argument("--out", type=Path, default=None, help="Default: figures/")
    parser.add_argument("--grid", type=int, default=801, help="Global contour grid side length")
    parser.add_argument("--metrics-only", action="store_true",
                        help="Only redraw margin figure from CSVs; no checkpoint/PyTorch")
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.out.resolve() if args.out else root/"figures"
    data = args.results_dir.resolve() if args.results_dir else root/"results"/"reference"
    vdir = data/"neural_reoptimization_validation"
    sdir = data/"new_neural_safety_filter"
    checkpoint = args.checkpoint.resolve() if args.checkpoint else root/"models"/"neural_reoptimization_best.pt"
    qn = read_metrics(vdir/"neural_validation_metrics.csv", ("quadratic","neural"))
    sf = read_metrics(sdir/"new_neural_sf_metrics.csv", ("LQR","RL","SF"))
    curves = read_curves(sdir/"new_neural_sf_margin_curves.csv")
    validate_consistency(qn, sf, curves)
    if args.grid < 101:
        parser.error("--grid must be at least 101")
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"})
    plot_margins(curves, sf, out)
    if not args.metrics_only:
        p, field = load_field(root, checkpoint)
        # Verify that the saved model and metrics describe the same search.
        for r in (qn["neural"], *sf.values()):
            v = float(field(np.array([[float(r["x1"]), float(r["x2"])]], dtype=float))[0])
            if not np.isclose(v, float(r["c_violation"]), rtol=1e-6, atol=1e-5):
                raise ValueError("Checkpoint and CSV limiting levels disagree.")
        grid = global_grid(p, field, args.grid)
        plot_lyapunov(grid, qn, out)
        plot_policies(grid, field, sf, out)
    print("Finished. Original simulation results were not modified.")


if __name__ == "__main__":
    main()
