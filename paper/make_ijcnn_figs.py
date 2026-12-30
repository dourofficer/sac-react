"""Generate IEEEtran-native vector figures with unified STIX/Times typography and palette."""
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_sac")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "report"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Unified color palette (fixed color per method across every figure)
PAL = {
    "navy": "#1A387A",     # Ours (Search-as-Code)
    "midnavy": "#4A74B4",  # Minimal prompt / No rollback (Ours variants)
    "purple": "#6B3FA0",   # DAG-SaC
    "amber": "#D97706",    # ReAct-Par
    "red": "#B83227",      # ReAct
    "green": "#1F802E",    # Fixed (reference)
    "slate": "#6C757D",    # ReWOO / LLMCompiler / No graph
    "muted": "#9AA3AD",    # Muted neutral
    "grid": "#BDC3C7",     # Dotted gridlines
    "border": "#D0D5DD",   # Subtle box border
    "tint_navy": "#F2F5FB",
    "tint_red": "#FDF4F3",
    "tint_gray": "#F6F7F9",
}

# Times-compatible STIX typography matching IEEEtran + mathptmx
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Liberation Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.weight": "normal",
    "axes.titleweight": "normal",
    "axes.labelweight": "normal",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.1,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.2,
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
})


def load_res(tag: str):
    return json.loads((REP / tag / "results.json").read_text(encoding="utf-8"))


def style_ax(ax, axis="y"):
    ax.grid(True, axis=axis, linestyle=":", linewidth=0.65, color=PAL["grid"], alpha=0.55)
    other = "x" if axis == "y" else "y"
    ax.grid(False, axis=other)


def make_fig0_paradigm_trace():
    """Side-by-side comparison of ReAct vs. Search-as-Code on STaRK-Prime query sp-10542."""
    fig = plt.figure(figsize=(7.10, 1.68))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Top query banner
    qbox = FancyBboxPatch(
        (0.4, 84.5), 99.2, 13.5,
        boxstyle="round,pad=0.3,rounding_size=1.2",
        fc=PAL["tint_gray"], ec=PAL["border"], lw=0.75
    )
    ax.add_patch(qbox)
    ax.text(
        1.8, 91.2,
        "Query (STaRK-Prime):  \u201cIdentify the common gene targets associated with both NRP409 and Diamorphine.\u201d",
        fontsize=7.8, va="center", ha="left", color="#111827"
    )
    ax.text(
        98.2, 91.2,
        "Ground truth: SERPINA7",
        fontsize=7.6, va="center", ha="right", color=PAL["green"]
    )

    # Left card: ReAct
    lbox = FancyBboxPatch(
        (0.4, 2.0), 47.2, 79.5,
        boxstyle="round,pad=0.3,rounding_size=1.2",
        fc="#FFFFFF", ec="#E0B4B0", lw=0.8
    )
    ax.add_patch(lbox)
    lhdr = FancyBboxPatch(
        (0.4, 69.5), 47.2, 12.0,
        boxstyle="round,pad=0.3,rounding_size=1.2",
        fc=PAL["tint_red"], ec="#E0B4B0", lw=0.8
    )
    ax.add_patch(lhdr)
    ax.text(1.8, 75.5, "(a) ReAct: Sequential Tool Calling", fontsize=7.9, va="center", color=PAL["red"])
    ax.text(46.2, 75.5, "6 turns \u2192 0.00 nDCG@20", fontsize=7.3, va="center", ha="right", color=PAL["red"])

    react_lines = [
        ("Turn 1:", 'r1 = search_dense("NRP409 drug", k=20)'),
        ("Turn 2:", 'r2 = neighbors(r1, "target", "gene/protein") # 2 hits'),
        ("Turn 3:", 'r3 = search_dense("Diamorphine drug", k=20)'),
        ("Turn 4:", 'r4 = neighbors(r3, "target", "gene/protein") # 33 hits'),
        ("Turn 5:", 'r5 = intersect([r2, r4], k=50)               # 0 hits'),
        ("Turn 6:", 'finish(r5)  # max turns T=6 spent; cannot relax'),
    ]
    ys_l = np.linspace(60.5, 9.5, len(react_lines))
    for y, (t_lbl, code_str) in zip(ys_l, react_lines):
        ax.text(1.8, y, t_lbl, fontsize=7.0, va="center", color="#374151")
        ax.text(7.7, y, code_str, fontsize=6.0, va="center", family="Liberation Mono", color="#1F2937")

    # Right card: Search-as-Code (Ours)
    rbox = FancyBboxPatch(
        (49.2, 2.0), 50.4, 79.5,
        boxstyle="round,pad=0.3,rounding_size=1.2",
        fc="#FFFFFF", ec="#B8C7E6", lw=0.8
    )
    ax.add_patch(rbox)
    rhdr = FancyBboxPatch(
        (49.2, 69.5), 50.4, 12.0,
        boxstyle="round,pad=0.3,rounding_size=1.2",
        fc=PAL["tint_navy"], ec="#B8C7E6", lw=0.8
    )
    ax.add_patch(rhdr)
    ax.text(50.8, 75.5, "(b) SaC (Ours): Executable Python", fontsize=7.9, va="center", color=PAL["navy"])
    ax.text(98.2, 75.5, "3 turns \u2192 100.00 nDCG@20", fontsize=7.3, va="center", ha="right", color=PAL["green"])

    sac_blocks = [
        (61.8, "Turn 1 (compose lookups, typed joins, and set intersection):", [
            'd1 = search_dense("NRP409 drug", 10, node_type="drug")',
            'd2 = search_dense("Diamorphine drug", 10, node_type="drug")',
            't1 = neighbors(d1[:1], "target", "gene/protein", k=50)',
            't2 = neighbors(d2[:1], "target", "gene/protein", k=50)',
            'result = intersect([t1, t2], 50)   # observes 0 hits',
        ]),
        (29.2, "Turn 2 (reuse persisted d1, d2 and relax edge type):", [
            'a1 = neighbors(d1[:1], target_type="gene/protein", k=50)',
            'a2 = neighbors(d2[:1], target_type="gene/protein", k=50)',
            'result = intersect([a1, a2], 50)   # 1 hit: [SERPINA7]',
        ]),
    ]
    for y_top, hdr, lines in sac_blocks:
        ax.text(50.8, y_top, hdr, fontsize=6.95, va="center", color=PAL["navy"])
        for idx, cl in enumerate(lines):
            ax.text(51.8, y_top - 5.1 * (idx + 1), cl, fontsize=6.05, va="center",
                    family="Liberation Mono", color="#1F2937")

    ax.text(50.8, 6.8, "Turn 3:", fontsize=6.95, va="center", color=PAL["navy"])
    ax.text(56.5, 6.8, 'print(result[0].text[:160]); DONE   # Rank 1',
            fontsize=6.05, va="center", family="Liberation Mono", color=PAL["green"])

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig0_paradigm_trace.{ext}", dpi=300)
    plt.close(fig)


def make_fig1_budget_pareto():
    exp2 = load_res("exp2_budget_qwen27b")
    ms = exp2["methods"]
    budgets = [1, 2, 3, 6, 12]
    series = [
        ("full_sac", "SaC (Ours)", PAL["navy"], "o", "-", 1.5),
        ("dag_sac", "DAG-SaC", PAL["purple"], "s", "--", 1.25),
        ("react_par", "ReAct-Par", PAL["amber"], "^", "-.", 1.25),
        ("react", "ReAct", PAL["red"], "D", ":", 1.25),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.10, 1.98))
    fixed_v = ms["fixed_b0"]["macro"]["ndcg20"] * 100.0
    rewoo_v = ms["rewoo_b1"]["macro"]["ndcg20"] * 100.0

    # Panel (a): Max Turns
    style_ax(ax1, "y")
    ax1.axhline(fixed_v, color=PAL["green"], ls="--", lw=1.05, label=f"Fixed ({fixed_v:.2f})")
    ax1.scatter([1], [rewoo_v], color=PAL["slate"], marker="*", s=72,
                edgecolors="#222222", linewidths=0.5, zorder=5, label=f"ReWOO, $T=1$ ({rewoo_v:.2f})")

    for pref, lbl, col, mk, ls, lw in series:
        xs, ys = [], []
        for b in budgets:
            k = f"{pref}_b{b}"
            if k in ms:
                xs.append(b)
                ys.append(ms[k]["macro"]["ndcg20"] * 100.0)
        ax1.plot(xs, ys, marker=mk, ls=ls, lw=lw, color=col, label=lbl, markersize=3.3)
        if pref == "full_sac":
            offsets = {1: (3, 7), 2: (-1, 6), 3: (6, 5), 6: (0, 5), 12: (-5, 5)}
            for bx, by in zip(xs, ys):
                ax1.annotate(f"{by:.2f}", (bx, by), textcoords="offset points",
                             xytext=offsets[bx], ha="center", fontsize=7.0, color=PAL["navy"])

    fs2 = ms["full_sac_b2"]["macro"]["ndcg20"] * 100.0
    ax1.plot([2, 12], [fs2, fs2], color=PAL["navy"], alpha=0.35, ls=":", lw=0.95)
    ax1.annotate(
        "SaC at $T=2$ (54.91) beats $T=12$ ReAct-Par (54.71)\nwith 6\u00d7 fewer turns and 7.2\u20137.8\u00d7 fewer tokens",
        xy=(2.15, fs2 - 0.4), xytext=(3.6, 23.0),
        arrowprops=dict(arrowstyle="->", color=PAL["navy"], lw=0.8, connectionstyle="arc3,rad=-0.14"),
        fontsize=6.85, color=PAL["navy"],
    )
    ax1.set_xticks(budgets)
    ax1.set_xlabel("Max turns $T$")
    ax1.set_ylabel("Two-benchmark nDCG@20 (%)")
    ax1.set_title("(a) Accuracy versus max turns")
    ax1.set_ylim(17, 70)
    ax1.set_xlim(-0.2, 12.8)

    # Panel (b): Prompt Token Pareto Frontier
    style_ax(ax2, "y")
    ax2.axhline(fixed_v, color=PAL["green"], ls="--", lw=1.05)
    for pref, lbl, col, mk, ls, lw in series:
        xs, ys, bs = [], [], []
        for b in budgets:
            k = f"{pref}_b{b}"
            if k in ms:
                xs.append(ms[k]["macro"]["prompt_tokens"] / 1000.0)
                ys.append(ms[k]["macro"]["ndcg20"] * 100.0)
                bs.append(b)
        ax2.plot(xs, ys, marker=mk, ls=ls, lw=lw, color=col, label=lbl, markersize=3.3)
        for tx, ty, b in zip(xs, ys, bs):
            if pref == "full_sac" and b in (1, 2, 6, 12):
                offsets_b = {1: (2, 6), 2: (1, 6), 6: (0, 5), 12: (-4, 5)}
                ax2.annotate(f"$T={b}$", (tx, ty), textcoords="offset points",
                             xytext=offsets_b[b], ha="center", fontsize=6.9, color=PAL["navy"])
            elif pref == "react" and b in (1, 6, 12):
                offsets_r = {1: (14, -2), 6: (3, -10), 12: (-6, -10)}
                ax2.annotate(f"$T={b}$", (tx, ty), textcoords="offset points",
                             xytext=offsets_r[b], ha="center", fontsize=6.9, color=PAL["red"])

    ax2.set_xlabel("Mean prompt tokens per query (thousands)")
    ax2.set_ylabel("Two-benchmark nDCG@20 (%)")
    ax2.set_title("(b) Prompt-token Pareto frontier")
    ax2.set_ylim(17, 70)
    ax2.set_xlim(-1.2, 39.8)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True, framealpha=0.95,
               edgecolor=PAL["border"], bbox_to_anchor=(0.50, 1.02), columnspacing=1.1, handlelength=1.7)
    fig.tight_layout(rect=[0, 0, 1, 0.89], w_pad=1.8)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig1_budget_pareto.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_ablation_anytime():
    exp4 = load_res("exp4_ablation_qwen27b")
    ms = exp4["methods"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.10, 1.98), gridspec_kw={"width_ratios": [1.0, 1.08]})

    # Panel (a): Anytime trajectory across t=1,2,3,6 (3-bench macro, n=846)
    style_ax(ax1, "y")
    ts = [1, 2, 3, 6]
    keys_t = ["ndcg_t1", "ndcg_t2", "ndcg_t3", "ndcg_t6"]
    fixed_v = ms["fixed_b0"]["macro"]["ndcg20"] * 100.0
    ax1.axhline(fixed_v, color=PAL["green"], ls="--", lw=1.05, label=f"Fixed ({fixed_v:.2f})")

    curves = [
        ("full_sac_b6", "SaC (Ours)", PAL["navy"], "o", "-", 1.5, PAL["navy"]),
        ("full_sac_naive_b6", "Minimal prompt", PAL["midnavy"], "o", "--", 1.25, "#FFFFFF"),
        ("dag_sac_b6", "DAG-SaC", PAL["purple"], "s", "--", 1.25, PAL["purple"]),
        ("react_par_b6", "ReAct-Par", PAL["amber"], "^", "-.", 1.25, PAL["amber"]),
        ("react_b6", "ReAct", PAL["red"], "D", ":", 1.25, PAL["red"]),
    ]
    for mkey, lbl, col, mk, ls, lw, mfc in curves:
        ys = [ms[mkey]["macro"][k] * 100.0 for k in keys_t]
        ax1.plot(ts, ys, marker=mk, ls=ls, lw=lw, color=col, markerfacecolor=mfc,
                 markeredgewidth=0.9, label=lbl, markersize=3.4)

    y_o1 = ms["full_sac_b6"]["macro"]["ndcg_t1"] * 100.0
    y_n1 = ms["full_sac_naive_b6"]["macro"]["ndcg_t1"] * 100.0
    ax1.annotate(f"{y_o1:.2f}", (1, y_o1), textcoords="offset points", xytext=(2, 6),
                 ha="center", fontsize=7.0, color=PAL["navy"])
    ax1.annotate(f"{y_n1:.2f}", (1, y_n1), textcoords="offset points", xytext=(9, -10),
                 ha="left", fontsize=7.0, color=PAL["midnavy"])

    ax1.set_xticks(ts)
    ax1.set_xticklabels(["$t=1$", "$t=2$", "$t=3$", "$t=6$"])
    ax1.set_xlabel("Turn $t$ (before final reranking)")
    ax1.set_ylabel("Three-benchmark nDCG@20 (%)")
    ax1.set_title("(a) Turn-by-turn progress ($n=846$)")
    ax1.set_ylim(21, 70)
    ax1.set_xlim(0.6, 6.35)
    ax1.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.95, edgecolor=PAL["border"],
               borderpad=0.30, labelspacing=0.16, columnspacing=0.75, handlelength=1.55, fontsize=6.8)

    # Panel (b): Clean horizontal bar ablation on STaRK-Prime + STaRK-MAG (n=546)
    style_ax(ax2, "x")
    b2 = ("stark_prime", "stark_mag")
    def m2(mkey):
        return np.mean([ms[mkey]["benchmark"][b]["ndcg20"] * 100.0 for b in b2])

    base_v = round(m2("full_sac_b6"), 2)
    items = [
        ("SaC (Ours)", round(m2("full_sac_b6"), 2), PAL["navy"], True),
        ("Minimal prompt", round(m2("full_sac_naive_b6"), 2), PAL["midnavy"], False),
        ("DAG-SaC", round(m2("dag_sac_b6"), 2), PAL["purple"], False),
        ("ReAct-Par", round(m2("react_par_b6"), 2), PAL["amber"], False),
        ("ReAct", round(m2("react_b6"), 2), PAL["red"], False),
        ("No graph joins", round(m2("full_sac_no_graph_b6"), 2), PAL["slate"], False),
    ]
    # Plot top-to-bottom
    items_rev = list(reversed(items))
    ys = np.arange(len(items_rev))
    bars = ax2.barh(
        ys, [v for _, v, _, _ in items_rev],
        color=[c for _, _, c, _ in items_rev],
        edgecolor="#2B2B2B", linewidth=0.55, height=0.58,
    )
    for bar, (_, v, _, is_ref) in zip(bars, items_rev):
        delta = v - base_v
        sign_str = f"+{delta:.2f}" if delta >= 0 else f"\u2212{abs(delta):.2f}"
        txt = f"{v:.2f}" if is_ref else f"{v:.2f} ({sign_str})"
        ax2.text(v + 1.0, bar.get_y() + bar.get_height() / 2.0, txt,
                 ha="left", va="center", fontsize=6.9, color="#1A1A1F")

    ax2.set_yticks(ys)
    ax2.set_yticklabels([l for l, _, _, _ in items_rev], fontsize=7.2)
    ax2.set_xlabel("Two-benchmark STaRK nDCG@20 (%)")
    ax2.set_title("(b) Component ablation ($n=546$)")
    ax2.set_xlim(0, 86)

    fig.tight_layout(w_pad=1.5)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig2_ablation_anytime.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig0_paradigm_trace()
    make_fig1_budget_pareto()
    make_fig2_ablation_anytime()
    print("Generated clean IEEEtran figures:", sorted(p.name for p in OUT.glob("fig*.pdf")))
