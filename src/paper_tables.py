"""Generate the paper's result tables, numbers and figure from the stored evaluation results.

Run: python src/paper_tables.py
Writes tables/neh_gap_{tl,vrf}.tex, tables/times_{tl,vrf}.tex and tables/numbers.tex (macros quoted in the text).
"""

import itertools
from collections import defaultdict

MODELS = {
    "pfsnet20_bn_rl": "${\\rm PFSNET}_{m=20, \\rm BN}$",
    "pfsnet20_bn_rl_at": "${\\rm PFSNET}_{m=20, \\rm AT}$",
    "pfsnet20_ln_rl": "${\\rm PFSNET}_{m=20, \\rm LN}$",
    "pfsnetgen_bn_rl": "${\\rm PFSNET}_{\\rm gen, \\rm BN}$",
    "pfsnetgen_bn_rl_at": "${\\rm PFSNET}_{\\rm gen, \\rm AT}$",
    "pfsnetgen_ln_rl": "${\\rm PFSNET}_{\\rm gen, \\rm LN}$",
}

# Li et al. (arXiv:2210.17178, cited as novy_good_2024_gnn), Table 2, imitation learning model, gap to NEH (%)
LI_GAP = {
    ("tl", 50, 5): 12.8, ("tl", 100, 5): 12.3, ("tl", 100, 20): 12.5, ("tl", 200, 20): 10.7,
    ("tl", 500, 20): 9.4, ("vrf", 600, 20): 9.1, ("vrf", 700, 20): 9.5, ("vrf", 800, 20): 8.2,
}

# known optimal makespans of the Taillard instances with m = 5 (ta001-010, ta031-040, ta061-070)
TAILLARD_OPT = {
    20: [1278, 1359, 1081, 1293, 1235, 1195, 1234, 1206, 1230, 1108],
    50: [2724, 2834, 2621, 2751, 2863, 2829, 2725, 2683, 2552, 2782],
    100: [5493, 5268, 5175, 5014, 5250, 5135, 5246, 5094, 5448, 5322],
}

# Xu et al. (fs_transformer), gap to the optimum (%) per Taillard instance with m = 5,
# in the order ta001-010, ta031-040, ta061-070 (= the order of our instances of that size)
XU_GAP_OPT = {
    20: [6.03, 4.71, 7.49, 9.82, 6.15, 5.02, 7.26, 6.72, 13.09, 11.37],
    50: [0.88, 3.71, 2.1, 4.03, 1.68, 5.55, 3.78, 2.42, 3.76, 1.98],
    100: [4.64, 1.65, 1.6, 1.64, 3.31, 2.16, 0.67, 3.44, 2.68, 1.33],
}

DATASET_NAMES = {"tl": "Taillard", "vrf": "VRF"}
# instance sizes per table block and font size per dataset; VRF fits 8 (one machine count per block) in \\small
MAX_COLS = {"tl": 7, "vrf": 8}
FONT = {"tl": None, "vrf": "\\small"}


def gap(c, c_ref):
    return (c - c_ref) / c_ref * 100.0


def xu_gap_to_neh(gap_opt, c_opt, c_neh):
    """Xu et al. report the gap to the optimum; their makespan is c_opt * (1 + gap), compared to NEH."""
    return gap(c_opt * (1 + gap_opt / 100.0), c_neh)


def pack_columns(group_sizes, max_cols):
    """Split consecutive column groups (one per machine count) into the fewest blocks of at most
    max_cols columns. Blocks break between groups when that is enough, otherwise into equal parts.
    Returns per block a list of (group index, number of its columns)."""
    total = sum(group_sizes)
    n_blocks = -(-total // max_cols)
    bounds = list(itertools.accumulate(group_sizes))[:-1]
    for cut in itertools.combinations(bounds, n_blocks - 1):
        edges = [0, *cut, total]
        if all(b - a <= max_cols for a, b in zip(edges, edges[1:])):
            break
    else:
        step = -(-total // n_blocks)
        edges = [*range(0, total, step), total]
    owner = [g for g, size in enumerate(group_sizes) for _ in range(size)]
    return [[(g, len(list(c))) for g, c in itertools.groupby(owner[a:b])] for a, b in zip(edges, edges[1:])]


def results_table_latex(blocks, caption, label, bold=True, fmt="{:.2f}", font=None):
    """One table: one full-width tabular per block,
    blocks = (title, header groups = (label, column labels), groups of rows = (name, values)),
    a rule between the groups of rows.

    Values are None where there is no result ("--"), a number, or (number, spread) shown as the number
    with "+- spread" small below it (needs the makecell package);
    rows and groups without any result are left out.
    With bold, the smallest value of each column of a block is bold (all of them on a tie).
    """

    def value(v):
        return v[0] if isinstance(v, tuple) else v

    lines = ["\\begin{table}[H]", "\\centering", *([font] if font else []), f"\\caption{{{caption}}}", f"\\label{{{label}}}"]
    for k, (title, header, groups) in enumerate(blocks):
        cols = [c for _, cs in header for c in cs]
        groups = [g for g in ([r for r in g if any(v is not None for v in r[1])] for g in groups) if g]
        rows = [r for g in groups for r in g]
        best = [min((value(r[1][j]) for r in rows if r[1][j] is not None), default=None) for j in range(len(cols))]
        spans, start = [], 2
        for _, cs in header:
            spans.append((start, start + len(cs) - 1))
            start += len(cs)
        if k:
            lines.append("\\par\\vspace{1em}")
        lines += [
            f"\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep{{\\fill}}}}l{'r' * len(cols)}}}",
            "\\toprule",
            " & ".join([f"\\textbf{{{title}}}", *(f"\\multicolumn{{{len(cs)}}}{{c}}{{\\textbf{{{g}}}}}" for g, cs in header)]) + " \\\\",
            " ".join(f"\\cmidrule(lr){{{a}-{b}}}" for a, b in spans),
            " & ".join(["$n$", *(f"\\textbf{{{c}}}" for c in cols)]) + " \\\\",
        ]
        for g in groups:
            lines.append("\\midrule")
            for name, vals in g:
                cells = []
                for j, v in enumerate(vals):
                    if v is None:
                        cells.append("--")
                        continue
                    c = fmt.format(value(v))
                    if bold and value(v) == best[j]:
                        c = f"\\textbf{{{c}}}"
                    if isinstance(v, tuple):
                        # spread small below the value, so the columns stay as narrow as without it
                        c = f"\\makecell[r]{{{c}\\\\[-2pt] {{\\scriptsize $\\pm$ {fmt.format(v[1])}}}}}"
                    cells.append(c)
                has_spread = any(isinstance(v, tuple) for v in vals)
                lines.append(" & ".join([name, *cells]) + (" \\\\[2pt]" if has_spread else " \\\\"))
        lines += ["\\bottomrule", "\\end{tabular*}"]
    lines += ["\\end{table}", ""]
    return "\n".join(lines)


def mean(xs):
    return sum(xs) / len(xs)


def collect():
    """Per size (dataset, n, m): lists of per-instance gaps to NEH, model times and spreads of the candidates."""
    from tools import load_eval_test_case_results

    gaps = defaultdict(lambda: defaultdict(list))
    times = defaultdict(lambda: defaultdict(list))
    # spread of best of 64: standard deviation of the gap over the 64 candidates of an instance
    spreads = defaultdict(lambda: defaultdict(list))
    for dataset, file in [("tl", "evalg64_taillard"), ("vrf", "evalg64_VRF_large")]:
        tc, results, _ = load_eval_test_case_results(file)
        seen = defaultdict(int)  # position of the instance within its size, for Xu et al.
        for i, result in enumerate(results):
            size = (dataset, tc[i].shape[1], tc[i].shape[2])
            k = seen[size]
            seen[size] += 1
            c_neh = float(result.neh_pfssil.l.mean())
            for name in MODELS:
                res = getattr(result, name, None)
                if res is not None:
                    gaps[size][name].append(gap(float(res.l.mean()), c_neh))
                    times[size][name].append(float(res.times))
                    spreads[size][name].append(float(res.l_candidates.std()) / c_neh * 100.0)
            if dataset == "tl" and size[2] == 5:
                gaps[size]["xu"].append(xu_gap_to_neh(XU_GAP_OPT[size[1]][k], TAILLARD_OPT[size[1]][k], c_neh))
    for size, g in LI_GAP.items():
        gaps[size]["li"] = [g]
    return gaps, times, spreads


def main():
    from tools import get_project_root_dir

    gaps, times, spreads = collect()
    sizes = sorted(times, key=lambda s: (s[0] != "tl", s[2], s[1]))

    def mean_or_none(d, name):
        return mean(d[name]) if d.get(name) else None

    names = {**MODELS, "li": "Results from \\cite{novy_good_2024_gnn}", "xu": "Results from \\cite{fs_transformer}"}
    # row order of the methods
    models = ["pfsnetgen_bn_rl", "pfsnetgen_bn_rl_at", "pfsnetgen_ln_rl", "pfsnet20_bn_rl", "pfsnet20_bn_rl_at", "pfsnet20_ln_rl"]

    def tables(d, literature, what, label, caption, bold=True, spread=None):
        """One table per dataset, one block per machine count, rows = methods, columns = instance sizes."""
        out = {}  # one table per dataset, each its own file so the text can place them separately
        for ds, ds_name in DATASET_NAMES.items():
            machines = sorted({s[2] for s in sizes if s[0] == ds})
            by_m = [[s for s in sizes if s[0] == ds and s[2] == m] for m in machines]
            blocks, taken = [], [0] * len(machines)
            for block in pack_columns([len(c) for c in by_m], MAX_COLS[ds]):
                header, cols = [], []
                for g, count in block:
                    part = by_m[g][taken[g] : taken[g] + count]
                    taken[g] += count
                    header.append((f"$m={machines[g]}$", [str(s[1]) for s in part]))
                    cols += part
                def cell(s, n):
                    v = mean_or_none(d[s], n)
                    sp = mean_or_none(spread[s], n) if spread else None
                    return v if v is None or sp is None else (v, sp)

                groups = [[(names[n], [cell(s, n) for s in cols]) for n in g] for g in [literature, models]]
                blocks.append((ds_name, header, groups))
            out[ds] = results_table_latex(blocks, caption=f"{what} on the {ds_name} instances. {caption}",
                                          label=f"{label}_{ds}", bold=bold, font=FONT[ds])
        return out

    neh_gap = tables(
        gaps, ["li", "xu"], "Mean gap (\\%) to NEH", "tab:neh_gap",
        "Best in bold; $\\pm$: standard deviation over the 64 candidates.",
        spread=spreads,
    )
    times_tex = tables(
        times, [], "Mean inference time (s) per instance", "tab:times",
        "64 candidate solutions on the GPU.", bold=False,
    )

    def avg_gap(name, over):
        return mean([mean(gaps[s][name]) for s in over])

    # Xu et al.: best model against theirs, mean over the Taillard sizes with m = 5
    xu_sizes = [s for s in sizes if s[0] == "tl" and s[2] == 5]
    xu_best = min(MODELS, key=lambda n: avg_gap(n, xu_sizes))
    # Li et al.: best model against theirs, mean over their sizes
    li_best = min(MODELS, key=lambda n: avg_gap(n, LI_GAP))
    numbers = "\n".join(
        [
            "% generated by src/paper_tables.py",
            f"\\newcommand{{\\xubestmodel}}{{{MODELS[xu_best]}}}",
            f"\\newcommand{{\\xubestgap}}{{{avg_gap(xu_best, xu_sizes):.2f}}}",
            f"\\newcommand{{\\xugap}}{{{avg_gap('xu', xu_sizes):.2f}}}",
            f"\\newcommand{{\\xudiff}}{{{avg_gap('xu', xu_sizes) - avg_gap(xu_best, xu_sizes):.2f}}}",
            f"\\newcommand{{\\libestmodel}}{{{MODELS[li_best]}}}",
            f"\\newcommand{{\\libestgap}}{{{avg_gap(li_best, LI_GAP):.2f}}}",
            f"\\newcommand{{\\ligap}}{{{avg_gap('li', LI_GAP):.2f}}}",
            # the training size (Taillard n=50, m=20): range of the mean gap of the PFSNET_m=20 and PFSNET_gen models
            *(f"\\newcommand{{\\train{fam}{end}}}{{{f(mean(gaps[('tl', 50, 20)][n]) for n in models if n.startswith(prefix)):.2f}}}"
              for fam, prefix in [("twenty", "pfsnet20"), ("gen", "pfsnetgen")] for end, f in [("min", min), ("max", max)]),
            # mean gap of the PFSNET_gen models over all sizes with m=40 and m=60 (abstract, conclusion)
            *(f"\\newcommand{{\\gen{v}manymachines}}{{{mean([mean(d[n]) for k, d in gaps.items() if k[2] in (40, 60)]):.2f}}}"
              for v, n in [("at", "pfsnetgen_bn_rl_at"), ("bn", "pfsnetgen_bn_rl"), ("ln", "pfsnetgen_ln_rl")]),
            # largest mean gap of any model on any size with the training machine count (m=20)
            f"\\newcommand{{\\twentymaxgap}}{{{max(mean(d[n]) for k, d in gaps.items() if k[2] == 20 for n in models if n in d):.2f}}}",
            # longest mean inference time of a size, quoted as the upper end in the text
            f"\\newcommand{{\\maxtime}}{{{max(mean(v) for d in times.values() for v in d.values()):.2f}}}",
            "",
        ]
    )

    out = get_project_root_dir() / "../tables"
    out.mkdir(exist_ok=True)
    files = {**{f"neh_gap_{ds}": t for ds, t in neh_gap.items()}, **{f"times_{ds}": t for ds, t in times_tex.items()}, "numbers": numbers}
    for name, text in files.items():
        (out / f"{name}.tex").write_text(text)
        print(text)

    figure_models(gaps, get_project_root_dir() / "../figures/models_neh_gap.pdf")


def figure_models(gaps, path):
    """Gap to NEH of all six models against the job count, one panel per dataset and machine count
    (mean over the instances of a size, error bars from seaborn, NEH dashed at 0)."""
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    names = {
        "pfsnet20_ln_rl": "m=20, \\rm LN", "pfsnet20_bn_rl": "m=20, \\rm BN", "pfsnet20_bn_rl_at": "m=20, \\rm AT",
        "pfsnetgen_ln_rl": "\\rm gen, \\rm LN", "pfsnetgen_bn_rl": "\\rm gen, \\rm BN", "pfsnetgen_bn_rl_at": "\\rm gen, \\rm AT",
    }
    # blue for PFSNET_m=20, orange for PFSNET_gen;
    # light = LN, middle = BN, dark = AT
    palette = {}
    for prefix, hue in [("pfsnet20", 150 / 256), ("pfsnetgen", 30 / 256)]:
        palette[f"{prefix}_ln_rl"] = sns.husl_palette(1, h=hue, s=0.95, l=0.80)[0]
        palette[f"{prefix}_bn_rl"] = sns.husl_palette(1, h=hue, s=0.95, l=0.65)[0]
        palette[f"{prefix}_bn_rl_at"] = sns.husl_palette(1, h=hue, s=0.85, l=0.45)[0]
    df = pd.DataFrame(
        [(f"{DATASET_NAMES[ds]}, $m={m}$", (ds != "tl", m), n, name, g)
         for (ds, n, m), d in gaps.items() for name in names for g in d.get(name, [])],
        columns=["panel", "order", "n", "name", "gap"],
    )
    panels = [p for _, p in sorted({(o, p) for p, o in zip(df.panel, df.order)})]

    sns.set_theme(style="darkgrid", rc={"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"]})
    # made at its printed size (text width of the paper, about 4.8 in), so the fonts keep their size
    fig, axes = plt.subplots(2, 3, figsize=(4.8, 3.6))
    for ax, panel in zip(axes.flat, panels):
        sns.pointplot(
            data=df[df.panel == panel], x="n", y="gap", hue="name", hue_order=list(names), palette=palette,
            ax=ax, markersize=2.5, linewidth=0.9, err_kws={"linewidth": 0.9}, legend=False, seed=0,
        )
        ax.axhline(0, color=sns.color_palette("deep")[2], linestyle="--", linewidth=0.8, zorder=1)
        ax.set_title(panel, fontsize=8, pad=3)
        ax.set_xlabel("Job count" if ax in axes[1] else "", fontsize=8)
        ax.set_ylabel("\\textsc{Gap} to NEH (\\%)" if ax in axes[:, 0] else "", fontsize=8)
        ax.tick_params(labelsize=6, pad=1)
        for label in ax.get_xticklabels():
            label.set_rotation(45)
    # matplotlib fills legend columns first: this order gives one row per model family
    order = [n for pair in zip(list(names)[:3], list(names)[3:]) for n in pair]
    handles = [plt.Line2D([], [], color=palette[n], marker="o", markersize=3, linewidth=0.9) for n in order]
    fig.legend(handles, [f"${{\\rm PFSNET}}_{{{names[n]}}}$" for n in order],
               loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1), h_pad=0.6, w_pad=0.4)
    g = fig
    path.parent.mkdir(exist_ok=True)
    g.savefig(path, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close("all")


if __name__ == "__main__":
    main()
