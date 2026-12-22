"""Figures and tables for the paper, drawn from the saved LDA results.

Used by notebooks/modelling/lda_06_paper_outputs.ipynb. As in src/topics.py, these functions
compute nothing new about the model: they take results the LDA notebooks saved (or recomputed
exactly as those notebooks did), and turn them into figures (PDF) and LaTeX tables (booktabs).

Style, for every figure:
  - A4 article sizes: FULL_WIDTH (6.3 in) or HALF_WIDTH (3.1 in), saved at that size, so the PDF
    is included in LaTeX without scaling and its fonts stay 8-9 pt;
  - no titles inside figures (the LaTeX caption is the title), light grid, thin lines, ~5 pt markers;
  - one accent colour for marks (src.topics.ACCENT), one hue (Blues, light to dark) for heatmaps,
    with values written in the cells; verdicts are always written as text, never colour alone.

Every table file holds only the tabular (or tabularx) environment, ready for \\input{} inside a
table float whose caption and label live in paper/figures_and_tables.tex.
"""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from src.topics import INK, INK_2, ACCENT, TRADITIONS

# ---------------------------------------------------------------- style
FULL_WIDTH, HALF_WIDTH = 6.3, 3.1      # inches: A4, 2.5 cm margins
GRID, AXIS = "#e7e7e7", "#c2c2c2"      # hairline grid, axis lines
CMAP = "Blues"                         # one hue, light to dark, for every heatmap
DARK_CELL = 0.6                        # cells darker than this share of the scale get white text

TRADITION_ORDER = TRADITIONS["christian"] + TRADITIONS["muslim"]
TRADITION_LABELS = {t: t.capitalize() for t in TRADITION_ORDER}
RELIGION_LABELS = {"christian": "Christian", "muslim": "Muslim", "shared": "shared"}
COLLECTION_LABELS = {"crane": "Crane", "grimm": "Grimm", "jacobs": "Jacobs", "lane": "Lane",
                     "lang": "Lang", "tibbitts": "Tibbitts", "kunos_a": "Kunos (Bain)",
                     "kunos_b": "Kunos"}
CHECK_LABELS = {"seeds": "Seeds", "K=10": "K = 10", "K=14": "K = 14", "chunks": "Chunks",
                "balanced": "Balanced", "no religious words": "No religious words"}


def set_style():
    """Matplotlib settings shared by every paper figure (fonts 8-9 pt, thin lines, light grid)."""
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.titlesize": 9,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 0, "lines.linewidth": 1.0,
        "lines.markersize": 5, "figure.dpi": 130, "savefig.dpi": 300,
        "pdf.fonttype": 42,     # embed TrueType fonts: text stays text in the PDF
        "figure.constrained_layout.use": False,
    })


def save_figure(fig, path):
    """Save at the figure's own size (no tight bbox), so it can be included unscaled."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path


# ---------------------------------------------------------------- reading settings from notebooks
def notebook_assignment(path, name):
    """The literal value assigned to `name` in a notebook's code cells (dict, list or set).

    Reads the notebook as written, so the paper's appendix lists are exactly those the analysis
    used, without copying them by hand. Lines starting with % or ! (magics) are skipped."""
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "\n".join(line for line in "".join(cell["source"]).splitlines()
                           if not line.lstrip().startswith(("%", "!")))
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
                return ast.literal_eval(node.value)
    raise KeyError(f"{name} is not assigned in {path}")


# ---------------------------------------------------------------- LaTeX helpers
_LATEX = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$", "{": r"\{", "}": r"\}",
          "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\\": r"\textbackslash{}",
          "−": "$-$", "α": r"$\alpha$", "–": "--", "→": r"$\rightarrow$"}


def tex(text):
    """Escape a plain string for LaTeX (%, &, _ and the other special characters)."""
    return "".join(_LATEX.get(ch, ch) for ch in str(text))


def num(x, digits=1):
    """A number with a true minus sign; -0.0 is written as 0.0."""
    s = f"{x:.{digits}f}"
    if s.lstrip("-").strip("0.") == "":
        s = s.lstrip("-")
    return s.replace("-", "−")


def with_ci(diff, low, high, digits=1):
    return f"{num(diff, digits)} [{num(low, digits)}, {num(high, digits)}]"


class Raw(str):
    """A table cell that is already LaTeX: write_table does not escape it."""


def two_lines(top, bottom, align="r"):
    """A cell on two lines (plain text, escaped), aligned with the first line of its row."""
    return Raw(stacked(tex(top), tex(bottom), align=align, pos="t"))


def ci_cell(diff, low, high, digits=1):
    """Difference over its CI, for narrow tables."""
    return two_lines(num(diff, digits), f"[{num(low, digits)}, {num(high, digits)}]")


def verdict_text(verdict):
    """Verdict as written in the paper: religions capitalised, the other verdicts as defined."""
    return RELIGION_LABELS.get(verdict, verdict)


def topic_label(number, names):
    return f"{number}: {names[str(number)]}"


def write_table(path, colspec, header, body, tabularx=False):
    """Write a booktabs table: header and body are lists whose items are either a list of cells
    (plain text, escaped here) or a string (a raw LaTeX line such as a panel heading)."""
    def line(item):
        return item if isinstance(item, str) else " & ".join(c if isinstance(c, Raw) else tex(c) for c in item) + r" \\"
    env = "tabularx" if tabularx else "tabular"
    begin = rf"\begin{{tabularx}}{{\textwidth}}{{{colspec}}}" if tabularx else rf"\begin{{tabular}}{{{colspec}}}"
    lines = ["% generated by notebooks/modelling/lda_06_paper_outputs.ipynb: do not edit by hand",
             begin, r"\toprule", *map(line, header), r"\midrule", *map(line, body),
             r"\bottomrule", rf"\end{{{env}}}"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def stacked(*lines, align="c", pos="b"):
    """Text on several lines (a nested tabular; lines are raw LaTeX). pos="b" aligns its last line
    with the row (for headers), pos="t" its first line (for body cells)."""
    return rf"\begin{{tabular}}[{pos}]{{@{{}}{align}@{{}}}}" + r" \\{} ".join(lines) + r"\end{tabular}"   # {} stops "\\ [" reading [ as a length


def panel(title, n_cols):
    """A panel heading row inside a table."""
    return rf"\multicolumn{{{n_cols}}}{{@{{}}l}}{{\textit{{{tex(title)}}}}} \\"


# ---------------------------------------------------------------- table 1: corpus
def _median(x):
    return f"{x:.0f}" if float(x).is_integer() else f"{x:.1f}"


def corpus_table(tales, lengths, path):
    """Tales, median tokens and share of all tokens, per tradition (tale_lengths.csv) and, where a
    tradition has several collections, per collection (counted from tokens.csv)."""
    total = tales["n_tokens"].sum()
    header = [["Tradition", "Collection", "Tales", "Median tokens", "Share of tokens (%)"]]
    body, display = [], []
    for religion in ("christian", "muslim"):
        body.append(panel(RELIGION_LABELS[religion], 5))
        for tradition in TRADITIONS[religion]:
            row = lengths.loc[(religion, tradition)]
            sub = tales[tales["tradition"] == tradition]
            sources = sub["source"].value_counts().index.tolist()
            trad_cells = [int(row["tales"]), _median(row["tokens_median"]),
                          f"{100 * row['share_of_all_tokens']:.1f}"]
            if len(sources) == 1:
                cells = [TRADITION_LABELS[tradition], COLLECTION_LABELS[sources[0]], *trad_cells]
                body.append(cells)
                display.append([RELIGION_LABELS[religion], *cells])
                continue
            for i, source in enumerate(sources):
                s = sub[sub["source"] == source]
                cells = [TRADITION_LABELS[tradition] if i == 0 else "", COLLECTION_LABELS[source],
                         len(s), _median(s["n_tokens"].median()), f"{100 * s['n_tokens'].sum() / total:.1f}"]
                body.append(cells)
                display.append([RELIGION_LABELS[religion], *cells])
            cells = ["", f"All {TRADITION_LABELS[tradition]}", *trad_cells]
            body.append(" & ".join([tex(cells[0]), rf"\textit{{{tex(cells[1])}}}",
                                    *[rf"\textit{{{c}}}" for c in cells[2:]]]) + r" \\")
            display.append([RELIGION_LABELS[religion], *cells])
    cells = ["All", "", len(tales), _median(tales["n_tokens"].median()),
             f"{100 * lengths['tokens_total'].sum() / total:.1f}"]
    body += [r"\midrule", cells]
    display.append(["", *cells])
    write_table(path, "llrrr", header, body)
    return pd.DataFrame(display, columns=["Religion", *header[0]])


# ---------------------------------------------------------------- table 2: prior alpha
def alpha_table(results, path):
    """Mean (SD) over seeds of each measure, for each alpha (sweep_alpha_k*.csv)."""
    k = int(results["k"].iloc[0])
    measures = {"coherence": 3, "diversity": 3, "stability": 3, "perplexity": 1}
    order = [a for a in ["0.05", "1/K", "0.5", "1.0"] if a in set(results["alpha"].astype(str))]
    grouped = results.assign(alpha=results["alpha"].astype(str)).groupby("alpha")
    header = [r"Prior $\alpha$ & Coherence (NPMI) & Diversity & Stability & Perplexity \\"]
    body, display = [], []
    for alpha in order:
        g = grouped.get_group(alpha)
        label = f"1/K = {1 / k:.2f}" if alpha == "1/K" else alpha
        cells = [label] + [f"{num(g[m].mean(), d)} ({g[m].std():.{d}f})" for m, d in measures.items()]
        body.append(cells)
        display.append(cells)
    write_table(path, "lrrrr", header, body)
    return pd.DataFrame(display, columns=["alpha", "coherence", "diversity", "stability", "perplexity"])


# ---------------------------------------------------------------- table 3: topics
def topics_table(profile, stability, names, path):
    """Number, name, top 8 words, kind, main collection and its share, Muslim share, stability."""
    header = [r"\# & Topic & Top 8 words & Kind & " + stacked("Main", "collection", align="l") + " & "
              + stacked("Its", r"share (\%)", align="r") + " & " + stacked("Muslim", r"share (\%)", align="r")
              + r" & Stab. \\"]
    body, display = [], []
    for t, row in profile.reset_index(drop=True).iterrows():
        cells = [t, names[str(t)], row["top_words"], row["kind"], COLLECTION_LABELS[row["main_source"]],
                 f"{100 * row['main_source_share']:.0f}", f"{100 * row['muslim_share']:.0f}", f"{stability[t]:.2f}"]
        body.append(cells)
        display.append(cells)
    write_table(path, r"@{}r>{\raggedright\arraybackslash}p{2.9cm}>{\raggedright\arraybackslash}Xl"
                      r">{\raggedright\arraybackslash}p{1.45cm}rrr@{}", header, body, tabularx=True)
    return pd.DataFrame(display, columns=["#", "topic", "top 8 words", "kind", "main collection",
                                          "its share (%)", "Muslim share (%)", "stability"])


# ---------------------------------------------------------------- table 4: religions compared
def _tradition_header(first, last, extra_left=1):
    """Two header lines: Christian / Muslim over their traditions, then the tradition names."""
    c0 = extra_left + 1
    top = (" & " * extra_left + r"\multicolumn{3}{c}{Christian} & \multicolumn{2}{c}{Muslim}"
           + " & " * len(last) + r" \\")
    rule = rf"\cmidrule(lr){{{c0}-{c0 + 2}}}\cmidrule(lr){{{c0 + 3}-{c0 + 4}}}"
    last = [Raw(stacked("Difference", r"[95\% CI]", align="r")) if c == "Difference [95% CI]" else c for c in last]
    names = [*first, *[TRADITION_LABELS[t] for t in TRADITION_ORDER], *last]   # a list: escaped by write_table
    return [top, rule, names]


def religion_table(comparison, path):
    """Share per tradition (%), Muslim - Christian difference with 95% CI, pairs clear, verdict."""
    last = ["Difference [95% CI]", "Pairs", "Verdict"]
    header = _tradition_header(["Topic"], last)
    body, display = [], []
    for name, row in comparison.iterrows():
        diff = [100 * row[c] for c in ("difference", "ci_low", "ci_high")]
        cells = [name, *[num(100 * row[t]) for t in TRADITION_ORDER], with_ci(*diff),
                 row["pairs_clear"], verdict_text(row["verdict"])]
        display.append(cells)
        body.append([*cells[:6], ci_cell(*diff), *cells[7:]])
    write_table(path, r"@{}>{\raggedright\arraybackslash}Xrrrrrrc>{\raggedright\arraybackslash}p{1.5cm}@{}", header, body, tabularx=True)
    return pd.DataFrame(display, columns=["topic", *[TRADITION_LABELS[t] for t in TRADITION_ORDER], *last])


# ---------------------------------------------------------------- table 5: checks
def check_agreement(runs, main_verdict):
    """For one check: per topic, runs agreeing with the main verdict, runs where the topic was found,
    and the number of runs. runs: the check_*.csv table (one row per topic and run)."""
    runs = runs.assign(main=runs.index.map(main_verdict))
    g = runs.groupby(level=0, sort=False)
    return pd.DataFrame({"same": g.apply(lambda d: int((d["verdict"] == d["main"]).sum())),
                         "found": g.apply(lambda d: int((d["verdict"] != "not found").sum())),
                         "runs": g.size()}).reindex(main_verdict.index)


def checks_table(summary, agreement, path):
    """checks_summary.csv, with agreement among the runs where the topic was found in brackets.
    agreement: check label (as in checks_summary.csv) -> output of check_agreement."""
    labels = list(CHECK_LABELS)
    header = [r"Topic & Main verdict & Seeds & $K=10$ & $K=14$ & Chunks & Balanced & "
              + stacked("No religious", "words") + r" & Robust \\"]
    body, display = [], []
    for name, row in summary.iterrows():
        cells, latex = [name, verdict_text(row["main verdict"])], [name, verdict_text(row["main verdict"])]
        for c in labels:
            a = agreement[c].loc[name]
            cells.append(f"{a['same']}/{a['runs']} ({a['same']}/{a['found']})")
            latex.append(two_lines(f"{a['same']}/{a['runs']}", f"({a['same']}/{a['found']})", align="c"))
        cells.append("yes" if row["robust"] else "no")
        body.append([*latex, cells[-1]])
        display.append(cells)
    write_table(path, r"@{}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}p{1.5cm}cccccccc@{}",
                header, body, tabularx=True)
    return pd.DataFrame(display, columns=["topic", "main verdict", *[CHECK_LABELS[c] for c in labels], "robust"])


# ---------------------------------------------------------------- table 6: themes
def themes_table(comparison, uses, path):
    """Expected side, mean per tradition (per 1,000 tokens), difference with CI, pairs clear,
    verdict, supported, and the total uses of each list in the corpus."""
    last = ["Difference [95% CI]", "Pairs", "Verdict", "Supp.", "Uses"]
    header = _tradition_header(["Theme", "Expected"], last, extra_left=2)
    body, display = [], []
    for name, row in comparison.iterrows():
        diff = [row[c] for c in ("difference", "ci_low", "ci_high")]
        cells = [name, verdict_text(row["expected"]), *[num(row[t], 2) for t in TRADITION_ORDER],
                 with_ci(*diff, 2), row["pairs_clear"],
                 verdict_text(row["verdict"]), "yes" if row["supported"] else "no", f"{uses[name]:,}"]
        display.append(cells)
        body.append([*cells[:7], ci_cell(*diff, 2), *cells[8:]])
    write_table(path, r"@{}>{\raggedright\arraybackslash}Xlrrrrrrc>{\raggedright\arraybackslash}p{1.5cm}cr@{}",
                header, body, tabularx=True)
    return pd.DataFrame(display, columns=["theme", "expected",
                                          *[TRADITION_LABELS[t] for t in TRADITION_ORDER], *last])


# ---------------------------------------------------------------- table 7: word lists (appendix)
def word_lists_table(themes, religious, same_meaning, extra_stop_words, generic_words, path):
    """The word lists behind the analysis, one panel each."""
    header = [["List", "Words"]]
    body, display = [], []

    def add(section, label, words):
        body.append([label, words])
        display.append([section, label, words])

    section = "A. Theme word lists (lda_03_themes)"
    body.append(panel(section, 2))
    for name, (side, words) in themes.items():
        add(section, f"{name} ({verdict_text(side)})", ", ".join(words))
    section = "B. Religious words removed in the check (lda_04_checks)"
    body.append(panel(section, 2))
    add(section, f"{len(religious)} words", ", ".join(sorted(religious)))
    section = "C. One word per meaning, SAME_MEANING (tokens.ipynb)"
    body.append(panel(section, 2))
    targets = {}
    for source, target in same_meaning.items():
        targets.setdefault(target, []).append(source)
    add(section, f"{len(same_meaning)} words → {len(targets)}",
        "; ".join(f"{', '.join(sources)} → {target}" for target, sources in targets.items()))
    section = "D. Extra stop words, EXTRA_STOP_WORDS (tokens.ipynb)"
    body.append(panel(section, 2))
    add(section, f"{len(extra_stop_words)} words", ", ".join(sorted(extra_stop_words)))
    section = "E. Generic words removed before fitting (lda_settings.json)"
    body.append(panel(section, 2))
    add(section, f"{len(generic_words)} words", ", ".join(generic_words))
    write_table(path, r"@{}>{\raggedright\arraybackslash}p{3.6cm}>{\raggedright\arraybackslash}X@{}",
                header, body, tabularx=True)
    return pd.DataFrame(display, columns=["panel", "list", "words"])


# ---------------------------------------------------------------- table 8: separate models
def separate_models_table(tables, path):
    """Each side's topics: distinctive words, best match on the other side and its similarity,
    closest joint topic, its similarity and its verdict (by_religion_*.csv)."""
    header = [r"Topic & Distinctive words & " + stacked("Best match", "other side", align="l")
              + r" & Sim. & Closest joint topic & Sim. & Joint verdict \\"]
    body, display = [], []
    for religion, t in tables.items():
        body.append(panel(f"{RELIGION_LABELS[religion]} model", 7))
        for name, row in t.iterrows():
            cells = [name, row["distinctive_words"], row["best match other side"], num(row["similarity"], 2),
                     row["closest joint topic"], num(row["joint similarity"], 2),
                     verdict_text(row["joint verdict"])]
            body.append(cells)
            display.append([RELIGION_LABELS[religion], *cells])
    write_table(path, r"@{}l>{\raggedright\arraybackslash}Xcr>{\raggedright\arraybackslash}Xr"
                      r">{\raggedright\arraybackslash}p{1.45cm}@{}", header, body, tabularx=True)
    return pd.DataFrame(display, columns=["side", "topic", "distinctive words", "best match", "similarity",
                                          "closest joint topic", "joint similarity", "joint verdict"])


# ---------------------------------------------------------------- figures
def figure_k_sweep(results, chosen_k, path):
    """Coherence, diversity and stability against K: mean +- SD over seeds, three panels."""
    measures = {"coherence": "Coherence (NPMI)", "diversity": "Diversity", "stability": "Stability"}
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, 1.9), layout="constrained")
    for ax, (measure, label) in zip(axes, measures.items()):
        g = results.groupby("k")[measure].agg(["mean", "std"])
        ax.axvline(chosen_k, color=INK_2, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.errorbar(g.index, g["mean"], yerr=g["std"], color=ACCENT, lw=1, elinewidth=0.6, capsize=0,
                    marker="o", ms=4, mfc=ACCENT, mec="white", mew=0.5, zorder=3)
        ax.set_xlabel("Number of topics $K$")
        ax.set_ylabel(label)
        ax.set_xticks(range(5, 21, 5))
        ax.set_xlim(4.3, 20.7)
        ax.grid(axis="x", visible=False)
    axes[0].annotate(f"$K$ = {chosen_k}", (chosen_k, 1), xycoords=("data", "axes fraction"),
                     xytext=(3, -2), textcoords="offset points", ha="left", va="top", fontsize=8, color=INK_2)
    save_figure(fig, path)
    return fig


def _heatmap(ax, values, vmax, digits, bold=None):
    """One-hue heatmap with each value written in its cell (white on dark cells)."""
    shade = np.clip(values, 0, None) / vmax
    ax.imshow(shade, cmap=CMAP, vmin=0, vmax=1, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            strong = bold is not None and bold[i, j]
            ax.text(j, i, num(values[i, j], digits), ha="center", va="center", fontsize=8,
                    color="white" if shade[i, j] > DARK_CELL else INK, fontweight="bold" if strong else "normal")
            if strong:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.0))
    ax.grid(False)
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def figure_tradition_heatmap(comparison, path):
    """Topics x traditions: mean share of a tale (%), one colour scale for all cells."""
    values = 100 * comparison[TRADITION_ORDER].to_numpy()
    n = len(values)
    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 0.23 * n + 0.75), layout="constrained")
    _heatmap(ax, values, vmax=values.max(), digits=1)
    ax.set_xticks(range(len(TRADITION_ORDER)), [TRADITION_LABELS[t] for t in TRADITION_ORDER])
    ax.xaxis.tick_top()
    ax.set_yticks(range(n), comparison.index)
    ax.axvline(2.5, color="white", lw=4)
    for label, centre in (("Christian", 1), ("Muslim", 3.5)):
        ax.annotate(label, (centre, 1), xycoords=("data", "axes fraction"), xytext=(0, 14),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, color=INK)
    save_figure(fig, path)
    return fig


def figure_difference(labels, diff, low, high, columns, offsets, xlabel, path):
    """Muslim - Christian difference with its 95% CI, one row per item, first item at the top.
    columns: header -> texts written at the right of each row (e.g. the verdict); offsets: their
    x positions in points from the right edge of the plot."""
    n = len(labels)
    y = np.arange(n)[::-1]
    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 0.22 * n + 0.75), layout="constrained")
    ax.axvline(0, color=INK_2, lw=0.6, zorder=1)
    ax.hlines(y, low, high, color=ACCENT, lw=1.2, zorder=2)
    ax.plot(diff, y, "o", ms=5, color=ACCENT, mec="white", mew=0.6, zorder=3)
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.6, n - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    for (header, texts), offset in zip(columns.items(), offsets):
        ax.annotate(header, (1, n - 0.4), xycoords=("axes fraction", "data"), xytext=(offset, 2),
                    textcoords="offset points", ha="left", va="bottom", fontsize=8, color=INK_2,
                    annotation_clip=False)
        for yi, t in zip(y, texts):
            ax.annotate(t, (1, yi), xycoords=("axes fraction", "data"), xytext=(offset, 0),
                        textcoords="offset points", ha="left", va="center", fontsize=8, color=INK,
                        annotation_clip=False)
    save_figure(fig, path)
    return fig


def figure_similarity(sim, row_labels, col_labels, threshold, path):
    """Christian topics (rows) x Muslim topics (columns): centred cosine similarity. Negative values
    are shaded as 0; pairs at or above the threshold are bold and outlined."""
    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 0.27 * len(row_labels) + 1.5), layout="constrained")
    _heatmap(ax, sim, vmax=1.0, digits=2, bold=sim >= threshold)
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(row_labels)), row_labels)
    save_figure(fig, path)
    return fig
