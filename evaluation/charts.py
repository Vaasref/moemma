"""Cumulative divergence curves and split-cell throughput matrices."""
from pathlib import Path
import math
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np

BG = "#101722"
FG = "#ecf2fb"
MUTED = "#a9bed4"
GREEN = "#137364"
PURPLE = "#59458b"
BLUE = "#23588b"
BASE = "#202d44"
COLORS = ("#6ce0bb", "#85b8ff", "#ffcb78", "#fc8c97", "#ce9fff", "#cae674")
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "text.color": FG,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 11})


def color(value, domain, high, lower=False):
    if value is None:
        return BASE
    low, upper = domain
    t = (value-low)/(upper-low) if upper > low else .5
    scale = LinearSegmentedColormap.from_list("cell", [BASE, high])
    return scale(float(1-t if lower else t))


def frame(ax, title, caption, rows, columns):
    ax.set_title(title, loc="left", weight="bold", fontsize=14, pad=26)
    ax.text(0, 1.035, caption, transform=ax.transAxes, fontsize=10, color=MUTED)
    ax.set_xlim(0, len(columns))
    ax.set_ylim(len(rows), 0)
    ax.set_xticks(np.arange(len(columns))+.5, columns)
    ax.set_yticks(np.arange(len(rows))+.5, rows)
    ax.tick_params(length=0, pad=8)
    ax.spines[:].set_visible(False)


def box(ax, x, y, height, shade, text, size, bold=False):
    ax.add_patch(Rectangle((x, y), 1, height, facecolor=shade, edgecolor=BG, linewidth=1.8))
    ax.text(x+.5, y+height/2, text, ha="center", va="center", size=size,
            weight="bold" if bold else "normal")


def system(args, rows):
    panels = {}
    groups = {}
    for row in rows:
        workers = panels.setdefault(row["main"], {})
        workers[row["workers"]] = row["cache_tokens"]
        key = row["main"], row["workers"], row["haste"], row["precision"]
        records = groups.setdefault(key, [])
        records.append(row)
    rates = {}
    domains = [[], []]
    for key, records in groups.items():
        rates[key] = []
        for i, metric in enumerate(("tg", "pp")):
            seconds = 0.
            for record in records:
                seconds += 1/record[metric]
            rate = len(records)/seconds
            rates[key].append(rate)
            domains[i].append(rate)
    width = 1 if len(panels) == 1 else 2
    height = math.ceil(len(panels)/width)
    max_rows = 0
    longest = 0
    for workers in panels.values():
        max_rows = max(max_rows, len(workers))
        for name in workers:
            longest = max(longest, len(name))
    fig, grid = plt.subplots(height, width, squeeze=False, layout="constrained",
                             figsize=(width*(7.6+longest*.086), 1.5+height*(2+max_rows*.84)))
    layout = fig.get_layout_engine()
    layout.set(w_pad=.28, h_pad=.32)
    model = Path(args.model).name
    passes = "1 pass" if args.passes == 1 else f"{args.passes} passes"
    fig.suptitle(f"{model}   /   Worker throughput\n{args.prompt_tokens:,} prompt  ·  {args.tokens} generated  ·  "
                 f"{passes}  ·  {args.drafts} drafts", fontsize=15, weight="bold")
    for ax in grid.flat:
        ax.set_visible(False)
    for index, (main, workers) in enumerate(panels.items()):
        ax = grid.flat[index]
        ax.set_visible(True)
        names = []
        for label, size in workers.items():
            names.append(f"{label}  ·  {size:,}")
        frame(ax, main + " main", "Workers · context      /      TG above, PP below (tokens/s)", names,
              ["H0 P1", "H0.5 P0.5", "H0 P0"])
        for y, label in enumerate(workers):
            for x, (h, p) in enumerate(((0., 1.), (.5, .5), (0., 0.))):
                for i, value in enumerate(rates[main, label, h, p]):
                    scale = min(domains[i]), max(domains[i])
                    shade = color(value, scale, (GREEN, BLUE)[i])
                    text = f"{value:,.1f}" if i else f"{value:,.2f}"
                    box(ax, x, y+i*.5, .5, shade, text, 12, i == 0)
    return fig


def curves(ax, precision, haste, grouped):
    ax.set_title(f"Precision {precision:g}", weight="bold")
    for index, h in enumerate(haste):
        pair = grouped[h, precision]
        for mode, style in (("merge", "-"), ("skip", "--")):
            if mode not in pair:
                continue
            values = np.sort(pair[mode]["positions"], axis=None)
            fraction = np.arange(1, len(values)+1)/len(values)
            ax.step(np.maximum(values, 1e-8), fraction, where="post", ls=style,
                    label=f"H{h:g}" if mode == "merge" else None, color=COLORS[index % len(COLORS)])
    ax.set_xscale("log")
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("KL(native ‖ MoEMMA)", color=MUTED)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.grid(color=MUTED, alpha=.16)
    ax.spines[:].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=9)


def matrix(ax, rows, args, title, caption, key, first, second, palette):
    hs, ps = [], []
    for h in args.haste:
        hs.append(f"H {h:g}")
    for p in args.precision:
        ps.append(f"P {p:g}")
    frame(ax, title, caption, hs, ps)
    values = []
    for row in rows:
        if row[key] is not None:
            values.append(row[key])
    for i, row in enumerate(rows):
        y, x = divmod(i, len(ps))
        value = row[key]
        if value is None:
            box(ax, x, y, 1, BASE, "N/A", 11)
            continue
        if key == "change_pct":
            scale = max(abs(min(values)), abs(max(values)), .01)
            shade = color(abs(value), (0, scale), GREEN if value < 0 else "#8a4058")
        else:
            shade = color(value, (min(values), max(values)), palette, key in ("kl", "skip_kl", "instruction_ppl"))
        box(ax, x, y, 1, shade, first.format(**row) + "\n" + second.format(**row), 11, True)


def late(args, native, rows, grouped):
    model = Path(args.model).name
    fig = plt.figure(figsize=(max(16, 5*len(args.precision)), 8 + 2.4*len(args.haste)), layout="constrained")
    engine = fig.get_layout_engine()
    engine.set(w_pad=.28, h_pad=.35)
    ref = f"Native   {native['tg']:.2f} TG   /   {native['pp']:.1f} PP"
    ref += f"   /   {native['correct']}/{native['questions']}   /   instruction PPL {native['instruction_ppl']:.2f}"
    fig.suptitle(f"Late expert returns   /   {model}   /   {native['main']} + {native['workers']}\n"
                 f"{native['cache_tokens']:,} context   ·   {native['dynamic']} dynamic slots   ·   "
                 f"3 × {args.tokens} positions   ·   Solid: late merge (0.5 / 0.125)   ·   Dashed: skip\n{ref}",
                 fontsize=15, weight="bold")
    layout = fig.add_gridspec(4, 1, height_ratios=[1.15, 1, 1, 1])
    top = layout[0].subgridspec(1, len(args.precision))
    for i, p in enumerate(args.precision):
        curves(fig.add_subplot(top[i]), p, args.haste, grouped)
    panels = [
        ("Mean KL · late merge", "Mean above, P95 below", "kl", "{kl:.5f}", "{p95:.5f}", GREEN),
        ("Change in mean KL", "Late merge vs skip · green favors merge", "change_pct", "{change_pct:+.1f}%", "", GREEN),
        ("Mean KL · skip late returns", "Mean above, TG tokens/s below", "skip_kl", "{skip_kl:.5f}", "{skip_tg:.2f} t/s", GREEN),
        ("32 questions", "Correct answers / correct-choice probability", "correct", "{correct}/32", "{probability:.1%}", GREEN),
        ("Context perplexity", "Instruction / full template", "instruction_ppl", "{instruction_ppl:.1f}", "{template_ppl:.1f}", PURPLE),
        ("Generation / prefill", "TG above, PP below (tokens/s)", "tg", "{tg:.2f}", "{pp:.1f}", GREEN),
        ("Experts per token", f"Merged / requested · {native['layers']} layers", "merged_per_token", "{merged_per_token:.1f}", "{ordered_per_token:.1f}", PURPLE),
        ("Experts per routed layer", "On time / late", "on_time_per_layer", "{on_time_per_layer:.3f}", "{late_per_layer:.3f}", PURPLE),
        ("Merged per routed layer", f"Global top {native['k']} / additional", "canonical_per_layer", "{canonical_per_layer:.3f}", "{extra_per_layer:.3f}", PURPLE),
    ]
    for y in range(3):
        group = layout[y+1].subgridspec(1, 3)
        for x in range(3):
            matrix(fig.add_subplot(group[x]), rows, args, *panels[y*3+x])
    return fig
