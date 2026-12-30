"""Durable per-pass CSV and paired report tables."""
import csv
import json
import os

import numpy as np


def write_csv(path, rows):
    fields = {}
    for row in rows:
        fields.update(dict.fromkeys(row))
    temp = path.with_suffix(".csv.partial")
    with temp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            values = {}
            for key, value in row.items():
                if isinstance(value, (dict, list)):
                    value = json.dumps(value, separators=(",", ":"))
                values[key] = value
            writer.writerow(values)
        file.flush()
        os.fsync(file.fileno())
    temp.replace(path)


def checkpoint_rows(output, report, rows):
    name = "full-system.csv" if report == "full-system" else "late-hp-passes.csv"
    write_csv(output / name, rows)


def paired(args, rows):
    grouped = {}
    for row in rows:
        key = row["haste"], row["precision"]
        grouped.setdefault(key, {})[row["mode"]] = row
    summary = []
    positions = []
    experts = []
    for h in args.haste:
        for p in args.precision:
            runs = grouped[h, p]
            merged = runs["merge"]
            skip = runs["skip"] if h else merged
            a = np.array(merged["positions"])
            b = np.array(skip["positions"])
            delta = 100 * (a.mean()/b.mean()-1) if h and b.mean() else None
            row = dict(haste=h, precision=p, positions=a.size, kl=a.mean(), p95=np.quantile(a, .95),
                       skip_kl=b.mean(), change_pct=delta, tg=merged["tg"], pp=merged["pp"],
                       skip_tg=skip["tg"], skip_pp=skip["pp"])
            for index, prompt in enumerate((0, 1, 3)):
                row[f"kl_prompt_{prompt}"] = a[index].mean()
                row[f"skip_kl_prompt_{prompt}"] = b[index].mean()
                for j, value in enumerate(a[index]):
                    positions.append(dict(haste=h, precision=p, prompt=prompt, position=j+1,
                                          kl=value, skip_kl=b[index, j]))
            counts = runs["counts"]
            n = counts["layer_visits"]
            tokens = counts["generated"]
            stats = dict(haste=h, precision=p)
            for key in ("layer_visits", "main_orders", "remote_orders", "remote_on_time",
                        "on_time_merged", "late_merged", "canonical_merged", "additional_merged"):
                stats[key] = counts[key]
            stats.update(ordered_per_token=(counts["main_orders"]+counts["remote_orders"])/tokens,
                         merged_per_token=(counts["canonical_merged"]+counts["additional_merged"])/tokens,
                         on_time_per_layer=counts["on_time_merged"]/n, late_per_layer=counts["late_merged"]/n,
                         canonical_per_layer=counts["canonical_merged"]/n, extra_per_layer=counts["additional_merged"]/n)
            experts.append(stats)
            row.update(stats)
            for key in ("correct", "questions", "probability", "instruction_ppl", "template_ppl"):
                row[key] = runs["questions"][key]
            summary.append(row)
    write_csv(args.output / "late-hp-positions.csv", positions)
    write_csv(args.output / "late-hp-experts.csv", experts)
    write_csv(args.output / "late-hp.csv", summary)
    return summary, grouped


def publish(args, rows):
    from evaluation.charts import system, late
    if args.report == "full-system":
        figure = system(args, rows)
    else:
        summary, grouped = paired(args, rows)
        figure = late(args, rows[0], summary, grouped)
    from matplotlib import pyplot as plt
    path = args.output / (args.report + ".png")
    temp = path.with_suffix(".png.partial")
    figure.savefig(temp, format="png", dpi=150, bbox_inches="tight", pad_inches=.35)
    plt.close(figure)
    temp.replace(path)
