"""Regenerate TV4 figures from the measured validation and profiling results."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPORTS = Path(__file__).resolve().parents[1] / "reports"
SOURCE = REPORTS / "hien_stage3"
OUT = REPORTS / "hien_stage4"


def ablation():
    scores = pd.read_csv(SOURCE / "ablation.csv").set_index("model").AP
    blocks = ["pair", "group", "text", "time"]
    y = np.arange(len(blocks))
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    for offset, mode, label in [(-.14, "only", "B1 + riêng khối này"),
                                (.14, "without", "B3 bỏ khối này")]:
        vals = [scores[f"{mode}_{block}"] for block in blocks]
        ax.scatter(vals, y + offset, label=label)
        for val, row in zip(vals, y + offset):
            ax.annotate(f"{val:.5f}", (val, row), xytext=(6, -3), textcoords="offset points")
    for name, style in [("B1", "--"), ("B3", ":")]:
        ax.axvline(scores[name], ls=style, color="0.4", label=f"{name} ({scores[name]:.5f})")
    ax.set(yticks=y, yticklabels=["Cặp", "Cấu trúc nhóm", "Văn bản GCS", "Thời gian"],
           xlabel="Average Precision trên 10.058 review Validation", xlim=(.328, .346))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2)
    fig.savefig(OUT / "ablation.png", dpi=180)
    plt.close(fig)


def scale_plot(series, name, xlabel, timeout=None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for label, rows in series:
        for ax, metric in zip(axes, ["seconds", "rss"]):
            ax.plot(rows["rows"], rows[metric], marker="o", label=label)
    if timeout is not None:
        for ax, metric in zip(axes, ["seconds", "rss"]):
            ax.scatter(timeout["rows"], timeout[metric], marker="x", s=65, color="black",
                       label="Theo tuần, dừng ở 20 phút")
    for ax in axes:
        ax.set_xlabel(xlabel)
        ax.ticklabel_format(axis="x", style="plain")
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(alpha=.2)
    axes[0].set(ylabel="Thời gian thực (giây)", yscale="log")
    axes[1].set_ylabel("Peak RSS (MiB)")
    axes[1].legend(fontsize=8)
    fig.savefig(OUT / name, dpi=180)
    plt.close(fig)


def tv2_measurements():
    # Read just the three measurement tables. Estimates occupy a separate column.
    series = []
    groups = (REPORTS / "tv2_stage3_scale.md").read_text(encoding="utf8").split("## 2. Thời gian và bộ nhớ")[1]
    for heading in ["Khai phá một lần (mốc cuối)", "Đặc trưng cặp B2 (theo mốc tuần)",
                    "Khai phá theo mốc tuần (giao thức pipeline)"]:
        table = groups.split(f"**{heading}**", 1)[1].strip().split("\n\n", 1)[0]
        for line in table.splitlines()[2:]:
            _, count, status, seconds, rss, *_ = [v.strip() for v in line.strip("|").split("|")]
            series.append((heading, int(count.replace(",", "")), status, float(seconds), float(rss)))
    return pd.DataFrame(series, columns=["stage", "rows", "status", "seconds", "rss"])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ablation()
    paths = [SOURCE / f"profile_{f}.csv" for f in (.1, .3, 1.)]
    paths.extend(SOURCE.glob("profile_yelp*_1.0.csv"))
    profiles = pd.concat([pd.read_csv(path) for path in paths]).sort_values("rows")
    stages = {"read": "Đọc dữ liệu", "pairs": "Đặc trưng cặp", "closed_itemsets": "Khai phá nhóm",
              "group_and_GCS": "Nhóm và GCS", "temporal": "Thời gian", "B1_features": "Đặc trưng B1",
              "train_B3": "Huấn luyện B3"}
    profiles = profiles.rename(columns={"peak_rss_mib": "rss"})
    scale_plot([(label, profiles[profiles.stage == key]) for key, label in stages.items()],
               "scalability_tv4.png", "Số review Train + Validation đã xử lý")
    large = tv2_measurements()
    scale_plot(large[large.status == "ok"].groupby("stage", sort=False),
               "scalability_tv2.png", "Số review trong lát TV2", large[large.status == "timeout"])
