"""Generate publication-ready Stage 4 figures for TV3 (lanh):
  1. lsh_recall_runtime_tradeoff.png  — LSH Recall/Runtime trade-off & Empirical vs Theoretical S-curve
  2. text_tuning_val_comparison.png   — Validation AP comparison (Text-Only & inside causal B1)
  3. error_analysis_test.png          — Test Content Error Taxonomy (FN/FP) & Length-Slice Performance

Reads strictly from saved CSVs in `reports/yelpzip_text_stage3/` and `reports/yelpzip_text_stage4/`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGE3_DIR = PROJECT_ROOT / "reports" / "yelpzip_text_stage3"
STAGE4_DIR = PROJECT_ROOT / "reports" / "yelpzip_text_stage4"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "grid.color": "#dddddd",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )


def plot_lsh_tradeoff_and_scurve() -> Path:
    audit = pd.read_csv(STAGE3_DIR / "lsh_audit_primary.csv")
    scurve = pd.read_csv(STAGE3_DIR / "lsh_scurve_primary.csv")
    t05 = audit[audit["threshold"] == 0.5].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)

    # Panel A: Recall vs Runtime at tau=0.5
    colors = {"word": "#1f77b4", "char_wb": "#d62728"}
    markers = {3: "o", 2: "s", 5: "^"}
    for row in t05.itertuples(index=False):
        c = colors.get(row.shingle_type, "#333333")
        m = markers.get(int(row.shingle_size), "o")
        is_rec = row.config_id == "word3_p128_b32_r4"
        ax1.scatter(
            row.lsh_total_sec,
            row.recall * 100.0,
            s=150 if is_rec else 80,
            color="#2ca02c" if is_rec else c,
            marker="*" if is_rec else m,
            edgecolors="black",
            linewidths=0.9 if is_rec else 0.5,
            zorder=5 if is_rec else 3,
        )
        short_lbl = row.config_id.replace("word3_", "w3 ").replace("word2_", "w2 ").replace("char_wb5_", "c5 ")
        dx, dy = 0.04, 1.0
        if row.config_id == "word3_p128_b32_r4":
            dx, dy = -0.34, -3.5
            short_lbl += " (chốt)"
        elif row.config_id == "word3_p64_b16_r4":
            dx, dy = 0.05, -2.8
        elif row.config_id == "word2_p128_b32_r4":
            dx, dy = -0.35, 2.2
        elif row.config_id == "word3_p128_b64_r2":
            dx, dy = 0.04, -4.2
        elif row.config_id == "word3_p256_b64_r4":
            dx, dy = 0.05, 1.3
        elif row.config_id == "char_wb5_p128_b32_r4":
            dx, dy = -0.58, -4.8
        elif row.config_id == "char_wb5_p128_b16_r8":
            dx, dy = -0.48, 2.0
        ax1.annotate(short_lbl, (row.lsh_total_sec + dx, row.recall * 100.0 + dy), fontsize=8.3)

    ax1.axhline(95.0, color="#888888", linestyle=":", linewidth=1.0, label="Ngưỡng Recall 95%")
    ax1.set_title("(a) Đánh đổi Recall và Thời gian chạy LSH (τ = 0.5, N = 3.000)")
    ax1.set_xlabel("Thời gian LSH + Exact Rescore (giây)")
    ax1.set_ylabel("Recall so với Exact All-Pairs (%)")
    ax1.set_ylim(55, 105)
    ax1.set_xlim(0.45, 3.05)
    ax1.grid(True, alpha=0.7)
    ax1.legend(loc="lower left", fontsize=8.5)

    # Panel B: Empirical vs Theoretical S-curve for 3 word-3 configs (p=128)
    s_grid = np.linspace(0.0, 1.0, 200)
    curves = [
        ("word3_p128_b64_r2", 64, 2, "#ff7f0e", "b=64, r=2 (τ_inf=0.13)"),
        ("word3_p128_b32_r4", 32, 4, "#2ca02c", "b=32, r=4 (τ_inf=0.42, chốt)"),
        ("word3_p128_b16_r8", 16, 8, "#1f77b4", "b=16, r=8 (τ_inf=0.71)"),
    ]
    for cid, b, r, col, lbl in curves:
        theo = 1.0 - (1.0 - s_grid**r) ** b
        ax2.plot(s_grid, theo * 100.0, color=col, linewidth=1.8, linestyle="--", alpha=0.85)
        sub = scurve[scurve["config_id"] == cid].dropna(subset=["empirical_capture_rate"])
        ax2.plot(
            sub["bin_midpoint"],
            sub["empirical_capture_rate"] * 100.0,
            color=col,
            marker="o",
            markersize=5.5,
            linewidth=1.5,
            label=lbl,
        )

    ax2.axvline(0.5, color="#cc0000", linestyle=":", linewidth=1.1, label="Ngưỡng mục tiêu τ = 0.5")
    ax2.set_title("(b) Đường cong S-curve: Thực nghiệm (nét liền) vs Lý thuyết (nét đứt)")
    ax2.set_xlabel("Độ tương đồng Jaccard thực (shingle word-3)")
    ax2.set_ylabel("Xác suất trở thành ứng viên LSH (%)")
    ax2.set_xlim(0.05, 1.0)
    ax2.set_ylim(-3, 105)
    ax2.grid(True, alpha=0.7)
    ax2.legend(loc="lower right", fontsize=8.3)

    fig.tight_layout()
    out = STAGE4_DIR / "lsh_recall_runtime_tradeoff.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_text_tuning_val() -> Path:
    txt = pd.read_csv(STAGE3_DIR / "text_tuning_val.csv")
    b1 = pd.read_csv(STAGE3_DIR / "b1_text_integration_val.csv")

    pick_txt = [
        ("word_2_2_20k", "Bigram (2,2) 20k"),
        ("word_1_2_20k_stopwords_keep_neg", "Bỏ stopword (giữ phủ định)"),
        ("word_1_1_20k", "Unigram (1,1) 20k"),
        ("word_1_2_20k_drop_negation", "Bỏ từ phủ định"),
        ("word_1_2_500_b1default", "Word (1,2) 500 (mốc B1)"),
        ("word_1_2_20k", "Word (1,2) 20k (C=1.0)"),
        ("word_1_2_20k_C0.25", "Word (1,2) 20k (C=0.25)"),
        ("word_1_2_20k_svd64_plus_surface", "SVD-64 + 19 surface (83c)"),
        ("hybrid_w12_c35_plus_surface_C0.25", "Hybrid w12+c35 + surface"),
        ("word_1_2_20k_plus_surface_C0.25", "Word (1,2) 20k + surface (chốt)"),
    ]
    txt_sub = txt.set_index("name").loc[[k for k, _ in pick_txt]].reset_index()
    txt_labels = [lbl for _, lbl in pick_txt]

    pick_b1 = [
        ("B1_nontext_only", "B1 phi văn bản (34c)"),
        ("B1+word_1_2_20k", "B1 + Word (1,2) 20k (C=1)"),
        ("B1+word_1_2_500_b1default", "B1 + Word (1,2) 500 (mốc TV5)"),
        ("B1+word_1_2_20k_C0.25", "B1 + Word (1,2) 20k (C=0.25)"),
        ("B1+word_1_2_20k_svd64_plus_surface", "B1 + SVD-64 + surface (117c)"),
        ("B1+word_1_2_20k_plus_surface_C0.25", "B1 + 20k + surface C=0.25 (chốt)"),
        ("B1+hybrid_w12_c35_plus_surface_C0.25", "B1 + Hybrid 40k + surface"),
    ]
    b1_sub = b1.set_index("name").loc[[k for k, _ in pick_b1]].reset_index()
    b1_labels = [lbl for _, lbl in pick_b1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=160)

    y1 = np.arange(len(txt_labels))
    cols1 = ["#2ca02c" if "(chốt)" in l else ("#ff7f0e" if "SVD-64" in l else "#4c78a8") for l in txt_labels]
    bars1 = ax1.barh(y1, txt_sub["average_precision"], color=cols1, edgecolor="black", linewidth=0.5)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(txt_labels, fontsize=8.8)
    ax1.set_xlim(0.20, 0.295)
    ax1.set_xlabel("Average Precision trên Validation")
    ax1.set_title("(a) Tinh chỉnh biểu diễn văn bản đơn lẻ (Text-Only, Val)")
    ax1.grid(axis="x", alpha=0.7)
    for bar, val in zip(bars1, txt_sub["average_precision"]):
        ax1.text(val + 0.0015, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=8.2)

    y2 = np.arange(len(b1_labels))
    cols2 = ["#2ca02c" if "(chốt)" in l else ("#999999" if "phi văn bản" in l else ("#ff7f0e" if "SVD-64" in l else "#4c78a8")) for l in b1_labels]
    bars2 = ax2.barh(y2, b1_sub["average_precision"], color=cols2, edgecolor="black", linewidth=0.5)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(b1_labels, fontsize=8.8)
    ax2.set_xlim(0.24, 0.342)
    ax2.set_xlabel("Average Precision trên Validation")
    ax2.set_title("(b) Tích hợp văn bản vào nền B1 nhân quả của TV5 (Val)")
    ax2.grid(axis="x", alpha=0.7)
    for bar, val in zip(bars2, b1_sub["average_precision"]):
        ax2.text(val + 0.0015, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=8.2)

    fig.tight_layout()
    out = STAGE4_DIR / "text_tuning_val_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_test_error_analysis() -> Path:
    tax_txt = pd.read_csv(STAGE4_DIR / "error_taxonomy_text_only.csv").set_index("category")
    tax_b1 = pd.read_csv(STAGE4_DIR / "error_taxonomy_b1_text.csv").set_index("category")
    slices = pd.read_csv(STAGE4_DIR / "error_slices_by_text.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=160)

    # Panel A: Key FN & FP content error shares (%)
    cats = [
        ("fn_no_copy_unique_wording", "FN: Không copy\ntừ ngữ (unique)"),
        ("fn_negation_balanced", "FN: Có từ phủ định\n(giọng tự nhiên)"),
        ("fn_short_lt25", "FN: Câu ngắn\n(< 25 từ)"),
        ("fp_short_or_exclamatory", "FP: Ngắn / nhiều '!'\nhoặc viết hoa"),
        ("fp_template_or_high_sim", "FP: Mẫu câu khen /\ntương đồng cao"),
    ]
    x = np.arange(len(cats))
    w = 0.36
    v_txt = [tax_txt.loc[c, "share_within_error_type"] * 100.0 for c, _ in cats]
    v_b1 = [tax_b1.loc[c, "share_within_error_type"] * 100.0 for c, _ in cats]

    b_a = ax1.bar(x - w / 2, v_txt, width=w, label="Text-Only (chốt)", color="#4c78a8", edgecolor="black", linewidth=0.5)
    b_b = ax1.bar(x + w / 2, v_b1, width=w, label="B1 + Text (chốt)", color="#e45756", edgecolor="black", linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in cats], fontsize=8.4)
    ax1.set_ylabel("Tỷ lệ trong nhóm lỗi tương ứng (FN hoặc FP, %)")
    ax1.set_ylim(0, 112)
    ax1.set_title("(a) Phân bố nguyên nhân lỗi nội dung trên tập Test cuối")
    ax1.grid(axis="y", alpha=0.7)
    ax1.legend(loc="upper right", fontsize=8.5)
    for bars in (b_a, b_b):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)

    # Panel B: Recall, FPR, AP across length slices for B1+Text (and Text-Only AP)
    len_b1 = slices[(slices["slice_dim"] == "length") & (slices["model"].str.startswith("B1+"))].copy()
    len_txt = slices[(slices["slice_dim"] == "length") & (slices["model"].str.startswith("TextOnly"))].copy()
    x2 = np.arange(len(len_b1))
    ax2.plot(x2, len_b1["recall"] * 100.0, marker="o", linewidth=2.0, color="#2ca02c", label="Recall (B1+Text)")
    ax2.plot(x2, len_b1["fpr"] * 100.0, marker="s", linewidth=2.0, color="#d62728", label="False Positive Rate (B1+Text)")
    ax2.plot(x2, len_b1["average_precision"] * 100.0, marker="^", linewidth=2.0, color="#1f77b4", label="AP × 100 (B1+Text)")
    ax2.plot(x2, len_txt["average_precision"] * 100.0, marker="^", linewidth=1.6, linestyle="--", color="#9467bd", label="AP × 100 (Text-Only)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(
        [f"{r.slice_label}\n(n={int(r.n_reviews):,}, lọc={r.filtered_rate*100:.1f}%)" for r in len_b1.itertuples()],
        fontsize=8.3,
    )
    ax2.set_ylabel("Phần trăm (%)")
    ax2.set_ylim(0, 100)
    ax2.set_title("(b) Biến thiên hiệu năng & tỷ lệ báo nhầm theo độ dài review (Test)")
    ax2.grid(True, alpha=0.7)
    ax2.legend(loc="upper right", fontsize=8.3)

    fig.tight_layout()
    out = STAGE4_DIR / "error_analysis_test.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    _style()
    STAGE4_DIR.mkdir(parents=True, exist_ok=True)
    p1 = plot_lsh_tradeoff_and_scurve()
    p2 = plot_text_tuning_val()
    p3 = plot_test_error_analysis()
    print(f"Generated figures:\n  - {p1}\n  - {p2}\n  - {p3}")


if __name__ == "__main__":
    main()
