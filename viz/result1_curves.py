"""result1 五模型主结果图 —— 原 Excel 版的脚本化替代（A 组）。

数据: viz/data/result1_<model_id>.csv
      qwen3 用 --build-qwen3 一键从 logs/qwen3rr/RESULTS.txt 生成（单一数据源，
      含 camera-dp@1.0 的收编日志 logs/1104.7.energy.test.log 末块解析）；
      其余四模型 CSV 待从 Excel/六月日志补齐，格式同 qwen3 的 CSV。
输出: figs/result1-<short>.pdf（论文用）+ .png（README 用）
用法（从仓库根运行）:
  conda run -n dart312 python viz/result1_curves.py --model qwen3-30b-a3b --build-qwen3
  conda run -n dart312 python viz/result1_curves.py --model deepseek-v1-moe-16b --size small

设计（对齐论文 caption: "Experimental results (c4 perplexity) ... 0.5-3.0 bpw"）:
  单面板 c4 PPL vs bpw；三方法折线，y 对数轴（低比特区塌陷与高比特区细节同屏）；
  origin 静态量化画在 x=其位宽 的灰色菱形锚点（a8s8m1 超量程自动不画，仅留 CSV）。
  色板取已通过 CVD/对比度校验的参考色板（蓝/橙/青固定顺序，ours 永远蓝）。
"""

import argparse
import csv
import os
import re
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FixedLocator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---- 已验证的参考色板（dataviz reference palette，固定顺序，不轮换）----
SERIES_STYLE = {
    # 顺序即槽位顺序: slot1 蓝 = ours, slot2 橙 = CAMERA-DP, slot3 青 = GPTQ-DP
    "ipe-tq-dp": {"color": "#2a78d6", "label": "IPE-TQ-DP (Ours)", "z": 5},
    "camera-dp": {"color": "#eb6834", "label": "CAMERA-DP", "z": 4},
    "gptq-dp":   {"color": "#1baf7a", "label": "GPTQ-DP", "z": 3},
}
REF_COLOR = "#898781"     # origin 参考线：muted 灰，不当系列用
INK_AXIS = "#c3c2b7"      # 轴线
INK_GRID = "#e1e0d9"      # 网格 hairline
INK_TICK = "#52514e"      # 刻度/文字（次级墨色）

SIZE_PRESETS = {
    # 论文排版: qwen3 单栏图 (0.96\columnwidth)，四模型 2x2 小图 (0.23\textwidth)
    # 注: 不做内联系列标签 —— 三方法曲线在 12.6~15 ppl 区绞合(log 轴 ~5px 级间距)，
    # 任何锚点标签都压他曲线，只靠图例区分（布局自检 test/test_result1_layout.py 验证）。
    "column": dict(figsize=(3.4, 2.6), font=8.0, lw=1.2, ms=2.8),
    "small":  dict(figsize=(1.95, 1.6), font=6.5, lw=1.0, ms=2.2),
}

MODEL_SHORT = {
    "qwen3-30b-a3b": "qwen3",
    "deepseek-v1-moe-16b": "dsv1",
    "deepseek-v2-lite": "dsv2",
    "moonlight": "moonlight",
    "olmoe-7b-1b": "olmoe",
}

CURVE_RE = re.compile(
    r"^1[ab]\.(ipe-tq-dp|gptq-dp|camera-dp)\.bpw([\d.]+) wiki=([\d.]+) c4=([\d.]+)")
ORIGIN_RE = re.compile(
    r"^1[ab]\.(tq-origin|gptq-origin)\.a8s8m(\d) wiki=([\d.]+) c4=([\d.]+)")
PPL_RE = re.compile(r"ppl on (wikitext2|c4) \(sequential mode\): ([\d.]+)")


def build_qwen3(results_txt, adopted_log, out_csv):
    """从重跑 RESULTS.txt 生成 qwen3 数据 CSV；camera-dp@1.0 取收编日志末块。"""
    rows = []  # (kind, series, bpw, wiki, c4)
    with open(results_txt, encoding="utf-8") as f:
        for line in f:
            m = CURVE_RE.match(line.strip())
            if m:
                rows.append(("curve", m.group(1), m.group(2), m.group(3), m.group(4)))
                continue
            m = ORIGIN_RE.match(line.strip())
            if m:
                rows.append(("ref", f"{m.group(1)}-a8s8m{m.group(2)}", "", m.group(3), m.group(4)))

    # camera-dp@1.0: 1a 行在 RESULTS 里只有 "adopted from" 字样，去收编日志取末块
    if not any(r[1] == "camera-dp" and float(r[2] or -1) == 1.0 for r in rows):
        wiki = c4 = None
        with open(adopted_log, errors="ignore") as f:
            for line in f:
                m = PPL_RE.search(line)
                if m:
                    if m.group(1) == "wikitext2":
                        wiki = m.group(2)
                    else:
                        c4 = m.group(2)
        if wiki is None or c4 is None:
            raise RuntimeError(f"收编日志 {adopted_log} 末块未解析出 wiki/c4，检查格式")
        rows.append(("curve", "camera-dp", "1.0", wiki, c4))

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "series", "bpw", "wiki", "c4"])
        w.writerows(rows)
    n_curve = sum(1 for r in rows if r[0] == "curve")
    print(f"built {out_csv}: {n_curve} curve rows + {len(rows) - n_curve} refs")
    for name in SERIES_STYLE:
        pts = sorted((float(r[2]) for r in rows if r[1] == name))
        print(f"  {name}: {len(pts)} pts, bpw {pts[0]}..{pts[-1]}" if pts else f"  {name}: MISSING!")


def load_csv(path):
    curves, refs = {}, []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["kind"] == "curve":
                curves.setdefault(r["series"], []).append(
                    (float(r["bpw"]), float(r["c4"])))
            elif r["kind"] == "ref":
                refs.append((r["series"], float(r["c4"])))
    for k in curves:
        curves[k].sort()
    return curves, refs


def _plain(v, _pos=None):
    return f"{v:g}"


def plot_model(model_id, csv_path, out_dir, size, return_fig=False):
    if not os.path.exists(csv_path):
        sys.exit(f"[!] {csv_path} 不存在。qwen3 用 --build-qwen3 生成；"
                 f"其余模型请从 Excel/日志导出同格式 CSV 放到 viz/data/。")
    curves, refs = load_csv(csv_path)
    missing = [k for k in SERIES_STYLE if k not in curves]
    if missing:
        sys.exit(f"[!] {csv_path} 缺系列: {missing}")

    p = SIZE_PRESETS[size]
    mpl.rcParams.update({
        "font.size": p["font"], "axes.linewidth": 0.7,
        "xtick.color": INK_TICK, "ytick.color": INK_TICK,
        "axes.labelcolor": INK_TICK, "text.color": INK_TICK,
        "font.family": "DejaVu Sans",
    })
    fig, ax = plt.subplots(figsize=p["figsize"])

    for name, st in SERIES_STYLE.items():
        xs = [x for x, _ in curves[name]]
        ys = [y for _, y in curves[name]]
        ax.plot(xs, ys, color=st["color"], lw=p["lw"], marker="o",
                ms=p["ms"], label=st["label"], zorder=st["z"],
                markerfacecolor=st["color"], markeredgecolor="white",
                markeredgewidth=0.4)

    # origin 静态量化参考点（超量程的自动不画）。
    # m{N} 即其静态位宽 → 画在 x=N.0 的锚点标记上（不再是全宽横线），
    # 标签去掉 m2 后缀（位宽已由 x 轴表达）；两点 log 间距 ~5px，上线标上侧、下线标下侧错层。
    ymin, ymax = ax.get_ylim()
    refs_in = sorted((r for r in refs if ymin * 0.9 <= r[1] <= ymax * 1.1),
                     key=lambda r: -r[1])
    for k, (label, c4) in enumerate(refs_in):
        m = re.search(r"a8s8m(\d+)$", label)
        if not m:
            print(f"[warn] 参考 {label!r} 名字缺 a8s8mN 后缀，跳过")
            continue
        x = float(m.group(1))
        ax.plot([x], [c4], ls="none", marker="D", ms=4.0,
                markerfacecolor="white", markeredgecolor=REF_COLOR,
                markeredgewidth=1.0, zorder=2)
        above = (k % 2 == 0)
        ax.annotate(re.sub(r"-a8s8m\d+$", "", label),
                    xy=(x, c4), ha="left",
                    va="bottom" if above else "top",
                    xytext=(4, 1 if above else -1), textcoords="offset points",
                    fontsize=p["font"] - 1.5, color=INK_TICK)

    ax.set_yscale("log")
    ticks = [10, 15, 20, 30, 50, 100, 200]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(_plain))
    ax.yaxis.set_minor_formatter(FuncFormatter(_plain))
    ax.tick_params(axis="y", which="minor", labelsize=p["font"] - 1.5)
    ax.set_xlim(0.4, 3.1)
    ax.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax.set_xlabel("Average bit width (bpw)")
    ax.set_ylabel("C4 Perplexity")
    ax.grid(axis="y", color=INK_GRID, lw=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_AXIS)

    leg = ax.legend(fontsize=p["font"] - 0.5, frameon=False,
                    loc="upper right", handlelength=1.6, labelcolor=INK_TICK)
    leg.set_zorder(7)

    os.makedirs(out_dir, exist_ok=True)
    short = MODEL_SHORT.get(model_id, model_id)
    base = os.path.join(out_dir, f"result1-{short}")
    fig.savefig(base + ".pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(base + ".png", dpi=300, bbox_inches="tight", facecolor="white")
    if return_fig:  # 供布局自检脚本复用（test/test_result1_layout.py）
        return fig, ax
    plt.close(fig)
    print(f"saved {base}.pdf / .png  ({size} 布局)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="qwen3-30b-a3b")
    ap.add_argument("--size", choices=list(SIZE_PRESETS), default=None,
                    help="缺省: qwen3=column, 其余=small")
    ap.add_argument("--build-qwen3", action="store_true",
                    help="从 logs/qwen3rr/RESULTS.txt 重建 qwen3 数据 CSV")
    ap.add_argument("--data-dir", default="viz/data")
    ap.add_argument("--out-dir", default="figs")
    args = ap.parse_args()

    csv_path = os.path.join(args.data_dir, f"result1_{args.model}.csv")
    if args.build_qwen3:
        build_qwen3("logs/qwen3rr/RESULTS.txt",
                    "logs/1104.7.energy.test.log", csv_path)
    size = args.size or ("column" if args.model == "qwen3-30b-a3b" else "small")
    plot_model(args.model, csv_path, args.out_dir, size)


if __name__ == "__main__":
    main()
