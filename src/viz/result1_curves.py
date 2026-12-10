r"""result1 五模型主结果图 —— 原 Excel 版的脚本化替代（A 组）。

数据: viz/data/result1_<model_id>.csv
      qwen3 用 --build-qwen3 一键从 logs/qwen3rr/RESULTS.txt 生成（单一数据源，
      含 camera-dp@1.0 的收编日志 logs/1104.7.energy.test.log 末块解析）；
      qwen3 的 gptq-dp 与 GEMQ 两系列取 viz/data/csv/moe2_gemq2__qwen3-30ba3b.csv
      （gptq+0cps 块 21 点 + gemq 块 7 点, 六月旧口径 —— 用户裁定: 重跑版 gptq
      在 1.125/1.25 有 82.8/71.4 锯齿, 整条换平滑的六月版, 其 >=1.5 与重跑
      吻合 <=4%; GEMQ 重跑战役未跑）; ipe/camera/origin 仍为重跑口径；
      四模型(dsv1/dsv2/moonlight/olmoe) 用 --build-moe2 从六月 Excel 导出的
      viz/data/csv/moe2_gemq2__<short>.csv 多块表解析生成（含 GEMQ 第四系列
      与 CAMERA-GPTQ(2-bit)@2.0 锚点，与旧 Excel 版四模型图信息集一致）。
输出: figs/result1-<short>.pdf（论文用）+ .png（README 用）
用法（从仓库根运行）:
  conda run -n dart312 python src/viz/result1_curves.py --model qwen3-30b-a3b --build-qwen3
  conda run -n dart312 python src/viz/result1_curves.py --model deepseek-v1-moe-16b --build-moe2

设计（对齐论文 caption: "Experimental results (c4 perplexity) ... 0.5-3.0 bpw"）:
  五模型统一 qwen3 的 column 尺寸(3.4x2.6in/8pt): 论文内 qwen3 挂
  0.96\columnwidth, 四模型 figure* 2x2 每格 0.48\textwidth, 版面尺寸一致;
  单面板 c4 PPL vs bpw；折线 y 对数轴（低比特区塌陷与高比特区细节同屏）；
  静态量化参考点画在 x=其位宽 的灰色菱形锚点, 身份一律走图例条目(五模型统一):
    qwen3 —— TQ-Origin (2-bit) / GPTQ-Origin (2-bit); a8s8m1 均匀 1bit 的两个
            origin c4 达 2469/3241, 超量程自动不画;
    moe2  —— CAMERA-GPTQ (2-bit)@2.0。
  色板: 蓝/橙/青经 CVD/对比度校验(ours 永远蓝); 第4槽位紫留给 GEMQ(仅四模型面板)。
"""

import argparse
import csv
import os
import re
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FixedLocator, NullFormatter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---- 已验证的参考色板（dataviz reference palette，固定顺序，不轮换）----
SERIES_STYLE = {
    # 顺序即槽位顺序: slot1 蓝 = ours, slot2 橙 = CAMERA-DP, slot3 青 = GPTQ-DP,
    # slot4 紫 = GEMQ(五模型面板都有: 四模型取各自六月表, qwen3 亦取六月表 7 点)。
    # 蓝/橙/青经校验; 紫为第4槽位补充色,
    # 与青相邻对(CVD)待 validate_palette 复核(skill 临时目录失效时以备选色替换)。
    "ipe-tq-dp": {"color": "#2a78d6", "label": "IPE-TQ-DP (Ours)", "z": 5},
    "camera-dp": {"color": "#eb6834", "label": "CAMERA-DP", "z": 4},
    "gptq-dp":   {"color": "#1baf7a", "label": "GPTQ-DP", "z": 3},
    "gemq":      {"color": "#7e6fc4", "label": "GEMQ", "z": 2},
}
# 任何面板都必须齐的三系列（gemq 为可选第四系列, 各面板均取自六月表）
CORE_SERIES = ("ipe-tq-dp", "camera-dp", "gptq-dp")
REF_COLOR = "#898781"     # origin 参考线：muted 灰，不当系列用
INK_AXIS = "#c3c2b7"      # 轴线
INK_GRID = "#e1e0d9"      # 网格 hairline
INK_TICK = "#52514e"      # 刻度/文字（次级墨色）

SIZE_PRESETS = {
    # 五模型统一 qwen3 的 column 规格（用户裁定"都按 qwen3 的尺寸一样"）:
    # 论文内 qwen3 0.96\columnwidth, 四模型 figure* 2x2 每格 0.48\textwidth,
    # 版面上五个面板同尺寸; 布局模板也统一(图例轴内右上、灰菱形锚、frameless)。
    # lw/ms: 加大点线对比(线细点粗, 用户裁定), 数据点 0.125 步进较密时
    # ms 3.5 + 0.4pt 白边仍能分辨相邻点。
    "column": dict(figsize=(3.4, 2.6), font=8.0, lw=1.0, ms=3.5),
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


def _june_block(src_csv, block_label, c_bpw, c_wiki, c_c4):
    """六月导出表 moe2_gemq2__qwen3-30ba3b.csv 指定块 → [(bpw, wiki, c4)]。

    重跑战役(qwen3rr)只覆盖 ipe/gptq/camera; gptq-dp 与 GEMQ 基线取六月旧数据
    (用户裁定)。注意: 六月 qwen3 批因 shared expert 缺陷整体作废过,
    gptq 基线在 >=1.5 与重跑吻合 <=4%, 低比特端(0.5-0.75)差异明显。
    """
    pts, in_block = [], False
    with open(src_csv, encoding="utf-8") as f:
        for row in csv.reader(f):
            cells = [c.strip() for c in row] + [""] * 20   # 右侧补位, 越界列当空
            if cells[0] == block_label:
                in_block = True
            elif in_block and cells[0]:
                break                                      # 遇到下一块标签 → 块结束
            if in_block and cells[c_bpw] and cells[c_c4]:
                pts.append((float(cells[c_bpw]), cells[c_wiki], float(cells[c_c4])))
    return sorted(pts)


def build_qwen3(results_txt, adopted_log, june_csv, out_csv):
    """从重跑 RESULTS.txt 生成 qwen3 数据 CSV；camera-dp@1.0 取收编日志末块。"""
    rows = []  # (kind, series, bpw, wiki, c4)
    with open(results_txt, encoding="utf-8") as f:
        for line in f:
            m = CURVE_RE.match(line.strip())
            if m:
                if m.group(1) == "gptq-dp":
                    # gptq-dp 整条换六月+0cps 口径(用户裁定), 重跑行不入图:
                    # 重跑同协议(缺省即补偿开启)在 1.125/1.25 出 82.8/71.4 锯齿
                    continue
                rows.append(("curve", m.group(1), m.group(2), m.group(3), m.group(4)))
                continue
            m = ORIGIN_RE.match(line.strip())
            if m:
                # 锚点图例条目化(与其他四模型的 CAMERA-GPTQ (2-bit) 统一):
                # 显式 bpw + 展示名 "XX-Origin (N-bit)"
                disp = {"tq-origin": "TQ-Origin",
                        "gptq-origin": "GPTQ-Origin"}[m.group(1)]
                rows.append(("ref", f"{disp} ({m.group(2)}-bit)",
                             m.group(2), m.group(3), m.group(4)))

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

    # gptq-dp: 六月 gptq+0cps 块 21 点(用户裁定整条替换)。锚值断言防列号解析错。
    # 六月版平滑, >=1.5 与重跑逐点吻合 <=4%; 低比特端(0.5/0.75)六月差 56%/83%,
    # 是 shared-expert 缺陷代码的痕迹, 知情采用。
    gptq = _june_block(june_csv, "gptq+0cps", 2, 4, 9)
    got_g = {b: c for b, _, c in gptq}
    for b, want in {0.5: 323.8972, 1.125: 22.3371, 2.0: 14.8565, 3.0: 13.0076}.items():
        if b not in got_g or abs(got_g[b] - want) > 5e-3:
            sys.exit(f"[!] qwen3 GPTQ@{b}: 期望 {want}, 解析得 {got_g.get(b)} —— 六月表列号需排查")
    for bpw, wiki, c4 in gptq:
        rows.append(("curve", "gptq-dp", f"{bpw:g}", wiki, f"{c4:g}"))

    # GEMQ 第四系列: 取六月导出表 gemq 块 7 点(重跑战役未含 GEMQ, 用户裁定);
    # 锚值断言防列号解析错(同 build_moe2 的 expect 机制)。
    gemq = _june_block(june_csv, "gemq", 2, 4, 11)
    got = {b: c for b, _, c in gemq}
    for b, want in {1.0: 221.5939, 2.125: 13.6681, 2.875: 12.7842}.items():
        if b not in got or abs(got[b] - want) > 5e-3:
            sys.exit(f"[!] qwen3 GEMQ@{b}: 期望 {want}, 解析得 {got.get(b)} —— 六月表列号需排查")
    for bpw, wiki, c4 in gemq:
        rows.append(("curve", "gemq", f"{bpw:g}", wiki, f"{c4:g}"))

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "series", "bpw", "wiki", "c4"])
        w.writerows(rows)
    n_curve = sum(1 for r in rows if r[0] == "curve")
    print(f"built {out_csv}: {n_curve} curve rows + {len(rows) - n_curve} refs")
    for name in CORE_SERIES:
        pts = sorted((float(r[2]) for r in rows if r[1] == name))
        print(f"  {name}: {len(pts)} pts, bpw {pts[0]}..{pts[-1]}" if pts else f"  {name}: MISSING!")
    print(f"  gemq: {len(gemq)} pts, bpw {gemq[0][0]:g}..{gemq[-1][0]:g}  (六月表)")
    print("  口径: ipe/camera/origin=重跑(qwen3rr), gptq-dp/gemq=六月表(用户裁定)")


# ---- 四模型源表 (viz/data/csv/moe2_gemq2__<short>.csv) 的块解析规则 ----
# 源表是六月 Excel 的多块导出: 块首行 row[0] 为块标签, 后续行 row[0] 空 = 延续
# (moon 的 gptq 块标签每行都写, 兼容); 全空行重置当前块。同标签不同量化器
# (row[1]) 的块靠 quant 区分(如 dsv1 "gptq 0bit sort + DP" 有 gptq/turboquant 两块)。
# 行内 c4 为空 → 跳过(moon gptq 0.5~0.75 没跑); 同 bpw 重复行取首见(dsv1 gptq
# 2.75 重复行、dsv2 底部二次粘贴块, 值均相同); dsv1 camera 0.5~1.0 五行是常数
# 填充脏数据(278.704/573.5555×5), 按"连续同值组(≥2)整组剔除"过滤。
#
# block spec 元组: (series, label前缀, quant或None, bpw列, wiki列或None, c4列, scheme或None)
# ref spec 元组:   (label, bpw列, c4列) → 输出 kind=ref 行且带显式 bpw(x 轴位置)
# expect: 已知锚值断言 —— 列号解析错则构建即失败, 不让错数据 silently 进图。
MOE2_SPECS = {
    "deepseek-v1-moe-16b": dict(
        src="moe2_gemq2__dsv1.csv",
        blocks=[
            ("ipe-tq-dp", "ipe+hook+bpw cps/v2", "tq", 3, 4, 13, None),
            ("gptq-dp", "gptq 0bit sort + DP", "gptq", 3, 4, 12, None),
            ("camera-dp", "energy", "turboquant", 3, 5, 11, None),
            # 顶部静态行 global-bpw-a8s8m2 @2.0 = camera-dp 曲线终点, c4 在第 9 列
            # (这组静态行比表头少一空位, 与 L19 camera 行的第 10 列不同)
            ("camera-dp", "energy", "turboquant", 3, 5, 9, "global-bpw-a8s8m2"),
        ],
        gemq=("gemq", 2, 14),          # (label, bpw列, c4列)
        ref=("camera", 3, 10),         # L19 camera 静态行 @2.0 → CAMERA-GPTQ(2-bit) 锚
        expect={
            "ipe-tq-dp": {0.5: 38.4577, 2.0: 11.3016},
            "gptq-dp": {0.5: 67.8929, 2.0: 12.27},
            "camera-dp": {1.125: 25.8738, 2.0: 11.8563},
            "gemq": {2.0: 11.9649},
            "ref": 12.6947,
        },
    ),
    "deepseek-v2-lite": dict(
        src="moe2_gemq2__dsv2.csv",
        blocks=[
            ("camera-dp", "energy", None, 2, 3, 8, None),
            ("gptq-dp", "gptq", None, 2, 4, 9, None),
            ("ipe-tq-dp", "ipe+tq+0cps", None, 2, 3, 10, None),
        ],
        gemq=("gemq", 2, 11),
        ref=("camera-q", 2, 7),
        expect={
            "ipe-tq-dp": {0.5: 32.1899, 2.0: 10.6914},
            "gptq-dp": {0.5: 224.8985, 2.0: 12.5196},
            "camera-dp": {1.0: 51.5081, 2.0: 11.267},
            "gemq": {2.0: 14.8211},
            "ref": 13.0843,
        },
    ),
    "moonlight": dict(
        src="moe2_gemq2__moon.csv",
        blocks=[
            ("camera-dp", "energy", None, 2, 3, 8, None),
            ("gptq-dp", "Moonlight-16B-A3B/", None, 2, 3, 9, None),
            ("ipe-tq-dp", "hook-ipe-tq-0cps", None, 2, 3, 10, None),
        ],
        gemq=("gemq", 2, 11),
        ref=("camera", 2, 7),
        expect={
            "ipe-tq-dp": {0.5: 84.0821, 2.0: 16.5891},
            "gptq-dp": {0.875: 153.2599, 2.0: 24.9927},
            "camera-dp": {1.0: 333.5471, 2.0: 20.7624},
            "gemq": {2.0: 31.6802},
            "ref": 31.4662,
        },
    ),
    "olmoe-7b-1b": dict(
        src="moe2_gemq2__olmoe.csv",
        blocks=[
            ("camera-dp", "energy", None, 2, 3, 8, None),
            ("gptq-dp", "gptq+0cps", None, 2, 3, 9, None),
            # olmoe ipe 块的 wiki 在第 5 列(多一个空位), 与同文件其他块不同
            ("ipe-tq-dp", "hook-ipe-tq+0cps", None, 2, 4, 10, None),
        ],
        gemq=("gemq", 2, 11),
        ref=("camera", 2, 7),
        expect={
            "ipe-tq-dp": {0.5: 119.3407, 2.0: 17.1895},
            "gptq-dp": {0.5: 2564.1062, 2.0: 22.2486},
            "camera-dp": {1.0: 8156.6748, 2.0: 22.7481},
            "gemq": {2.0: 17.226},
            "ref": 29.0332,
        },
    ),
}


def build_moe2(model_id, out_csv):
    """从六月 Excel 导出的 moe2_gemq2__<short>.csv 块表生成四模型规范 CSV。"""
    spec = MOE2_SPECS[model_id]
    src = os.path.join(os.path.dirname(out_csv), "csv", spec["src"])
    if not os.path.exists(src):
        sys.exit(f"[!] 源表 {src} 不存在（应放在 src/viz/data/csv/ 下）")
    with open(src, encoding="utf-8") as f:
        rows = list(csv.reader(f))

    streams = {name: [] for name in list(CORE_SERIES) + ["gemq"]}
    cur_label, cur_quant = "", ""
    for row in rows:
        cells = [c.strip() for c in row] + [""] * 20   # 右侧补位, 越界列当空
        if not any(cells):
            cur_label, cur_quant = "", ""              # 全空行 → 块结束
            continue
        if cells[0]:
            cur_label = cells[0]
        if cells[1]:
            cur_quant = cells[1]
        if not cur_label:
            continue                                   # 文件头等无块行
        for s_name, s_label, s_quant, c_bpw, c_wiki, c_c4, s_scheme in spec["blocks"]:
            if not cur_label.startswith(s_label):
                continue
            if s_quant is not None and cur_quant != s_quant:
                continue
            if s_scheme is not None and cells[2] != s_scheme:
                continue
            bpw, c4 = cells[c_bpw], cells[c_c4]
            if bpw and c4:
                streams[s_name].append((float(bpw), cells[c_wiki] if c_wiki is not None else "", float(c4)))
        g_label, c_bpw, c_c4 = spec["gemq"]
        if cur_label.startswith(g_label):
            bpw, c4 = cells[c_bpw], cells[c_c4]
            if bpw and c4:
                streams["gemq"].append((float(bpw), "", float(c4)))

    out_rows = []
    for name in ("ipe-tq-dp", "camera-dp", "gptq-dp", "gemq"):
        pts = streams[name]
        cleaned, i = [], 0                             # 连续同值组(≥2)整组剔除
        while i < len(pts):
            j = i
            while j + 1 < len(pts) and abs(pts[j + 1][2] - pts[i][2]) < 1e-9:
                j += 1
            if j == i:
                cleaned.append(pts[i])
            i = j + 1
        seen, uniq = set(), []                         # 同 bpw 取首见, 再按 bpw 排序
        for bpw, wiki, c4 in cleaned:
            if bpw not in seen:
                seen.add(bpw)
                uniq.append((bpw, wiki, c4))
        uniq.sort()
        got = {b: c for b, _, c in uniq}
        for b, want in spec["expect"].get(name, {}).items():
            if b not in got or abs(got[b] - want) > 5e-3:
                sys.exit(f"[!] {model_id} {name}@{b}: 期望 {want}, 解析得 {got.get(b)} —— 列号规则需排查")
        for bpw, wiki, c4 in uniq:
            out_rows.append(("curve", name, f"{bpw:g}", wiki, f"{c4:g}"))
        lo, hi = uniq[0], uniq[-1]
        print(f"  {name}: {len(uniq)} pts, bpw {lo[0]:g}..{hi[0]:g}  (c4 {lo[2]:g}..{hi[2]:g})")

    r_label, c_bpw, c_c4 = spec["ref"]
    ref_c4 = None
    for row in rows:
        cells = [c.strip() for c in row] + [""] * 20
        if cells[0] == r_label:
            ref_c4, ref_bpw = float(cells[c_c4]), float(cells[c_bpw])
            break
    if ref_c4 is None or abs(ref_c4 - spec["expect"]["ref"]) > 5e-3:
        sys.exit(f"[!] {model_id} ref 锚: 期望 {spec['expect']['ref']}, 解析得 {ref_c4}")
    out_rows.append(("ref", "CAMERA-GPTQ (2-bit)", f"{ref_bpw:g}", "", f"{ref_c4:g}"))

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "series", "bpw", "wiki", "c4"])
        w.writerows(out_rows)
    print(f"built {out_csv}: {len(out_rows) - 1} curve rows + 1 ref "
          f"(CAMERA-GPTQ @2.0 c4={ref_c4:g})")


def load_csv(path):
    curves, refs = {}, []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["kind"] == "curve":
                curves.setdefault(r["series"], []).append(
                    (float(r["bpw"]), float(r["c4"])))
            elif r["kind"] == "ref":
                # bpw 列显式给出(锚点 x 轴位置): moe2 如 CAMERA-GPTQ (2-bit)@2.0,
                # qwen3 如 TQ-Origin (2-bit); 旧格式(标签带 a8s8mN 后缀)已废弃
                bpw = (r.get("bpw") or "").strip()
                refs.append((r["series"], float(r["c4"]),
                             float(bpw) if bpw else None))
    for k in curves:
        curves[k].sort()
    return curves, refs


def _plain(v, _pos=None):
    return f"{v:g}"


def _minor_braid(v, _pos=None):
    """次刻度只在 10~30 绞合带标数；三数量级面板(olmoe/dsv1)全标会糊成数字墙。"""
    return f"{v:g}" if 10 < v < 30 else ""


def plot_model(model_id, csv_path, out_dir, size, return_fig=False):
    if not os.path.exists(csv_path):
        sys.exit(f"[!] {csv_path} 不存在。qwen3 用 --build-qwen3、四模型用 --build-moe2 生成。")
    curves, refs = load_csv(csv_path)
    missing = [k for k in CORE_SERIES if k not in curves]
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
        if name not in curves:
            continue  # gemq 仅四模型源表有
        xs = [x for x, _ in curves[name]]
        ys = [y for _, y in curves[name]]
        ax.plot(xs, ys, color=st["color"], lw=p["lw"], marker="o",
                ms=p["ms"], label=st["label"], zorder=st["z"],
                markerfacecolor=st["color"], markeredgecolor="white",
                markeredgewidth=0.4)

    # 静态量化参考点（超量程的自动不画）: 灰菱形锚在 x=其位宽, 身份一律走
    # 图例条目(空数据代理线进自动图例), 五模型统一 —— 用户裁定 qwen3 的
    # tq/gptq-origin 也进图例, 不再用图内错层文字标注。
    ymin, ymax = ax.get_ylim()
    refs_in = sorted((r for r in refs if ymin * 0.9 <= r[1] <= ymax * 1.1),
                     key=lambda r: -r[1])
    legend_refs = set()
    for label, c4, ref_x in refs_in:
        if ref_x is None:
            print(f"[warn] 参考 {label!r} 无显式 bpw（旧格式），跳过 —— 需重建数据 CSV")
            continue
        ax.plot([ref_x], [c4], ls="none", marker="D", ms=4.5,
                markerfacecolor="white", markeredgecolor=REF_COLOR,
                markeredgewidth=1.0, zorder=2)
        legend_refs.add(label)
    for lab in sorted(legend_refs):  # 空数据带标签的代理线 → 自动进图例
        ax.plot([], [], ls="none", marker="D", ms=4.5, markerfacecolor="white",
                markeredgecolor=REF_COLOR, markeredgewidth=1.0, label=lab, zorder=2)

    ax.set_yscale("log")
    # qwen3 保持已验收的 rich 刻度（量程窄 ~1 个数量级, 全次刻度标数不挤）;
    # 四模型量程 1~3 个数量级（olmoe 低比特端 ppl 到 ~8157）, rich 主刻度
    # 10/15/20/30/50 与全标次刻度在相应 px/dec 下相邻标签互相叠字, 统一改
    # {1,2,5}×10^k 稀疏主刻度 + 次刻度不标数（尺寸统一后仍需要, 量程决定）。
    if model_id != "qwen3-30b-a3b":
        ax.yaxis.set_major_locator(FixedLocator(
            [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]))
        ax.yaxis.set_major_formatter(FuncFormatter(_plain))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        # 低比特端会塌到几千 ppl(olmoe camera@1.0≈8157), 大刻度扩到 10000;
        # 超出量程的刻度 FixedLocator 不会渲染, 对 qwen3 面板无影响。
        ticks = [10, 15, 20, 30, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FuncFormatter(_plain))
        # 次刻度: 量程 ≤2 个数量级时全标(与已验收的 qwen3 图一致);
        # 超过时只在 10~30 绞合带细标, 否则 11..29/40..90/... 全是数字
        lo, hi = ax.get_ylim()
        if lo > 0 and (hi / lo) > 100:
            ax.yaxis.set_minor_formatter(FuncFormatter(_minor_braid))
        else:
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

    # 图例: 与 qwen3 模板一致, 轴内右上 frameless; small 用紧凑参数防压曲线
    # (column 分支保持 matplotlib 默认间距, 不动已验收的 qwen3 渲染)
    leg = ax.legend(fontsize=p["font"] + p.get("leg_dfont", -0.5), frameon=False,
                    loc="upper right", handlelength=p.get("leg_handle", 1.6),
                    labelspacing=p.get("leg_spacing", 0.5), handletextpad=0.4,
                    borderaxespad=p.get("leg_pad", 0.5), labelcolor=INK_TICK)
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
                    help="缺省: column（五模型统一 qwen3 尺寸）")
    ap.add_argument("--build-qwen3", action="store_true",
                    help="从 logs/qwen3rr/RESULTS.txt 重建 qwen3 数据 CSV")
    ap.add_argument("--build-moe2", action="store_true",
                    help="从 src/viz/data/csv/moe2_gemq2__*.csv 重建四模型数据 CSV")
    _viz_dir = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--data-dir", default=os.path.join(_viz_dir, "data"))
    ap.add_argument("--out-dir", default="figs")
    args = ap.parse_args()

    csv_path = os.path.join(args.data_dir, f"result1_{args.model}.csv")
    if args.build_qwen3:
        build_qwen3("logs/qwen3rr/RESULTS.txt",
                    "logs/1104.7.energy.test.log",
                    os.path.join(_viz_dir, "data", "csv", "moe2_gemq2__qwen3-30ba3b.csv"), csv_path)
    if args.build_moe2:
        if args.model not in MOE2_SPECS:
            sys.exit(f"[!] --build-moe2 仅用于四模型 {list(MOE2_SPECS)}, "
                     f"qwen3 请用 --build-qwen3")
        build_moe2(args.model, csv_path)
    size = args.size or "column"
    plot_model(args.model, csv_path, args.out_dir, size)


if __name__ == "__main__":
    main()
