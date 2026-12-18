"""Plot the matched AA and CG torsions for one 24 × DP20 P3HT run."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

root = Path("all-atom")
s = json.loads((root/"segments.json").read_text())
with (root/"torsions.csv").open() as f:
    rows = list(csv.DictReader(f))
x = np.loadtxt(root/"p3ht.xyz", skiprows=2, usecols=(1, 2, 3))
bonds = np.loadtxt((root/"p3ht.data").read_text().split("\nBonds\n")[1].splitlines(),
                   dtype=int, usecols=(2, 3))-1
t, cg = [np.array([float(r[k]) for r in rows]).reshape(24, 19)
         for k in ("twist_deg", "cg_twist_deg")]
segments = np.zeros((24, 20), dtype=int)
for part in s:
    segments[part["chain"]-1, part["first"]-1:part["last"]] = part["fragment"]
# Show the most extended chain to reduce projection overlap.
paths = [[k-1 for g in s if g["chain"] == i for k in g["ring_atoms"][::5]] for i in range(1, 25)]
chain = int(np.argmax([np.linalg.norm(x[p[-1]]-x[p[0]]) for p in paths]))
rings = x[paths[chain]]
_, _, axes = np.linalg.svd(rings-rings.mean(0), full_matrices=False)
if (rings[-1]-rings[0]) @ axes[0] < 0:
    axes[0] *= -1
u = x @ axes[:2].T
ink, teal, red, muted = "#173850", "#00827E", "#B7412F", "#677D91"
palette = ["#02857C", "#495DB1", "#BE551F", "#746296", "#41873A"]
plt.rcParams.update({"font.family": ["DejaVu Sans","Source Han Sans CN","Noto Sans CJK SC"],
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 11,
                     "text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
                     "axes.edgecolor": "#C3D1D8"})
fig = plt.figure(figsize=(12.8, 8.2))
fig.text(.058,.932,"P3HT   /   全原子回映射与共轭段识别", fontsize=22, weight="bold")
fig.text(.058,.885,f"24 条链    ·    480 个噻吩环    ·    {len(x):,} 个原子    ·    {len(s)} 个几何共轭段", fontsize=13)
fig.text(.94,.937,"CUBE    /    ROCKY", ha="right", color=teal, weight="bold", fontsize=13)
top = fig.add_axes([.055, .54, .89, .275])
top.set_axis_off()
top.set_aspect("equal")
sel = (bonds[:,0]//502 == chain)
top.add_collection(LineCollection(u[bonds[sel]], colors="#B8C6D0", linewidths=1.1))
for part in s:
    if part["chain"] == chain+1:
        indices = np.array(part["ring_atoms"])-1
        mask = np.isin(bonds, indices).all(axis=1)
        color = palette[(part["fragment"]-1) % len(palette)]
        top.add_collection(LineCollection(u[bonds[mask]], colors=color, linewidths=2.4))
        top.scatter(*u[indices].T, s=20, color=color, zorder=4)
        top.scatter(*u[indices[::5]].T, s=54, color="#F2BB45", edgecolor=ink, linewidth=.55, zorder=5)
top.autoscale()
top.margins(.025)
fig.text(.058,.831,f"01     第 {chain+1} 条链的展开投影    /    主链按段着色，黄色为硫，浅灰为其余化学键", fontsize=12, weight="bold")
left = fig.add_axes([.07,.16,.515,.276])
idx = np.arange(1,20)
left.set_title("02     同一条链的相邻环扭转角   /   °", loc="left", fontsize=12, pad=12, weight="bold")
left.axhspan(45,90,color="#FAEFEB")
left.axhline(45,color=red,lw=1,ls="--")
left.plot(idx,cg[chain],"o--",ms=4,lw=1.2,color=muted,label="原始粗粒代理角")
left.plot(idx,t[chain],"o-",ms=5,lw=2,color=teal,label="回映射环间扭转角")
left.set(xticks=idx,yticks=[0,15,30,45,60,75,90], xlim=(.5,19.5),ylim=(0,90))
left.tick_params(labelsize=9)
left.set_xlabel("连接编号（第 i 环与第 i+1 环）")
left.legend(loc="upper left",bbox_to_anchor=(-.02,-.24),ncol=2,frameon=False,fontsize=10)
right = fig.add_axes([.665,.16,.28,.276])
right.set_title("03     全部链的分段阈值敏感性", loc="left", fontsize=12, pad=12, weight="bold")
cut = [30,40,45,50,60]
values = [(t >= c).sum()+24 for c in cut]
bars = right.bar(range(5), values,color=["#A7C8C9", "#A7C8C9",teal,"#A7C8C9","#A7C8C9"],width=.62)
right.bar_label(bars, padding=3, fontsize=10)
right.set_xticks(range(5), [f"{c}°" for c in cut])
right.set_ylim(0, max(values)*1.2)
right.set_xlabel("偏离共平面的角度阈值")
right.set_ylabel("共轭段总数")
fig.text(.059,.03,"几何判据    S–C–C–S 二面角偏离 0° 或 180° 达到 45° 时切分。回映射受原始粗粒化构象约束，分段未使用电子波函数。",fontsize=10,color=muted)
fig.savefig("backmap.png",dpi=175)
