"""Run in the output directory with matplotlib and a CJK font."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from transport import read_frames, backbone

ink, green, orange, blue = "#183249", "#007C76", "#BA4A23", "#3663A1"
plt.rcParams.update({"font.family": ["DejaVu Sans", "Source Han Sans CN", "Noto Sans CJK SC"],
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 11, "text.color": ink, "axes.labelcolor": ink,
                     "xtick.color": ink, "ytick.color": ink, "axes.edgecolor": "#A2B5BF"})
frames = dict(read_frames())
result = json.loads(Path("kmc.json").read_text())
exact = result["exact"]
m = np.loadtxt("msd.csv", delimiter=",", skiprows=1)
fig = plt.figure(figsize=(13.2, 8.3), facecolor="white")
fig.text(.056, .935, "P3HT   /   从粗粒化堆积到空穴迁移率", weight="bold", fontsize=23)
fig.text(.057, .89, "24 条链 × 20 个重复单元    ·    300 K    ·    三维周期边界    ·    4,096 条独立单空穴轨迹", fontsize=12)
fig.text(.938, .94, "CUBE     /     ROCKY", color=green, weight="bold", ha="right", fontsize=13)

ax = fig.add_axes([.058, .216, .385, .61])
box, xyz, _ = frames[75000]
p, _ = backbone(frames[75000])
palette = ["#05847E", "#CA592D", "#43569B", "#6E9945", "#9E4679", "#3689B2", "#C48829", "#564278"]
for c, row in enumerate(p):
    x = xyz[row]
    w = x % box
    color = palette[c % len(palette)]
    segs = []
    for a, b, u, v in zip(w, w[1:], x, x[1:]):
        segs.append([a[:2], (a+v-u)[:2]])
        if np.linalg.norm(b[:2]-a[:2]) > 6:
            segs.append([(b+u-v)[:2], b[:2]])
    ax.add_collection(LineCollection(segs, lw=2, color=color, alpha=.83))
    ax.scatter(w[:, 0], w[:, 1], s=28, color=color, edgecolor="white", linewidth=.38, zorder=3)
ax.set(xlim=(0, box[0]), ylim=(0, box[1]), aspect="equal")
ax.set_xticks([])
ax.set_yticks([])
ax.set_facecolor("#F0F5F6")
for sp in ax.spines.values():
    sp.set_visible(True)
ax.set_title("01    末帧主链投影   /   XY 平面", loc="left", pad=11, fontsize=14, weight="bold")
fig.text(.058, .164, f"盒长 {box[0]/10:.2f} nm    ·    480 个主链珠子    ·    侧链省略", fontsize=11)
fig.text(.058, .119, f"{exact['sites']} 个有效共轭段    /    {exact['intra']} 条链内连接    /    {exact['inter']} 条链间连接", fontsize=11)

def panel(bottom, title, height=.14):
    a = fig.add_axes([.547, bottom, .394, height])
    a.set_title(title, loc="left", fontsize=13, pad=9, weight="bold")
    a.grid(axis="y", color="#E3E9EB")
    a.set_axisbelow(True)
    a.tick_params(labelsize=10)
    return a

a = panel(.678, "02    密度   /   g cm⁻³")
time = np.array(list(frames))*.004
density = np.array([480*166.28416*1.6605390666/box.prod() for box, _, _ in frames.values()])
a.axvspan(200, 300, color=green, alpha=.1, lw=0)
a.plot(time, density, color=green, lw=2.2)
a.text(250, .4, "采样", color=green, ha="center")
a.set(xlim=(0, 300), ylim=(0, 1.1), xticks=[0, 50, 100, 150, 200, 250, 300])
a.set_xticklabels(["0", "50", "100", "150", "200", "250", "300 ps"])
np.savetxt("density.csv", np.c_[time, density], delimiter=",", header="time_ps,density_g_cm3", comments="")
a = panel(.417, "03    去漂移均方位移   /   nm²")
t = m[:, 0]*1e9
msd = m[:, [4, 8, 12]].sum(axis=1)*1e18
a.plot(t, msd, color=green, lw=2, label="KMC")
use = t >= .5
a.plot(t[use], np.polyval(np.polyfit(t[use], msd[use], 1), t[use]), "--",
       color=orange, label="后半段拟合")
a.set_xlim(0, 1)
a.set_xticks(np.arange(6)*.2, ["0", "0.2", "0.4", "0.6", "0.8", "1.0 ns"])
a.legend(loc="upper left", frameon=False, fontsize=10)
a = panel(.134, "04    空穴迁移率   /   cm² V⁻¹ s⁻¹", .157)
a.set_xscale("log")
a.grid(axis="x", color="#DFE8EA")
a.plot([1e-4, 2e-4], [0, 0], color=orange, lw=6, solid_capstyle="round")
a.text(2.7e-4, 0, "1–2 × 10⁻⁴", va="center", color=orange)
for y, key, col in [(1, exact["mu_cm2_Vs"], blue), (2, result["kmc_mu_cm2_Vs"], green)]:
    a.scatter(key, y, s=50, color=col, zorder=5)
    a.text(key*.76, y, f"{key:.4g}", ha="right", va="center", color=col)
a.set_yticks([0, 1, 2], ["薄膜 TOF", "主方程", "KMC"])
a.set(xlim=(5e-5, .5), ylim=(-.5, 2.5))
fig.text(.057, .038, "实验参照   Ballantyne 等，2006，DOI 10.1117/12.680655。模拟采用有效耦合和高斯无序，验证计算流程，未做薄膜参数拟合。",
         color="#516476", fontsize=10.5)
fig.savefig("p3ht.png", dpi=170)
