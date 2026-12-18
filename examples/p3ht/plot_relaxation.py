"""Compare segmentation before and after the fixed-box Q-Force relaxation."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from cube.polymer.segments import torsions

q = json.loads(Path("sites.json").read_text())
old = json.loads(Path("all-atom/segments.json").read_text())
ids = np.array([i-1 for s in old for i in s["ring_atoms"]]).reshape(24,20,5)
links = np.stack([ids[:,:-1,0],ids[:,:-1,4],ids[:,1:,1],ids[:,1:,0]],axis=2)
def angles(path):
    x = np.loadtxt(path,skiprows=2,usecols=(1,2,3))
    return abs((torsions(x[links].reshape(-1,4,3))+90)%180-90)
before, after = angles("all-atom/p3ht.xyz"), angles("relaxed.xyz")
assert np.array_equal(after>=45,np.loadtxt("relaxed-torsions.csv",delimiter=",").ravel()>=45)
ink = "#1A3447"
teal = "#067970"
blue = "#416792"
plt.rcParams.update({"font.family":["DejaVu Sans","Source Han Sans CN","Noto Sans CJK SC"],
        "font.size":11,"text.color":ink,"xtick.color":ink,"ytick.color":ink,"axes.labelcolor":ink,
        "axes.spines.right":False,"axes.spines.top":False,"axes.edgecolor":"#BAC9D3"})
fig = plt.figure(figsize=(12.9,8.5))
fig.text(.055,.935,"P3HT   /   全原子弛豫前后的共轭段",fontsize=22,weight="bold")
fig.text(.055,.883,"24 条链 × 20 个噻吩环     ·     固定周期盒     ·     Q-Force / GROMOS     ·     扭转角阈值 45°",fontsize=12)
fig.text(.945,.94,"CUBE    /    ROCKY",ha="right",color=teal,weight="bold",fontsize=13)
ax = fig.add_axes([.072,.131,.43,.652])
ax.set_title("01    弛豫后各链的分段   /   同一色块为一段",loc="left",pad=14,weight="bold",fontsize=13)
colors = [teal,blue,"#CD6D38","#755B98","#659044"]
for i,s in enumerate(q["sites"]):
    y=s["chain"]
    ax.add_patch(Rectangle((s["first"]-.5,y-.415),s["rings"],.83,facecolor=colors[i%5],edgecolor="white"))
    ax.text((s["first"]+s["last"])/2,y,str(s["rings"]),ha="center",va="center",fontsize=8,color="white")
ax.set(xlim=(.5,20.5),ylim=(24.5,.5),xticks=range(1,21),yticks=range(1,25),xlabel="重复单元编号",ylabel="链编号")
ax.tick_params(labelsize=9,length=0)
for spine in ax.spines.values(): spine.set_visible(False)
ax = fig.add_axes([.599,.573,.346,.211])
ax.set_title("02    偏离共平面的角度分布",loc="left",pad=14,fontsize=13,weight="bold")
edges = np.arange(0,91,10)
for v,shift,c,label in [(before,-2.1,"#A7B9CD","弛豫前"),(after,2.1,teal,"弛豫后")]:
    ax.bar(edges[:-1]+5+shift,np.histogram(v,edges)[0],4,color=c,label=label)
ax.axvline(45,color="#BA4A23",ls="--",lw=1.2)
ax.set(xticks=range(0,91,15),xlim=(0,90),xlabel="角度 (°)",ylabel="相邻环对数")
ax.legend(frameon=False,fontsize=9)
ax = fig.add_axes([.599,.14,.346,.236])
ax.set_title("03    阈值对共轭段数的影响",loc="left",pad=12,fontsize=13,weight="bold")
xx = np.arange(25,66)
for v,c in [(before,"#90A8C2"),(after,teal)]:
    series = [np.count_nonzero(v>=k)+24 for k in xx]
    ax.plot(xx,series,lw=2,color=c)
    ax.scatter([45],[series[20]],color=c)
    ax.text(46,series[20]+5,str(series[20]),color=c,weight="bold")
ax.set(xticks=range(25,66,10),xlabel="阈值 (°)",ylabel="共轭段数")
fig.text(.055,.025,"色块数字为段内环数。几何分段采用相邻噻吩环的 S–C–C–S 二面角，不能直接测定电子态离域长度。",color="#526C80",fontsize=10)
fig.savefig("relaxation.png",dpi=160)
