#!/usr/bin/env python3
"""Render the two mesh-method schematics as PNG/SVG, without running a codec.

Requires the reports extra. The examples are explanatory and do not show a
measured fit, error or compression ratio. No PDF is authored by this builder.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
INK, MUTED, TEAL, ORANGE, RED = "#173349", "#5d7180", "#087f81", "#d9902f", "#bc5c69"
BLUE, LINE, PALE = "#3485b8", "#dfe8ed", "#eaf4f3"


def build(output_dir: Path):
    """Write ``mesh-methods.png`` and ``mesh-methods.svg`` to the supplied path."""
    from trajectory_codec.mesh.mesh_graph import tree

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11,
                         "svg.fonttype":"none", "svg.hashsalt":"mesh-methods-v1"})
    fig = plt.figure(figsize=(14.8, 6.8), facecolor="#f4f7fa")
    ax = fig.add_axes([0,0,1,1]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")

    def text(x,y,label,size=11,color=INK,weight="normal",ha="left",va="center"):
        ax.text(x,y,label,fontsize=size,color=color,fontweight=weight,
                ha=ha,va=va,linespacing=1.30,transform=ax.transAxes)

    def box(x,y,w,h,color="white",edge="none"):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=.012",
            facecolor=color,edgecolor=edge,linewidth=.8,transform=ax.transAxes))

    def arrow(start,stop,color=TEAL,**kwargs):
        ax.add_patch(FancyArrowPatch(start,stop,arrowstyle="-|>",color=color,
            mutation_scale=12,linewidth=1.4,transform=ax.transAxes,**kwargs))

    text(.030,.946,"Two additional choices for a fixed-topology mesh",21,weight="bold")
    text(.030,.895,"Share coarse control motion, or predict integer coordinates along the mesh's actual edges.",12.5,MUTED)
    for x,w in ((.025,.315),(.355,.315),(.685,.290)):box(x,.115,w,.715)
    text(.043,.788,"A   Shared control motion",14,weight="bold")
    text(.373,.788,"B   Topology-aware integers",14,weight="bold")
    text(.703,.788,"C   Position guarantee",14,weight="bold")

    # A planar XYZ tile has only two active axes, hence four virtual controls.
    p = fig.add_axes([.065,.438,.235,.282]);p.set(xlim=(-.18,1.25),ylim=(-.18,1.28));p.set_aspect("equal");p.axis("off")
    grid=np.linspace(0,1,6)
    for v in grid:
        p.plot(grid,np.full(6,v),color=LINE,lw=.9,zorder=0)
        p.plot(np.full(6,v),grid,color=LINE,lw=.9,zorder=0)
    xx,zz=np.meshgrid(grid,grid)
    p.scatter(xx,zz,s=15,color=BLUE,zorder=2)
    corners=[(0,0),(1,0),(0,1),(1,1)]
    displacements=[(-.07,.08),(.12,.10),(-.07,.14),(.17,.19)]
    labels=[r"$C_{00}$",r"$C_{10}$",r"$C_{01}$",r"$C_{11}$"]
    for (x,z),(dx,dz),label in zip(corners,displacements,labels):
        p.scatter(x,z,s=95,facecolor="white",edgecolor=ORANGE,lw=2,zorder=4)
        p.add_patch(FancyArrowPatch((x,z),(x+dx,z+dz),arrowstyle="-|>",mutation_scale=11,
                                  color=TEAL,lw=1.5,zorder=3))
        p.text(x+(-.06 if x==0 else .04),z+(-.12 if z==0 else .21),label,
               fontsize=11,color=ORANGE,ha="right" if x==0 else "left")
    p.text(.50,.48,r"$W_{ic}$",fontsize=15,color=INK,ha="center",va="center",
           bbox=dict(facecolor="white",edgecolor="none",pad=1.2))
    text(.183,.418,"Planar tile: 4 virtual controls",10.5,MUTED,ha="center")
    text(.043,.358,r"$P_i(t)=s_i+\sum_c W_{ic}[\widehat C_c(t)-\widehat C_c(\tau_i)]$",12)
    text(.043,.305,"Decode the saved model first.",11,TEAL,weight="bold")
    text(.043,.260,r"$R=X-P,\qquad\widehat X=\mathrm{cast}_{\rm source}(P+\widehat R)$",12)
    text(.043,.196,"Weights come from decoded seeds;\ncontrol curves and corrections are stored.",10.5,MUTED)

    # B uses the exact BFS routine on a small triangulated grid.
    p = fig.add_axes([.414,.446,.20,.268]);p.set(xlim=(-.15,1.15),ylim=(-.15,1.15));p.set_aspect("equal");p.axis("off")
    n=5;xx,zz=np.meshgrid(np.linspace(0,1,n),np.linspace(0,1,n));vertices=np.c_[xx.ravel(),zz.ravel()]
    faces=[]
    for i in range(n-1):
        for j in range(n-1):
            a=i*n+j;faces.extend([(a,a+1,a+n),(a+1,a+n+1,a+n)])
    faces=np.asarray(faces,np.int32)
    for triangle in faces:p.add_patch(Polygon(vertices[triangle],closed=True,facecolor="none",edgecolor=LINE,lw=.8))
    parents,order=tree(faces,len(vertices))
    for i,parent in enumerate(parents):
        if parent>=0:p.plot(*vertices[[parent,i]].T,color=TEAL,lw=1.7,zorder=2)
    p.scatter(*vertices.T,s=18,color=TEAL,zorder=3)
    p.scatter(*vertices[0],s=65,color=ORANGE,zorder=4)
    for i in (0,1,5,6,12,24):
        p.text(vertices[i,0]+.04,vertices[i,1]-.055,str(i),fontsize=9.5,color=INK)
    text(.513,.418,"Stable BFS forest over triangle edges",10.5,MUTED,ha="center")
    text(.373,.358,r"$Q_i=\mathrm{round}((X_i-o)/q)$",12)
    text(.373,.310,r"$G_i=Q_i-Q_{\mathrm{parent}(i)}$",12)
    for x,w,label in [(.373,.090,"Spatial\nintegers"),(.476,.084,"Time\nΔ / Δ²"),(.575,.077,"Zstd")]:
        box(x,.205,w,.075,PALE)
        text(x+w/2,.242,label,10.3,TEAL,weight="bold",ha="center")
    arrow((.465,.242),(.474,.242));arrow((.562,.242),(.573,.242))
    text(.373,.158,"Differences are reversible; quantization is audited.",9.6,MUTED)

    # C shows the same barycentric point in triangles with perturbed vertices.
    p = fig.add_axes([.727,.495,.21,.205]);p.set(xlim=(-.1,1.15),ylim=(-.1,1.0));p.set_aspect("equal");p.axis("off")
    source=np.array([[.0,.0],[1.,.1],[.35,.85]])
    decoded=source+np.array([[.03,.05],[.04,-.02],[-.025,.03]])
    p.add_patch(Polygon(source,closed=True,facecolor=BLUE,alpha=.10,edgecolor=BLUE,lw=1.6))
    p.add_patch(Polygon(decoded,closed=True,facecolor=ORANGE,alpha=.08,edgecolor=ORANGE,lw=1.6))
    p.scatter(*source.T,s=22,color=BLUE);p.scatter(*decoded.T,s=22,color=ORANGE)
    weights=np.array([.2,.4,.4]);a=weights@source;b=weights@decoded
    p.plot(*np.stack((a,b)).T,color=RED,lw=2);p.scatter(*a,color=BLUE,s=25);p.scatter(*b,color=ORANGE,s=25)
    text(.830,.463,"Same triangle + same barycentric weights",10,MUTED,ha="center")
    text(.703,.410,r"$\|\sum_j\lambda_j(v_j-\widehat v_j)\|_2\leq\epsilon$",13)
    text(.703,.365,r"$\lambda_j\geq0,\quad\sum_j\lambda_j=1$",12)
    text(.703,.310,"Identical faces; every vertex retained.",10.5,TEAL,weight="bold")
    text(.703,.260,"Trajectory policies: 128-track packets.\nGraph reference: one bounded whole mesh.",10.2,MUTED)
    text(.703,.193,"Both count faces, times and metadata.\nThe mesh agent compares complete archives.",10.2,MUTED)

    text(.030,.075,"The position bound covers original frame times; it does not certify normals, triangle orientation or collision-free cloth.",10.5,MUTED)
    text(.030,.031,"Schematic examples, not benchmark measurements. The control lattice is a prototype, not the 2026 mean-value-coordinate cage method.",10.1,MUTED)
    paths={}
    for ext in ("png","svg"):
        path=output_dir/f"mesh-methods.{ext}"
        metadata={"Date":None} if ext=="svg" else None
        fig.savefig(path,dpi=160,facecolor=fig.get_facecolor(),metadata=metadata)
        if ext=="svg":path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines())+"\n")
        paths[ext]=path
    plt.close(fig)
    return paths


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,default=ROOT/"docs/demos/cloth/figures")
    a=p.parse_args()
    for path in build(a.output_dir).values():print(path)


if __name__=="__main__":main()
