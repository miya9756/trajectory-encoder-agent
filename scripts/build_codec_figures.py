#!/usr/bin/env python3
"""Build explanatory codec diagrams (schematics, not benchmark results).

Requires the project's reports extra. All inputs are tiny deterministic examples.
Run with one CPU / explicit limits as described in the illustrated guide.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle
import numpy as np

INK, MUTED, TEAL, BLUE, ORANGE, RED = "#173349", "#5d7180", "#087f81", "#3485b8", "#d9902f", "#bf5262"
PALE, GRID = "#eaf4f3", "#e2e9ee"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11,
    "text.color":INK, "axes.labelcolor":INK, "axes.edgecolor":GRID,
    "xtick.color":MUTED, "ytick.color":MUTED,
    "svg.fonttype":"none", "svg.hashsalt":"trajectory-codec-guide-v1"})


def canvas(title, subtitle, size=(11.8, 4.8)):
    fig = plt.figure(figsize=size, facecolor="white")
    fig.text(.035,.94,title,fontsize=17,fontweight="bold",color=INK)
    fig.text(.035,.885,subtitle,fontsize=10.5,color=MUTED)
    return fig


def save(fig, output, name):
    output.mkdir(parents=True,exist_ok=True)
    for ext in ("pdf","svg","png"):
        p=output/f"{name}.{ext}"
        meta={"CreationDate":None,"ModDate":None} if ext=="pdf" else {"Date":None} if ext=="svg" else None
        fig.savefig(p,dpi=150,facecolor="white",metadata=meta)
        if ext=="svg":p.write_text("\n".join(s.rstrip() for s in p.read_text().splitlines())+"\n")
    plt.close(fig)


def clean(ax):
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(color=GRID,linewidth=.6,alpha=.7)
    ax.set_axisbelow(True)


def node(ax,x,y,w,h,text,color=PALE,size=10):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,
        boxstyle="round,pad=0.008,rounding_size=.018",facecolor=color,edgecolor=GRID,lw=.8))
    ax.text(x,y,text,ha="center",va="center",fontsize=size,color=INK)


def arrow(ax,a,b,label=None,color=TEAL):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=12,color=color,lw=1.4))
    if label:ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+.04,label,fontsize=9,ha="center",color=color)


def contract(output):
    fig=canvas("What is compressed, and what must survive?","One field = persistent track rows + actual timestamps + visibility + 2D/3D coordinates.")
    ax=fig.add_axes([.04,.19,.28,.58]);mask=np.ones((6,10));mask[1,3:5]=0;mask[4,:4]=0;mask[5,7:]=0
    ax.imshow(mask,cmap=matplotlib.colors.ListedColormap(["#f1f3f5",TEAL]),vmin=0,vmax=1,aspect="auto")
    ax.set_xticks([0,3,6,9],["0","0.3","1.2","2.8"]);ax.set_yticks(range(6),[f"ID {i}" for i in range(6)])
    ax.set_xlabel("Stored source time (nonuniform)");ax.set_title("Visibility is part of the data",fontsize=12,pad=12)
    ax.set_xticks(np.arange(-.5,10,1),minor=True);ax.set_yticks(np.arange(-.5,6,1),minor=True);ax.grid(which="minor",color="white",lw=2);ax.tick_params(which="minor",length=0)
    ax=fig.add_axes([.39,.2,.24,.55]);ax.set_aspect("equal");ax.set_xlim(-1.4,1.4);ax.set_ylim(-1.25,1.3);ax.axis("off")
    ax.add_patch(Circle((0,0),1,facecolor=PALE,edgecolor=TEAL,linestyle="--"))
    ax.scatter([0,.55],[0,.35],s=[50,60],color=[BLUE,ORANGE],zorder=3)
    arrow(ax,(0,0),(.55,.35));ax.text(-.02,-.18,"source",color=BLUE,ha="center");ax.text(.57,.52,"decoded",color=ORANGE,ha="center")
    ax.text(0,1.12,r"$\|X-\widehat X\|_2\leq\epsilon$",ha="center",fontsize=15);ax.text(0,-1.16,"One error ball per visible sample",ha="center",fontsize=10)
    ax=fig.add_axes([.70,.18,.27,.59]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off")
    for y,label,c in [( .84,"Coordinate representation",PALE),(.65,"Timestamps + visibility", "#eef2f7"),(.46,"IDs / ordering + model metadata","#eef2f7"),(.27,"Headers, descriptors, checksum","#eef2f7")]:node(ax,.5,y,.95,.14,label,c,9.5)
    ax.text(.5,.03,"Compare COMPLETE packet bytes",ha="center",fontweight="bold",color=TEAL,fontsize=10)
    fig.text(.035,.045,"Strict mode preserves all observations. A tolerance at input sample times does not certify every intermediate time.",fontsize=10,color=MUTED)
    save(fig,output,"01-contract")


def predictive(output):
    fig=canvas("Dense coding: change the numbers, then compress the bytes","Loss comes from quantization; integer differences, permutations and byte shuffles are reversible.",size=(11.8,6.6))
    ax=fig.add_axes([.045,.52,.42,.29]);ax.set_xlim(-.5,3.5);ax.set_ylim(-1,4.0);ax.axis("off")
    vals=[[10,12,14,16],[10,2,2,2],[10,-8,0,0]]
    for r,(label,v) in enumerate(zip(["quantized", "first difference", "second difference"],vals)):
        y=3-r*1.25
        ax.text(-.45,y,label,fontsize=10,ha="left")
        for j,z in enumerate(v):node(ax,.8+j*.69,y-.42,.60,.52,str(z),PALE if r else "#eef2f7",11)
    ax.text(-.45,-.8,"Reset at each track; keep initial conditions.",color=MUTED,fontsize=9)
    ax=fig.add_axes([.57,.53,.36,.27]);ax.set_xlim(-.3,5.3);ax.set_ylim(-.8,2.8);ax.axis("off")
    for y,shuffle in [(2,False),(.45,True)]:
        for i in range(16):
            k=i%4 if not shuffle else i//4
            ax.add_patch(Rectangle((i*.32,y),.30,.45,facecolor=[TEAL,BLUE,ORANGE,RED][k],edgecolor="white"))
        ax.text(0,y+.62,"sample bytes" if not shuffle else "byte lanes grouped",fontsize=10)
    arrow(ax,(2.5,1.9),(2.5,1.1));ax.text(2.8,1.4,"shuffle",fontsize=10,color=TEAL)
    ax=fig.add_axes([.06,.12,.38,.28]);x=np.arange(7);y=np.array([.15,1.11,1.86,3.09,3.82,5.02,6.08]);z=np.rint(y)
    ax.plot(x,y,"o-",color=BLUE,label="source");ax.step(x,z,where="mid",color=ORANGE,label="quantized grid")
    ax.set_xlabel("visible observation index");ax.set_ylabel("one coordinate");ax.legend(fontsize=8,loc="upper left");clean(ax)
    ax=fig.add_axes([.57,.12,.36,.29]);ax.set_xlim(0,4.5);ax.set_ylim(0,3.5);ax.axis("off")
    for x,y,label in [(1,2.6,"previous track,\nprevious time"),(3.5,2.6,"previous track,\ncurrent time"),(1,.7,"current track,\nprevious time"),(3.5,.7,"current\nresidual")]:
        node(ax,x,y,1.55,.8,label,PALE if x==3.5 and y==.7 else "#eef2f7",8.5)
    arrow(ax,(1.8,.7),(2.65,.7));arrow(ax,(3.5,2.15),(3.5,1.15));arrow(ax,(1.6,2.1),(2.85,1.1))
    ax.text(2.25,3.4,"field-predict: time × Morton-ordered tracks",ha="center",fontsize=10,fontweight="bold")
    fig.text(.035,.035,"Adaptive delta chooses order 0/1/2 per track. Auto-predict compares several predictive payloads. All must pass a decoded audit.",fontsize=10,color=MUTED)
    save(fig,output,"02-predictive")


def temporal(output):
    fig=canvas("Temporal sparsity: store spans instead of every sampled position","All temporal variants share a quantized piecewise polynomial representation; they differ in how spans are chosen.",size=(11.8,5.0))
    ax=fig.add_axes([.055,.23,.43,.53]);t=np.linspace(0,1,25);y=np.where(t<.5,.3+.8*t,.7-.9*(t-.5)+.7*(t-.5)**2)
    ax.fill_between(t,y-.06,y+.06,color=PALE,label="illustrative tolerance band")
    ax.plot(t,y,color=ORANGE,lw=2,label="decoded spans");ax.scatter(t,y+np.sin(t*37)*.018,s=18,color=BLUE,label="source samples",zorder=3)
    ids=[0,12,24];ax.scatter(t[ids],y[ids],s=75,facecolor="white",edgecolor=ORANGE,lw=2,zorder=4)
    ax.annotate("Tangent can break\nat a shared endpoint",(.5,.7),(.57,.37),fontsize=9,arrowprops={"arrowstyle":"->","color":MUTED})
    ax.set_xlabel("actual source time");ax.set_ylabel("one coordinate");ax.legend(fontsize=8,loc="lower left");clean(ax)
    ax=fig.add_axes([.55,.23,.41,.55]);ax.set_xlim(-.4,5.4);ax.set_ylim(-.9,2.2);ax.axis("off")
    positions={0:(0,0),1:(1,0),2:(2,0),3:(3,0),4:(4,0),5:(5,0)}
    for a,b,radius in [(0,1,.26),(1,3,.35),(3,5,.42),(0,3,.50),(2,4,.25),(4,5,.25)]:
        p=FancyArrowPatch(positions[a],positions[b],connectionstyle=f"arc3,rad=-{radius}",arrowstyle="-|>",mutation_scale=10,color="#b6c5cf",lw=1)
        ax.add_patch(p)
    for a,b,deg in [(0,2,1),(2,5,2)]:
        ax.add_patch(FancyArrowPatch(positions[a],positions[b],connectionstyle="arc3,rad=.40",arrowstyle="-|>",mutation_scale=12,color=TEAL,lw=2.6))
        ax.text((a+b)/2,-.54 if a==0 else -.78,f"p={deg}, cost={5+deg*2*4} B",color=TEAL,fontsize=9,ha="center")
    for i,(x,y0) in positions.items():ax.scatter(x,y0,s=210,color="white",edgecolor=INK,zorder=5);ax.text(x,y0,str(i),fontsize=9,ha="center",va="center",zorder=6)
    ax.text(2.5,1.9,"An admitted span is a directed graph edge",fontsize=10.5,ha="center",fontweight="bold")
    ax.text(2.5,1.32,r"$F(j)=\min_{i\to j}\{F(i)+c(i,j)\}$",ha="center",fontsize=16)
    ax.text(2.5,.8,"DP finds a cheapest path in this finite graph.",ha="center",fontsize=9,color=MUTED)
    fig.text(.035,.075,"Edge labels illustrate D=2 and 4-byte control integers. Seeds and common metadata cost extra. Graph topology is schematic.",fontsize=10,color=MUTED)
    fig.text(.035,.025,"The DP objective is additive pre-entropy bytes, not final Zstd size. Greedy and recursive split variants use other partition rules.",fontsize=10,color=MUTED)
    save(fig,output,"03-temporal")


def layouts(output):
    fig=canvas("Group and reorder sparse records without changing the trajectories","Group by actual stored control-vector count, including each visibility-run seed. Store the permutation so original IDs return.",size=(11.8,5.2))
    ax=fig.add_axes([.035,.24,.94,.55]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off")
    counts=[3,5,3,4,5,4];order=[0,2,3,5,1,4]
    for k,mode in enumerate([False,True]):
        x=.005+k*.31
        ax.text(x,.98,"Original record order" if not mode else "Bucketed + motion order",fontsize=11,fontweight="bold")
        for row,i in enumerate(order if mode else range(6)):
            y=.79-row*.13;ax.text(x,y,f"ID {i}",fontsize=9,va="center")
            for j in range(counts[i]):ax.add_patch(Rectangle((x+.055+j*.032,y-.04),.028,.08,facecolor=[TEAL,BLUE,ORANGE][counts[i]-3]))
    arrow(ax,(.245,.49),(.294,.49))
    for y,title,detail in [(.81,"Control differences","within each visible run"),(.50,"Seed differences","across ordered runs; grouped only"),(.19,"Byte lanes + Zstd","auto measures complete packets")]:
        node(ax,.82,y,.32,.19,title+"\n"+detail,PALE,9)
    arrow(ax,(.54,.5),(.645,.5));arrow(ax,(.82,.70),(.82,.61));arrow(ax,(.82,.39),(.82,.30))
    fig.text(.035,.14,"Motion / Morton ordering uses compact descriptors. PLAS-inspired ordering arranges related records on a small bounded grid.",fontsize=10,color=MUTED)
    fig.text(.035,.085,"The same integer controls decode exactly after inverse transforms. A reversible layout adds no geometric error.",fontsize=10,color=MUTED)
    fig.text(.035,.03,"Optional dropping is a separate, explicit policy: keep identities, mark removed tracks NaN, and report track AND sample coverage.",fontsize=10,color=RED)
    save(fig,output,"04-layouts")


def shared(output):
    fig=canvas("Spatial sharing: one common motion model, many small corrections","Every shared predictor is serialized and decoded before the residual is formed. Final positions, not model fit alone, are audited.",size=(11.8,6.8))
    axes=[fig.add_axes(r) for r in ([.045,.51,.42,.28],[.55,.51,.41,.28],[.045,.12,.42,.28],[.55,.12,.41,.28])]
    ax=axes[0];t=np.linspace(0,1,40);a=np.c_[t,np.sin(t*2)*.5];ax.plot(*a.T,color=TEAL,lw=3)
    for dy in [-.3,.25,.55]:ax.plot(a[:,0],a[:,1]+dy,color=BLUE,lw=1);ax.plot([.5,.5],[np.sin(1)*.5,np.sin(1)*.5+dy],color=RED,lw=1)
    ax.set_title("Anchors: borrow a nearby motion",loc="left",fontweight="bold",fontsize=11);ax.set_xlabel("time");ax.set_ylabel("displacement");ax.set_yticks([]);clean(ax)
    ax=axes[1];ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off");ax.set_title("Basis: share a few time patterns",loc="left",fontweight="bold",fontsize=11)
    for k,(x,w,h,label,c) in enumerate([(.05,.17,.68,"tracks × (time · coords)",BLUE),(.34,.12,.68,"weights",ORANGE),(.55,.23,.26,"basis curves",TEAL),(.85,.12,.68,"residual",RED)]):
        ax.add_patch(Rectangle((x,.48-h/2),w,h,facecolor=c,alpha=.22,edgecolor=c));ax.text(x+w/2,.48,label,ha="center",va="center",fontsize=9,rotation=90 if k!=2 else 0)
    ax.text(.265,.46,"≈",fontsize=21);ax.text(.49,.46,"×",fontsize=21);ax.text(.80,.46,"+",fontsize=21)
    ax=axes[2];s=np.array([[0,0],[1,0],[1,1],[0,1],[0,0]]);A=np.array([[1.2,.4],[.2,.9]]);b=np.array([1.5,.2]);z=s@A.T+b
    ax.plot(*s.T,"o-",color=BLUE,ms=4);ax.plot(*z.T,"o-",color=TEAL,ms=4)
    for p,q in zip(s[:4],z[:4]):ax.plot([p[0],q[0]],[p[1],q[1]],color=GRID,lw=1)
    ax.set_aspect("equal");ax.axis("off");ax.set_title("Affine: translate, rotate, scale, shear",loc="left",fontweight="bold",fontsize=11)
    ax.text(.5,-.05,r"$P_i(t)=s_i+F_i[C(t)-C(\tau_i)]$",transform=ax.transAxes,ha="center",fontsize=11.5)
    ax=axes[3];ax.set_title("Rigid groups: separate moving objects",loc="left",fontweight="bold",fontsize=11)
    s=np.array([[0,0],[.8,0],[.8,.6],[0,.6],[0,0]])
    for j,c in [(0,TEAL),(1,ORANGE)]:
        theta=.4-j*.75;R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        p=s+np.array([j*2,0]);q=s@R.T+np.array([j*2+.15,1.25]);ax.plot(*p.T,"o--",color=c,ms=3,alpha=.6);ax.plot(*q.T,"o-",color=c,ms=3)
        arrow(ax,tuple(p.mean(axis=0)),tuple(q.mean(axis=0)),color=c)
    ax.set_aspect("equal");ax.axis("off")
    fig.text(.035,.035,r"Decode: $\widehat X=\operatorname{cast}_{source}(P_{decoded}+\widehat R)$. Model parameters, assignments, seeds and residual packets all cost bytes.",fontsize=10.5,color=MUTED)
    save(fig,output,"05-shared-motion")


def transforms(output):
    fig=canvas("Transform coding: represent the field in a different basis","A compact coefficient set can help, but only the decoded sample audit decides whether the representation is acceptable.",size=(11.8,4.9))
    ax=fig.add_axes([.055,.27,.25,.48]);t=np.linspace(0,1,50);trend=.2+.6*t;y=trend+.25*np.sin(2*np.pi*t)
    ax.plot(t,y,color=BLUE,lw=2,label="source");ax.plot(t,trend,"--",color=TEAL,label="endpoint trend")
    ax.plot(t,y-trend,color=ORANGE,label="DCT residual");ax.set_xlabel("actual time");ax.set_title("DCT per visible run",loc="left",fontweight="bold",fontsize=11);ax.legend(fontsize=8,loc="upper left");clean(ax)
    ax=fig.add_axes([.38,.26,.25,.49]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off");ax.set_title("PCA on flattened track blocks",loc="left",fontweight="bold",fontsize=11)
    for x,w,h,c,label in [( .01,.18,.62,BLUE,"field"),(.31,.10,.62,TEAL,"U"),(.51,.20,.18,TEAL,"V"),(.84,.14,.62,RED,"residual")]:
        ax.add_patch(Rectangle((x,.50-h/2),w,h,facecolor=c,alpha=.25,edgecolor=c));ax.text(x+w/2,.50,label,fontsize=9.5,ha="center",va="center",rotation=90 if label=="residual" else 0)
    ax.text(.22,.47,"≈",fontsize=17);ax.text(.435,.47,"×",fontsize=17);ax.text(.75,.47,"+",fontsize=17)
    ax.text(.5,.04,"Stored factors + quantized correction",ha="center",fontsize=8.7,color=MUTED)
    ax=fig.add_axes([.70,.24,.26,.52]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off");ax.set_title("Optional ZFP backend",loc="left",fontweight="bold",fontsize=11)
    node(ax,.5,.78,.90,.20,"Dense coordinate tensor\n+ exact visibility mask","#eef2f7",9.5)
    node(ax,.5,.43,.90,.20,"Native ZFP tolerance trial",PALE,9.5)
    node(ax,.5,.12,.90,.20,"Decode → audit → keep / reject","#eef2f7",9.5)
    arrow(ax,(.5,.66),(.5,.55));arrow(ax,(.5,.31),(.5,.24))
    fig.text(.035,.13,"DCT keeps a quantized frequency prefix (and exact endpoints). PCA stores quantized residuals against the saved low-rank factors.",fontsize=10,color=MUTED)
    fig.text(.035,.075,"zfp-delta subtracts a first-visible anchor, not temporal differences. Tuned ZFP variants compare a finite tolerance list.",fontsize=10,color=MUTED)
    fig.text(.035,.025,"All panels are explanatory examples; their shapes and sizes are not compression measurements.",fontsize=10,color=MUTED)
    save(fig,output,"06-transforms")


def audit_flow(output):
    fig=canvas("The crucial order: save the predictor before computing the correction","Residuals must match the predictor the decoder will actually reconstruct, including parameter quantization.",size=(11.8,4.4))
    ax=fig.add_axes([.035,.18,.93,.60]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off")
    for x,y,w,label in [(.12,.78,.22,"Fit a shared model"),(.42,.78,.27,"Serialize → decode model"),(.79,.78,.32,"R = X − decoded predictor"),(.79,.25,.32,"Encode → decode residual"),(.42,.25,.27,"Add predictor + residual"),(.12,.25,.22,"Cast + audit vs source")]:
        node(ax,x,y,w,.22,label,PALE,9.5)
    for a,b in [((.24,.78),(.275,.78)),((.565,.78),(.62,.78)),((.79,.65),(.79,.38)),((.62,.25),(.565,.25)),((.275,.25),(.24,.25))]:arrow(ax,a,b)
    fig.text(.035,.11,"A small model-fit error is not enough: separately rounded model and residual terms can otherwise add up beyond epsilon.",fontsize=10,color=MUTED)
    fig.text(.035,.045,"Publish only after the final decoded packet passes maximum Euclidean error, identity, timestamp, dtype, visibility and coverage checks.",fontsize=10,color=MUTED)
    save(fig,output,"08-decoder-audit")


def build(output):
    for fn in (contract,predictive,temporal,layouts,shared,transforms,audit_flow):fn(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output-dir",type=Path,default=Path("docs/codec-guide/figures"));a=p.parse_args();build(a.output_dir)
