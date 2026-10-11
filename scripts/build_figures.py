"""Editable vector architecture diagrams; no fabricated quantitative results."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT=Path(__file__).resolve().parents[1]
PALETTE=["#dcebf6","#e1f0e7","#f7e6d2","#eae2f3"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"svg.fonttype":"none","pdf.fonttype":42})

def diagram(name,nodes,edges,caption,width=12,height=4.4):
    fig,ax=plt.subplots(figsize=(width,height)); ax.set_xlim(0,12); ax.set_ylim(0,4.4); ax.axis("off")
    for a,b,label in edges:
        x0,y0,w0,h0,*_=nodes[a]; x1,y1,w1,h1,*_=nodes[b]
        if x1>x0:
            start=(x0+w0,y0+h0/2); end=(x1,y1+h1/2)
        elif y1>y0:
            start=(x0+w0/2,y0+h0);end=(x1+w1/2,y1)
        else:
            start=(x0+w0/2,y0);end=(x1+w1/2,y1+h1)
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=12,color="#46515c",linewidth=1.2,zorder=1,connectionstyle="arc3,rad=0"))
        if label:
            ax.text((start[0]+end[0])/2,(start[1]+end[1])/2+.14,label,ha="center",va="bottom",fontsize=8,
                    bbox=dict(facecolor="white",edgecolor="none",pad=.5),zorder=5)
    for index,(x,y,w,h,title,detail) in enumerate(nodes):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.04,rounding_size=0.1",
            facecolor=PALETTE[index%4],edgecolor="#46515c",linewidth=1,zorder=2))
        ax.text(x+w/2,y+h*.73,title,ha="center",va="center",fontsize=10,weight="bold",zorder=3)
        ax.text(x+w/2,y+h*.33,detail,ha="center",va="center",fontsize=9,zorder=3)
    ax.text(6,.18,caption,ha="center",va="center",fontsize=9)
    folder=ROOT/"paper"/"figures";folder.mkdir(parents=True,exist_ok=True)
    fig.tight_layout(pad=.3)
    fig.savefig(folder/f"{name}.svg",bbox_inches="tight")
    fig.savefig(folder/f"{name}.pdf",bbox_inches="tight")
    fig.savefig(folder/f"{name}.png",dpi=150,bbox_inches="tight")
    plt.close(fig)

def main():
    diagram("pipeline",[
        (.15,1.6,1.8,1.5,"Known bars","64 x 16 features\nRTH / causal filters"),
        (2.6,2.65,2.3,1.1,"Temporal encoder","N: 64 x 128"),
        (2.6,.8,2.3,1.1,"Two chart styles","2 x 3 x 192 x 256"),
        (5.65,1.7,2.5,1.45,"Visual + grounding","V: 2 x 64 x 128\nOHLC: 2 x 64 x 4"),
        (9,1.7,2.6,1.45,"Conditioned fusion","Aligned attention + gate\n3-class output")],
        [(0,1,"numeric"),(0,2,"render"),(2,3,"images"),(1,4,"N"),(3,4,"C, e, d")],
        "Shared-source views add inductive bias, not independent market information.")
    diagram("encoders",[
        (.2,2.6,2.5,1.2,"Numerical window","64 bars x 16 features"),
        (3.3,2.6,3,1.2,"Temporal Transformer","2 blocks / 4 heads\nd=128 / FF=256"),
        (.2,.65,2.5,1.2,"Chart panels","price:128 / volume:32\nRSI:32 rows"),
        (3.3,.65,3,1.2,"Panel CNN + pooling","width 256 -> 128 -> 64\nconcatenate panel channels"),
        (7.1,.65,2,1.2,"Visual tokens","1 Transformer block\n64 x 128"),
        (9.75,2.0,1.95,1.4,"Local attention","numeric queries\nvisual keys/values\npositions +/-1")],
        [(0,1,""),(2,3,""),(3,4,""),(1,5,"N"),(4,5,"V")],
        "Bidirectional historical-window attention never receives future bars.")
    diagram("grounding",[
        (.2,2.0,2.2,1.5,"Visual tokens only","V0 and V1\n(no numeric encoder)"),
        (3.1,2.0,2.4,1.5,"OHLC decoder","LayerNorm + MLP\nsigmoid / 64 x 4"),
        (6.3,2.0,2.4,1.5,"Fidelity checks","e: known-price MAE\nd: view disagreement"),
        (9.5,2.0,2.2,1.5,"Reliability factor","r = exp[-(e+d)/0.05]\ndescriptors detached"),
        (3.1,.45,2.4,.85,"Past OHLC target","Same price-panel scale")],
        [(0,1,""),(1,2,"reconstruct"),(4,2,"target"),(2,3,"e, d")],
        "Decoder learns via Smooth-L1; no future return enters the fidelity check.")
    diagram("fusion",[
        (.2,2.55,2.2,1.1,"Aligned views","C = mean(C0,C1)"),
        (3.25,2.55,2.9,1.1,"Conditioned gate","g = r sigmoid(MLP)\ninputs N,C,q,e,d"),
        (7.0,2.55,2.3,1.1,"Residual mixture","F = N + g(C-N)"),
        (9.85,2.55,1.9,1.1,"Prediction","mean pool\n3 logits"),
        (.2,.55,2.2,1.1,"Training losses","CE + aux CE\nconsistency + grounding"),
        (7.0,.55,4.75,1.1,"Frozen decisions","2024 calibration + threshold selection\n2025 test / transfer / style stress")],
        [(0,1,""),(1,2,"g"),(2,3,""),(3,5,"probabilities")],
        "Training weights 1 / 0.2 / 0.2 / 0.1 / 0.1; never tune on the final test.")

if __name__=="__main__":main()
