"""Generate the method framework diagram (vector PDF/SVG, editable source)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

def box(ax,x,y,w,h,text,fc="#EAF2FB",ec="#2C5F8A",fs=9,weight="normal"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.08",
                 fc=fc,ec=ec,lw=1.2))
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=fs,weight=weight,wrap=True)

def arrow(ax,x1,y1,x2,y2,color="#333",lw=1.4,style="-|>",conn="arc3,rad=0"):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle=style,color=color,lw=lw,
                 connectionstyle=conn,mutation_scale=14))

fig,ax=plt.subplots(figsize=(9.5,5.2)); ax.set_xlim(0,10); ax.set_ylim(0,6); ax.axis("off")

# Title band
ax.text(5,5.75,"GraphRAG-KGL: Knowledge-Guided Dementia Diagnosis",ha="center",fontsize=12,weight="bold")

# Left: inputs
box(ax,0.2,3.6,1.9,1.3,"Clinical features\n(mmse,cdr,lm,apoe,\nage,gender)","#FDEBD0","#A0522D")
box(ax,0.2,1.7,1.9,1.3,"Seed entities\n(PrimeKG nodes\nvia threshold map)","#F5EEF8","#6A3D9A")
box(ax,0.2,0.1,1.9,1.0,"DementiaHKG\n(57k edges, 18 rel)","#E8F5E9","#2E7D32")

# Middle: GraphRAG retrieval
box(ax,2.9,3.4,2.0,1.7,"GraphRAG Retrieval\ninduced 2-hop subgraph\n(≤32 nodes, typed edges)","#EAF2FB","#2C5F8A",weight="bold")
# KGE
box(ax,2.9,1.5,2.0,1.1,"DistMult KGE\nentity embeddings (128d)","#EAF2FB","#2C5F8A")

# Right: encoder
box(ax,5.6,3.3,2.0,1.9,"Graph-LLM Encoder\nR-GCN message passing\n+ relation-aware\ngraph transformer", "#FFF3E0","#E65100",weight="bold")
box(ax,5.6,1.4,2.0,1.0,"Masked mean pool\n→ knowledge vector g", "#FFF3E0","#E65100")

# Fusion + output
box(ax,8.2,2.6,1.6,1.6,"Gated fusion\n[c ; w⊙g]\n→ classifier", "#FCE4EC","#AD1457",weight="bold")
box(ax,8.2,0.7,1.6,0.9,"ŷ ∈ {NC,MCI,AD}","#FCE4EC","#AD1457")

# arrows
arrow(ax,2.1,4.2,2.9,4.2); arrow(ax,2.1,2.3,2.9,3.6)   # clinical->fusion later? route
arrow(ax,2.1,1.2,2.9,2.0)                              # seeds->retrieval
arrow(ax,2.1,0.6,2.9,1.9)                              # graph->KGE
arrow(ax,4.9,4.0,5.6,4.0)                              # retrieval->encoder
arrow(ax,4.9,2.0,5.6,1.9)                              # KGE->encoder
arrow(ax,7.6,2.3,8.2,3.2)                              # pool->fusion
# clinical to fusion (bypass)
arrow(ax,2.1,4.4,8.2,4.0,color="#A0522D",conn="arc3,rad=-0.15")
arrow(ax,9.0,2.6,9.0,1.6)

plt.tight_layout(); plt.savefig("figures/framework.pdf",dpi=200); plt.savefig("figures/framework.png",dpi=200); plt.savefig("figures/framework.svg")
print("diagram written")
