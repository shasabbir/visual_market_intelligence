"""Neural comparators and the price-grounded VMI model."""
import torch
from functools import lru_cache
from torch import nn
from torch.nn import functional as F

class TemporalEncoder(nn.Module):
    def __init__(self, features, d=128, dropout=.1, lstm=False):
        super().__init__()
        self.projection=nn.Linear(features,d)
        self.position=nn.Parameter(torch.zeros(1,64,d))
        if lstm:
            self.encoder=nn.LSTM(d,d,num_layers=2,batch_first=True,dropout=dropout)
        else:
            layer=nn.TransformerEncoderLayer(d,4,2*d,dropout,batch_first=True,norm_first=True)
            self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.lstm=lstm
    def forward(self,x):
        tokens=self.projection(x)+self.position
        out=self.encoder(tokens)
        return out[0] if self.lstm else out

class VisualEncoder(nn.Module):
    def __init__(self,d=128,dropout=.1,transformer=True):
        super().__init__()
        # Width 256 -> 128 -> 64. Panel crops precede CNN so panel identities remain explicit.
        self.cnn=nn.Sequential(nn.Conv2d(3,16,3,stride=(2,2),padding=1),nn.GELU(),
            nn.Conv2d(16,32,3,stride=(2,2),padding=1),nn.GELU(),
            nn.Conv2d(32,32,3,stride=(2,1),padding=1),nn.GELU())
        self.projection=nn.Linear(96,d)
        self.position=nn.Parameter(torch.zeros(1,64,d))
        layer=nn.TransformerEncoderLayer(d,4,2*d,dropout,batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,1,enable_nested_tensor=False) if transformer else nn.Identity()
    def forward(self,x):
        panels=[x[:,:,:128,:],x[:,:,128:160,:],x[:,:,160:,:]]
        tokens=torch.cat([self.cnn(panel).mean(2).transpose(1,2) for panel in panels],dim=-1)
        return self.encoder(self.projection(tokens)+self.position)

class PatchVisionEncoder(nn.Module):
    """Small ViT from scratch. Not presented as the base paper's pretrained ViT."""
    def __init__(self,d=128,dropout=.1):
        super().__init__(); self.patch=nn.Conv2d(3,d,16,stride=16)
        self.position=nn.Parameter(torch.zeros(1,192,d))
        layer=nn.TransformerEncoderLayer(d,4,2*d,dropout,batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
    def forward(self,x):
        return self.encoder(self.patch(x).flatten(2).transpose(1,2)+self.position)

class GatedResidualNetwork(nn.Module):
    """Compact TFT-style gated residual unit used only by the paper adaptation."""
    def __init__(self,d,dropout=.1):
        super().__init__()
        self.value=nn.Sequential(nn.Linear(d,d),nn.ELU(),nn.Dropout(dropout),nn.Linear(d,d))
        self.gate=nn.Linear(d,d)
        self.norm=nn.LayerNorm(d)
    def forward(self,x):
        return self.norm(x+torch.sigmoid(self.gate(x))*self.value(x))

class TFTInspiredTemporalEncoder(nn.Module):
    """Auditable TFT-inspired variable selection, recurrence, attention, and gating.

    This is a documented adaptation for the intraday protocol, not a claim of exact
    reproduction of Friday et al.'s unavailable training implementation.
    """
    def __init__(self,features,d=128,dropout=.1):
        super().__init__()
        self.feature_embedding=nn.Parameter(torch.empty(features,d))
        self.feature_bias=nn.Parameter(torch.zeros(features,d))
        nn.init.normal_(self.feature_embedding,std=.02)
        self.selection=nn.Sequential(nn.LayerNorm(features),nn.Linear(features,features))
        self.lstm=nn.LSTM(d,d,batch_first=True)
        self.attention=nn.MultiheadAttention(d,4,dropout,batch_first=True)
        self.grn=GatedResidualNetwork(d,dropout)
    def forward(self,x):
        weights=torch.softmax(self.selection(x),dim=-1)
        embedded=x.unsqueeze(-1)*self.feature_embedding[None,None,:,:]+self.feature_bias[None,None,:,:]
        selected=(weights.unsqueeze(-1)*embedded).sum(-2)
        recurrent,_=self.lstm(selected)
        attended,_=self.attention(recurrent,recurrent,recurrent,need_weights=False)
        return self.grn(recurrent+attended)

class Baseline(nn.Module):
    def __init__(self,name,features,d=128,dropout=.1,hog_dim=0):
        super().__init__(); self.name=name
        self.numeric_only=name in ["numeric_transformer","numeric_wide","lstm"]
        self.chart_only=name in ["chart_cnn","chart_vit"]
        dim=matched_numeric_width(features,d) if name=="numeric_wide" else d
        self.temporal=None if self.chart_only else (TFTInspiredTemporalEncoder(features,d,dropout)
            if name=="ieee_adaptation" else TemporalEncoder(features,dim,dropout,name=="lstm"))
        self.visual=None if self.numeric_only else (PatchVisionEncoder(d,dropout) if name in ["chart_vit","ieee_adaptation"] else VisualEncoder(d,dropout,name!="chart_cnn"))
        if name=="cross_attention": self.cross=nn.MultiheadAttention(d,4,dropout,batch_first=True)
        input_dim=dim if self.numeric_only else d if self.chart_only else 2*d
        if name=="ieee_adaptation":
            self.hog=nn.Sequential(nn.LayerNorm(hog_dim),nn.Linear(hog_dim,d),nn.GELU())
            self.paper_fusion=nn.Sequential(nn.Linear(3*d,d),GatedResidualNetwork(d,dropout))
            input_dim=d
        self.head=nn.Sequential(nn.LayerNorm(input_dim),nn.Linear(input_dim,d),nn.GELU(),nn.Dropout(dropout),nn.Linear(d,3))
    def forward(self,batch):
        n=self.temporal(batch["numeric"]) if self.temporal else None
        if self.numeric_only: representation=n.mean(1)
        else:
            images=batch["images"]
            views=2 if self.name=="concat_two_view" else 1
            v=torch.stack([self.visual(images[:,k]) for k in range(views)]).mean(0)
            if self.chart_only: representation=v.mean(1)
            elif self.name=="cross_attention":
                aligned,_=self.cross(n,v,v,need_weights=False)
                representation=torch.cat([n.mean(1),aligned.mean(1)],-1)
            elif self.name=="ieee_adaptation":
                representation=self.paper_fusion(torch.cat([n.mean(1),v.mean(1),self.hog(batch["hog"])],-1))
            else: representation=torch.cat([n.mean(1),v.mean(1)],-1)
        return {"logits":self.head(representation)}

class VMI(nn.Module):
    def __init__(self,features,d=128,dropout=.1,ablation="full"):
        super().__init__(); self.ablation=ablation
        self.temporal=TemporalEncoder(features,d,dropout)
        self.visual=VisualEncoder(d,dropout)
        self.decoder=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,64),nn.GELU(),nn.Linear(64,4),nn.Sigmoid())
        self.cross=nn.MultiheadAttention(d,4,dropout,batch_first=True)
        self.gate=nn.Sequential(nn.Linear(2*d+4,64),nn.GELU(),nn.Linear(64,1))
        self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,3))
        self.numeric_head=nn.Linear(d,3); self.visual_head=nn.Linear(d,3)
        idx=torch.arange(64)
        self.register_buffer("alignment_mask",(idx[:,None]-idx[None,:]).abs()>1)
    def forward(self,batch,*,intervention=False):
        n=self.temporal(batch["numeric"])
        view_count=1 if self.ablation=="single_view" else 2
        v=[self.visual(batch["images"][:,i]) for i in range(view_count)]
        decoded=[self.decoder(tokens) for tokens in v]
        if view_count==1: v=v*2; decoded=decoded*2
        target=batch["target"]
        error=((decoded[0]-target).abs().sum(-1)+(decoded[1]-target).abs().sum(-1))/8
        disagreement=(decoded[0]-decoded[1]).abs().sum(-1)/4
        # Gate must not encourage deliberately distorted reconstructions via its descriptor path.
        e,d=error.detach(),disagreement.detach()
        if self.ablation in ["no_error_gate","no_reliability","no_grounding_mechanism"]: e=torch.zeros_like(e)
        if self.ablation in ["no_disagreement_gate","no_reliability","no_grounding_mechanism"]: d=torch.zeros_like(d)
        scale=.025 if self.ablation=="reliability_scale_0025" else .1 if self.ablation=="reliability_scale_0100" else .05
        reliability=torch.exp(-(e+d)/scale).unsqueeze(-1)
        mask=None if self.ablation=="no_alignment" else self.alignment_mask
        aligned=[self.cross(n,tokens,tokens,attn_mask=mask,need_weights=False)[0] for tokens in v]
        c=torch.stack(aligned).mean(0)
        q=batch["regime"]
        if self.ablation=="no_regime": q=torch.zeros_like(q)
        q=q[:,None,:].expand(-1,64,-1)
        g=reliability*torch.sigmoid(self.gate(torch.cat([n,c,q,e[:,:,None],d[:,:,None]],-1)))
        if self.ablation=="equal_gate": g=.5*reliability
        fused=n+g*(c-n)
        output = dict(logits=self.head(fused.mean(1)),numeric_logits=self.numeric_head(n.mean(1)),
            visual_logits=[self.visual_head(tokens.mean(1)) for tokens in v], decoded=decoded,
            visual_tokens=v,error=error,disagreement=disagreement,gate=g.squeeze(-1))
        if intervention and not self.training and self.ablation == "full":
            # Paired intervention. All parameters, including the final classifier, are shared.
            output["gate_off_logits"] = self.head(n.mean(1))
        return output

def objective(output,batch,ablation="full"):
    fused=F.cross_entropy(output["logits"],batch["y"])
    if "decoded" not in output: return fused,{"classification":fused.detach()}
    numeric=F.cross_entropy(output["numeric_logits"],batch["y"])
    visual=sum(F.cross_entropy(logits,batch["y"]) for logits in output["visual_logits"])/2
    # Mean per-token cosine distance between unit-normalized visual embeddings.
    consistency=(1-F.cosine_similarity(*output["visual_tokens"],dim=-1)).mean()
    grounding=sum(F.smooth_l1_loss(decoded,batch["target"],beta=.1) for decoded in output["decoded"])/2
    wc=0 if ablation in ["no_consistency","no_visual_objectives"] else .1
    wg=0 if ablation in ["no_grounding_loss","no_visual_objectives","no_grounding_mechanism"] else .1
    loss=fused+.2*numeric+.2*visual+wc*consistency+wg*grounding
    return loss,dict(classification=fused.detach(),numeric=numeric.detach(),visual=visual.detach(),
                     consistency=consistency.detach(),grounding=grounding.detach())

@lru_cache(maxsize=16)
def matched_numeric_width(features,d):
    """Nearest four-head-compatible width, chosen by counts only, never validation scores.

    Counting the reference model does not consume the caller's initialization RNG.
    The numerical head's hidden width stays d, as for the other baseline heads.
    """
    with torch.random.fork_rng(devices=[]):
        target=sum(p.numel() for p in VMI(features,d).parameters())
    def count(width):
        return 16*width**2+(features+89+d)*width+4*d+3
    width=min(range(4,4*d+1,4),key=lambda width:abs(count(width)-target))
    if abs(count(width)-target)/target>.02:
        raise ValueError("No numerical Transformer within 2% of VMI parameter count")
    return width


def make_model(name,features,cfg,hog_dim=0):
    ablation=name.removeprefix("vmi_") if name.startswith("vmi_") else "full"
    return VMI(features,cfg.d_model,cfg.dropout,ablation) if name=="vmi" or name.startswith("vmi_") else Baseline(name,features,cfg.d_model,cfg.dropout,hog_dim)
