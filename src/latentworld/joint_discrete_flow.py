"""Conditional MASK-source DFM; public latent condition never contains labels."""
import torch
from torch import nn
import torch.nn.functional as F


def public_condition(batch):
    fields = ('memory','objects','candidates','mask')
    condition = {k:batch[k] for k in fields}
    if 'site_prior' in batch:
        condition['site_prior'] = batch['site_prior']
    return condition


class LocationModel(nn.Module):
    def __init__(self,dim=48,width=128,layers=4,heads=4,joint=True):
        super().__init__(); self.joint=joint
        self.input=nn.Linear(dim,width); self.mask=nn.Parameter(torch.randn(width)*.02)
        self.time=nn.Sequential(nn.Linear(1,width),nn.SiLU(),nn.Linear(width,width))
        self.cross=nn.ModuleList([nn.MultiheadAttention(width,heads,batch_first=True) for _ in range(layers)])
        self.self_attention=nn.ModuleList([nn.MultiheadAttention(width,heads,batch_first=True) for _ in range(layers)])
        self.norm=nn.ModuleList([nn.LayerNorm(width) for _ in range(layers)])
        self.ff=nn.ModuleList([nn.Sequential(nn.Linear(width,width*4),nn.SiLU(),nn.Linear(width*4,width)) for _ in range(layers)])
        self.read=nn.Linear(width,width); self.candidate=nn.Linear(width,width)

    def forward(self,memory,objects,candidates,mask,x=None,t=None):
        m=self.input(memory); rows=torch.arange(len(m),device=m.device)[:,None]
        q=m[rows,objects]; c=m[rows,candidates]; k=c.shape[1]
        if self.joint:
            state=c[rows,x.clamp(max=k-1)]
            state=torch.where((x==k)[...,None],self.mask[None,None],state)
            q=q+state+self.time(t[:,None])[:,None]
        for cross,attn,norm,ff in zip(self.cross,self.self_attention,self.norm,self.ff):
            q=q+cross(q,m,m,key_padding_mask=~mask,need_weights=False)[0]
            if self.joint: q=q+attn(q,q,q,need_weights=False)[0]
            q=norm(q+ff(q))
        return torch.einsum('bid,bjd->bij',self.read(q),self.candidate(c))/q.shape[-1]**.5


def loss(model,batch):
    from flow_matching.path import MixtureDiscreteProbPath
    from flow_matching.path.scheduler import PolynomialConvexScheduler
    from flow_matching.loss import MixturePathGeneralizedKL
    y=batch['y']; condition=public_condition(batch)
    if not model.joint:
        return F.cross_entropy(model(**condition).flatten(0,1),y.flatten())
    t=torch.rand(len(y),device=y.device)*(1-1e-4)
    path=MixtureDiscreteProbPath(PolynomialConvexScheduler(n=1.))
    k=batch['candidates'].shape[1]
    xt=path.sample(torch.full_like(y,k),y,t).x_t
    logits=model(**condition,x=xt,t=t)
    logits=F.pad(logits,(0,1),value=-1e9)
    return MixturePathGeneralizedKL(path)(logits,y,xt,t)


@torch.no_grad()
def sample(model,batch,steps=64):
    from flow_matching.path import MixtureDiscreteProbPath
    from flow_matching.path.scheduler import PolynomialConvexScheduler
    from flow_matching.solver import MixtureDiscreteEulerSolver
    condition=public_condition(batch)
    k=batch['candidates'].shape[1]
    if not model.joint:
        return torch.distributions.Categorical(logits=model(**condition)).sample()
    def posterior(x,t):
        p=model(**condition,x=x,t=t).softmax(-1)
        # Clean symbols in a MASK-source path are already revealed observations
        # of X_1; preserve them exactly. MASK itself has no clean probability.
        p=F.pad(p,(0,1))
        return torch.where((x==k)[...,None],p,F.one_hot(x,k+1).to(p.dtype))
    path=MixtureDiscreteProbPath(PolynomialConvexScheduler(n=1.))
    solver=MixtureDiscreteEulerSolver(posterior,path,vocabulary_size=k+1)
    x=torch.full_like(batch['objects'],k)
    result=solver.sample(x_init=x,step_size=1/steps,time_grid=torch.tensor([0.,1.],device=x.device))
    if (result==k).any(): raise RuntimeError('Residual MASK at endpoint')
    return result
