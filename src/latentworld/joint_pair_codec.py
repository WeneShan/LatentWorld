"""Encode same-window, possibly cross-location evidence into N x 48 latents."""
import torch
from torch import nn
import torch.nn.functional as F
from .joint_codec import JointEvidenceCodec
from .lg_evidence import tensorize
from .bayesian_evidence import aggregate_factors


def tensorize_window(row, relations, cfg, cache, *, public_evaluation=False):
    result=tensorize(row,relations,cfg,cache,public_evaluation=public_evaluation); keys=result['keys']; d=result['data']
    if 'absence_only' in row:
        absent = row['absence_only']
        d.absence_index = torch.tensor([(keys.index(site), keys.index(obj)) for site, obj, _, _ in absent],
                                       dtype=torch.long).reshape(-1, 2).T.contiguous()
        values = torch.tensor([[0., visits, age, 0.] for _, _, visits, age in absent],
                              dtype=torch.float32).reshape(-1, 4)
        d.absence_history = values.log1p()
    result['object_indices']=[keys.index(k) for k in row['objects']]
    result['candidate_indices']=[keys.index(k) for k in row['candidates']]
    if 'co_compact' in row:
        roles, values, weights = row['co_compact']
        roles = torch.as_tensor(roles, dtype=torch.long)
        objects = torch.tensor(result['object_indices'])
        sites = torch.tensor(result['candidate_indices'])
        d.co_index = torch.cat([objects[roles[:,:2]],sites[roles[:,2:]]],dim=1).T.contiguous()
        d.co_values = torch.as_tensor(values, dtype=torch.float)
        d.co_inclusion = torch.as_tensor(weights, dtype=torch.float)
    else:
        co=row['co_observation']
        d.co_index=torch.tensor([[keys.index(k) for k in c['objects']+c['locations']] for c in co]).T.contiguous()
        d.co_values=torch.tensor([c['counts']+[c['age'],float(c['known'])] for c in co],dtype=torch.float)
    d.co_values[:,:5]=torch.log1p(d.co_values[:,:5])
    return result


class WindowHead(nn.Module):
    def __init__(self,dim=48):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(5*dim,192),nn.SiLU(),nn.Linear(192,192),nn.SiLU(),nn.Linear(192,6))

    def forward(self,z,batch,index):
        a,b,l,r=index
        pool=z.new_zeros(int(batch.max())+1,z.shape[-1]).index_add(0,batch,z)
        pool=pool/torch.bincount(batch).clamp_min(1)[:,None]; context=pool[batch[a]]
        forward=self.net(torch.cat([z[a],z[b],z[l],z[r],context],-1))
        reverse=self.net(torch.cat([z[b],z[a],z[r],z[l],context],-1))[:,[0,2,1,3,4,5]]
        out=(forward+reverse)*.5
        return torch.cat([F.softplus(out[:,:5]),out[:,5:]],-1)


class WindowCodec(JointEvidenceCodec):
    def __init__(self,cfg,relations):
        super().__init__(cfg,relations)
        self.co_network=nn.Sequential(nn.Linear(4*self.struct_dim+4+4+2,128),nn.SiLU(),
            nn.Linear(128,128),nn.SiLU(),nn.Linear(128,self.struct_dim))
        self.co_head=WindowHead(self.latent_dim)
        self.co_enabled=True; self.train_topology=True

    def encode(self,data):
        topology=data.base_z if hasattr(data, "base_z") and not self.train_topology else self.topology_code(data)
        mean,logp=self.evidence_encoder(topology,data)
        ids=data.co_index.T; values=data.co_values; p=len(ids)
        outputs=[]; weights=[]; receivers=[]
        for flip in (False,True):
            ind=ids[:,[1,0,3,2]] if flip else ids
            counts=values[:,[0,2,1,3]] if flip else values[:,:4]
            feat=topology[ind].reshape(p,-1)[:,None,None,:].expand(p,4,4,-1)
            kind=torch.eye(4,device=feat.device)[None,:,None,:].expand(p,4,4,-1)
            role=torch.eye(4,device=feat.device)[None,None,:,:].expand(p,4,4,-1)
            age=values[:,None,None,4:6].expand(p,4,4,-1)
            outputs.append(self.co_network(torch.cat([feat,kind,role,age],-1)).reshape(-1,self.struct_dim))
            inclusion = data.co_inclusion[:,None] if hasattr(data, "co_inclusion") else 1.
            weights.append(.5*(counts.expm1()*inclusion)[:,:,None].expand(p,4,4).reshape(-1))
            receivers.append(ind[:,None,:].expand(p,4,4).reshape(-1))
        value,precision=torch.cat(outputs).chunk(2,-1)
        cm,cp=aggregate_factors(value,F.softplus(precision)+1e-4,torch.cat(weights),torch.cat(receivers),len(topology))
        precision=logp.exp()+cp.exp()-1
        mean=(mean*logp.exp()+cm*cp.exp())/precision
        return torch.cat([topology,mean,precision.log()],-1),-precision.log()
