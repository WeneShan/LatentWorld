"""Node-indexed SGM memory autoencoder and observation-conditioned flow.

LG-Flow-inspired, not an exact LG-VAE reproduction: directed message passing
and public identity codes replace spectral coordinates. Identity registry is
explicit side information; only relationships/statistics are neural memory.
"""
from __future__ import annotations
import copy
import hashlib
from dataclasses import dataclass
from functools import lru_cache
import torch
from torch import nn
from torch.nn import functional as F

SCHEMA = 'sgm_node_memory_v1'
TYPES = ('house', 'floor', 'room', 'furniture', 'object')
NODE_FIELDS = ('from_observation', 'time_since_observed', 'times_observed', 'time_since_state_change', 'times_state_changed')
EDGE_FIELDS = ('prob', 'from_priors', 'time_since_observed', 'times_observed', 'times_state_true', 'times_state_changed', 'currently_true', 'last_observed_state', 'time_since_state_change')
BOOLS = {'from_observation', 'from_priors', 'currently_true', 'last_observed_state'}
PUBLIC = ('key', 'type', 'category', 'description')


def public_node(n):
    return {k: n.get(k, '') for k in PUBLIC}


@lru_cache(maxsize=16384)
def identity(key, dim=64):
    raw = hashlib.shake_256(str(key).encode()).digest(dim)
    return torch.tensor([2 * (x & 1) - 1 for x in raw], dtype=torch.float32)


def transform(x, field):
    if field in BOOLS or field == 'prob':
        return x
    return x.sign() * x.abs().log1p()


def inverse(x, field):
    if field in BOOLS:
        return x.sigmoid()
    if field == 'prob':
        return x
    # Clamp only at the floating-point overflow boundary, not a data threshold.
    return x.sign() * x.abs().clamp(max=80).expm1()


def attributes(records, fields, device):
    raw = torch.tensor([[float(r.get(f) if r.get(f) is not None else 0) for f in fields] for r in records], device=device).reshape(-1,len(fields))
    valid = torch.tensor([[r.get(f) is not None for f in fields] for r in records], device=device).reshape(-1,len(fields))
    encoded = torch.stack([transform(raw[:,j], f) for j,f in enumerate(fields)], -1)
    return raw, encoded, valid


def initial_graph(context):
    nodes = [dict(key=n['id'], type=n['type'], category=n.get('category',''), description=n.get('description',''),
                  from_observation=True, time_since_observed=-1, times_observed=0,
                  time_since_state_change=-1, times_state_changed=0) for n in context['nodes']]
    edges = [dict(source=e['source'], target=e['target'], relation=e['relation'], prob=0., from_priors=False,
                  time_since_observed=-1,times_observed=0,times_state_true=0,times_state_changed=0,
                  currently_true=False,last_observed_state=False,time_since_state_change=-1) for e in context['edges']]
    return {'nodes':nodes,'edges':edges}


def extend_registry(registry, obs):
    result = [public_node(n) for n in registry]
    # SGMAgent merges on description; preserve metadata from first encounter.
    descriptions = {n['description'] for n in result}
    for r in obs.get('records', []):
        if r['description'] not in descriptions:
            result.append(dict(key=f"object::{r.get('category')}::{r['description']}", type='object',
                               category=r.get('category',''), description=r['description']))
            descriptions.add(r['description'])
    return sorted(result, key=lambda n:n['key'])


@dataclass
class GraphLatentState:
    registry: list[dict]
    z: torch.Tensor

    def __post_init__(self):
        if self.z.ndim != 2 or len(self.registry) != len(self.z):
            raise ValueError('registry/latent shape mismatch')
        if any(set(n) - set(PUBLIC) for n in self.registry):
            raise ValueError('registry contains non-public state')
        if len({n['key'] for n in self.registry}) != len(self.registry):
            raise ValueError('duplicate identity')


class GraphBatch:
    def __init__(self, graph, relations, templates, device='cpu'):
        self.graph = graph
        self.registry = [public_node(n) for n in sorted(graph['nodes'], key=lambda n:n['key'])]
        self.keys = [n['key'] for n in self.registry]
        ix = {k:i for i,k in enumerate(self.keys)}
        nodes = {n['key']:n for n in graph['nodes']}
        if len(nodes) != len(graph['nodes']): raise ValueError('duplicate nodes')
        self.types = torch.tensor([TYPES.index(n['type']) for n in self.registry], device=device)
        self.ids = torch.stack([identity(k) for k in self.keys]).to(device)
        self.node_raw,self.node_attr,self.node_valid = attributes([nodes[k] for k in self.keys],NODE_FIELDS,device)
        self.edges = graph['edges']
        self.edge_index = torch.tensor([[ix[e['source']],ix[e['target']]] for e in self.edges],device=device,dtype=torch.long).reshape(-1,2)
        self.edge_rel = torch.tensor([relations.index(e['relation']) for e in self.edges],device=device,dtype=torch.long)
        self.edge_raw,self.edge_attr,self.edge_valid = attributes(self.edges,EDGE_FIELDS,device)
        self.labels = torch.zeros(len(self.keys),len(self.keys),len(relations),device=device)
        self.legal = torch.zeros_like(self.labels,dtype=torch.bool)
        for s,t,r in templates:
            self.legal[:,:,relations.index(r)] |= (self.types[:,None] == TYPES.index(s)) & (self.types[None,:] == TYPES.index(t))
        for k,e in enumerate(self.edges):
            i,j=self.edge_index[k]; r=self.edge_rel[k]
            if self.labels[i,j,r]: raise ValueError('duplicate edge')
            if not self.legal[i,j,r]: raise ValueError('positive outside train relation templates')
            self.labels[i,j,r]=1
        self.dynamic = (self.types[:,None] == 4) | (self.types[None,:] == 4)


def mlp(i,h,o):
    return nn.Sequential(nn.Linear(i,h),nn.GELU(),nn.Linear(h,o))


class DirectedLayer(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.incoming=mlp(w*2,w,w); self.outgoing=mlp(w*2,w,w)
        self.update=mlp(w*3,w,w); self.norm=nn.LayerNorm(w)
    def forward(self,h,e,ij):
        incoming=torch.zeros_like(h); outgoing=torch.zeros_like(h)
        if len(ij):
            i,j=ij.T
            incoming.index_add_(0,j,self.incoming(torch.cat((h[i],e),-1)))
            outgoing.index_add_(0,i,self.outgoing(torch.cat((h[j],e),-1)))
        return self.norm(h+self.update(torch.cat((h,incoming,outgoing),-1)))


class NodeGraphTeacher(nn.Module):
    def __init__(self,relations,templates,latent_dim=64,width=256,depth=4):
        super().__init__(); self.relations=list(relations); self.templates=templates
        self.latent_dim=latent_dim
        self.type_embedding=nn.Embedding(len(TYPES),16)
        self.relation_embedding=nn.Embedding(len(relations),32)
        self.node_input=mlp(64+16+len(NODE_FIELDS)*2,width,width)
        self.edge_input=mlp(32+len(EDGE_FIELDS)*2,width,width)
        self.layers=nn.ModuleList([DirectedLayer(width) for _ in range(depth)])
        self.output=nn.Linear(width,latent_dim)
        self.decoder=NodeGraphDecoder(relations,templates,latent_dim,width)
    def encode_graph(self,b):
        h=self.node_input(torch.cat((b.ids,self.type_embedding(b.types),b.node_attr,b.node_valid.float()),-1))
        e=self.edge_input(torch.cat((self.relation_embedding(b.edge_rel),b.edge_attr,b.edge_valid.float()),-1))
        for layer in self.layers: h=layer(h,e,b.edge_index)
        return GraphLatentState(b.registry,self.output(h))


class NodeGraphDecoder(nn.Module):
    def __init__(self,relations,templates,latent_dim=64,width=256):
        super().__init__(); self.relations=list(relations); self.templates=templates
        self.q=nn.Linear(latent_dim,len(relations)*32,bias=False)
        self.k=nn.Linear(latent_dim,len(relations)*32,bias=False)
        self.score=nn.ModuleList([mlp(3,32,1) for _ in relations])
        self.node_head=mlp(latent_dim,width,len(NODE_FIELDS)*2)
        self.rel=nn.Embedding(len(relations),16)
        self.edge_head=mlp(2*latent_dim+16,width,len(EDGE_FIELDS)*2)
    def decode_graph(self,state):
        # No graph, target, adjacency or observation argument exists here.
        z=state.z; n=len(z); r=len(self.relations)
        q=self.q(z).reshape(n,r,32); k=self.k(z).reshape(n,r,32)
        scores=torch.einsum('ird,jrd->ijr',q,k)/(32**.5)
        types=torch.tensor([TYPES.index(v['type']) for v in state.registry],device=z.device)
        legal=torch.zeros((n,n,r),device=z.device,dtype=torch.bool)
        for s,t,relation in self.templates:
            legal[:,:,self.relations.index(relation)] |= (types[:,None]==TYPES.index(s)) & (types[None,:]==TYPES.index(t))
        logits=[]
        for ri,head in enumerate(self.score):
            s=scores[:,:,ri]; mask=legal[:,:,ri]
            mean=(s*mask).sum(1,keepdim=True)/mask.sum(1,keepdim=True).clamp_min(1)
            maximum=s.masked_fill(~mask,-1e6).max(1,keepdim=True).values
            maximum=torch.where(mask.any(1,keepdim=True),maximum,torch.zeros_like(maximum))
            logits.append(head(torch.stack((s,mean.expand_as(s),maximum.expand_as(s)),-1)).squeeze(-1))
        node=self.node_head(z)
        return torch.stack(logits,-1),node
    def edge_attributes(self,z,ij,rel):
        return self.edge_head(torch.cat((z[ij[:,0]],z[ij[:,1]],self.rel(rel)),-1))


def attribute_loss(pred,target,valid,fields):
    value,known=pred.chunk(2,-1)
    loss=F.binary_cross_entropy_with_logits(known,valid.float())
    parts=[]
    for j,f in enumerate(fields):
        m=valid[:,j]
        if m.any():
            parts.append(F.binary_cross_entropy_with_logits(value[m,j],target[m,j]) if f in BOOLS else F.smooth_l1_loss(value[m,j],target[m,j]))
    return loss+(torch.stack(parts).mean() if parts else value.sum()*0)


def reconstruction_loss(teacher,b,state=None,with_attributes=True):
    state=teacher.encode_graph(b) if state is None else state
    logits,node=teacher.decoder.decode_graph(state)
    parts=[]; ranks=[]
    for dynamic in (False,True):
        for r in range(len(teacher.relations)):
            mask=b.legal[:,:,r] & (b.dynamic==dynamic)
            pos=mask & b.labels[:,:,r].bool(); neg=mask & ~b.labels[:,:,r].bool()
            terms=[]
            if pos.any(): terms.append(F.softplus(-logits[:,:,r][pos]).mean())
            if neg.any(): terms.append(F.softplus(logits[:,:,r][neg]).mean())
            if terms: parts.append(torch.stack(terms).mean())
            # Same-source positive/negative, same relation, no unrelated pair loss.
            for i in torch.where(pos.any(1)&neg.any(1))[0].tolist():
                p=logits[i,:,r][pos[i]]; n=logits[i,:,r][neg[i]]
                ranks.append(F.softplus(n[:,None]-p[None,:]).mean())
    topology=torch.stack(parts).mean()
    ranking=torch.stack(ranks).mean() if ranks else topology*0
    attr=topology*0
    if with_attributes:
        attr=attribute_loss(node,b.node_attr,b.node_valid,NODE_FIELDS)
        if len(b.edges):
            attr=attr+attribute_loss(teacher.decoder.edge_attributes(state.z,b.edge_index,b.edge_rel),b.edge_attr,b.edge_valid,EDGE_FIELDS)
    return topology+.5*ranking+attr, state


def binding_loss(teacher,a,b):
    za=teacher.encode_graph(a); zb=teacher.encode_graph(b)
    sa=teacher.decoder.decode_graph(za)[0]; sb=teacher.decoder.decode_graph(zb)[0]
    mask=a.labels!=b.labels
    if not mask.any(): return sa.sum()*0
    labels=torch.stack((a.labels[mask],b.labels[mask]))
    scores=torch.stack((sa[mask],sb[mask]))
    return F.binary_cross_entropy_with_logits(scores,labels)+F.softplus(.2-(labels[0]*2-1)*(scores[0]-scores[1])).mean()


class NodeGraphFlow(nn.Module):
    def __init__(self,relations,latent_dim=64,width=256,depth=4,heads=8):
        super().__init__(); self.relations=list(relations); self.latent_dim=latent_dim
        self.node=nn.Linear(2*latent_dim+64+1,width)
        # subject identity, location identity, relation one-hot, time/scope/detection
        self.event=mlp(128+len(relations)+3,width,width)
        self.time=mlp(4,width,width)
        self.role=nn.Embedding(2,width)
        self.trunk=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,heads,width*4,dropout=0.,batch_first=True,norm_first=True),depth,enable_nested_tensor=False)
        self.out=nn.Linear(width,latent_dim)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
    def condition(self,state,obs,delta_steps=1):
        registry=extend_registry(state.registry,obs); old_by_key={n['key']:i for i,n in enumerate(state.registry)}
        old=state.z.new_zeros(len(registry),self.latent_dim)
        born=state.z.new_ones(len(registry),1)
        for i,n in enumerate(registry):
            if n['key'] in old_by_key: old[i]=state.z[old_by_key[n['key']]]; born[i]=0
        ids=torch.stack([identity(n['key']) for n in registry]).to(old.device)
        descriptions={n['description']:n['key'] for n in registry}
        events=[]
        for record in [None]+list(obs.get('records',[])):
            subject=torch.zeros(64) if record is None else identity(descriptions[record['description']])
            rel=torch.zeros(len(self.relations))
            if record is not None: rel[self.relations.index(record['relation'])]=1
            events.append(torch.cat((subject,identity(obs['location']),rel,torch.tensor([float(delta_steps),float(obs.get('exhaustive',False)),float(obs.get('detection_probability',1))]))))
        return registry,old,ids,born,torch.stack(events).to(old.device)
    def velocity(self,x,tau,condition):
        _,old,ids,born,events=condition
        t=x.new_tensor([tau,tau*tau, __import__('math').sin(2*__import__('math').pi*tau),__import__('math').cos(2*__import__('math').pi*tau)])
        nodes=self.node(torch.cat((x,old,ids,born),-1))+self.role.weight[0]
        ev=self.event(events)+self.role.weight[1]
        h=self.trunk((torch.cat((nodes,ev),0)+self.time(t)).unsqueeze(0))[0,:len(x)]
        return self.out(h)
    def flow_loss(self,target,condition,tau=None,noise=None):
        tau=float(torch.randn(()).sigmoid()) if tau is None else float(tau)
        eps=torch.randn_like(target) if noise is None else noise
        x=(1-tau)*eps+tau*target
        v=self.velocity(x,tau,condition)
        return F.mse_loss(v,target-eps), x+(1-tau)*v, tau
    @torch.no_grad()
    def sample(self,condition,steps=16,noise=None):
        if steps<1: raise ValueError('steps must be positive')
        z=torch.randn_like(condition[1]) if noise is None else noise.clone()
        for i in range(steps):
            t=i/steps; v=self.velocity(z,t,condition)
            proposal=z+v/steps
            v2=self.velocity(proposal,(i+1)/steps,condition)
            z=z+(v+v2)/(2*steps)
        return GraphLatentState(condition[0],z)
    def update(self,state,observation,delta_steps=1,steps=16):
        return self.sample(self.condition(state,observation,delta_steps),steps)
