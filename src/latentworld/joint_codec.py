"""Co-inspection factors encoded into the existing N x 48 memory budget."""
import torch
from torch import nn
import torch.nn.functional as F
from .bayesian_evidence import BayesianEvidenceCodec, aggregate_factors
from .lg_evidence import tensorize


def tensorize_joint(row, relations, cfg, cache):
    result=tensorize(row,relations,cfg,cache)
    keys=result['keys']; d=result['data']
    co=row['co_observation']
    d.co_index=torch.tensor([[keys.index(k) for k in c['objects']+[c['location']]] for c in co]).T.contiguous()
    d.co_values=torch.tensor([c['counts']+[c['age'],float(c['known'])] for c in co],dtype=torch.float)
    d.co_values[:,:5]=torch.log1p(d.co_values[:,:5])
    result['object_indices']=[keys.index(k) for k in row['objects']]
    result['candidate_indices']=[keys.index(k) for k in row['candidates']]
    return result


class CoHead(nn.Module):
    def __init__(self,d=48):
        super().__init__()
        self.symmetric=nn.Sequential(nn.Linear(d*4,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,4))
        self.directed=nn.Sequential(nn.Linear(d*4,128),nn.SiLU(),nn.Linear(128,1))

    def forward(self,z,batch,index):
        i,j,k=index
        pool=z.new_zeros(int(batch.max())+1,z.shape[-1]).index_add(0,batch,z)
        pool=pool/torch.bincount(batch).clamp_min(1)[:,None]
        p=pool[batch[k]]
        s=self.symmetric(torch.cat([z[i]+z[j],z[i]*z[j],z[k],p],-1))
        a=self.directed(torch.cat([z[i],z[j],z[k],p],-1)).squeeze(-1)
        b=self.directed(torch.cat([z[j],z[i],z[k],p],-1)).squeeze(-1)
        return torch.cat([F.softplus(torch.stack([s[:,0],b,a,s[:,1],s[:,2]],-1)),s[:,3:4]],-1)


class JointEvidenceCodec(BayesianEvidenceCodec):
    def __init__(self,cfg,relations):
        super().__init__(cfg,relations)
        self.co_network=nn.Sequential(nn.Linear(3*self.struct_dim+4+3+2,128),nn.SiLU(),
                                       nn.Linear(128,128),nn.SiLU(),nn.Linear(128,self.struct_dim))
        self.co_head=CoHead(self.latent_dim)
        self.co_enabled=False
        self.train_topology=False

    def topology_code(self,data):
        if not self.train_topology:
            return super().topology_code(data)
        x=data.clone(); x.x=data.x[:,:1].long(); x.edge_attr=data.edge_attr[:,:len(self.relations)]
        return self.base.encode(x).mode()

    def encode(self,data):
        topology=data.base_z if hasattr(data,"base_z") and not self.train_topology else self.topology_code(data)
        mean,logp=self.evidence_encoder(topology,data)
        if self.co_enabled:
            ids=data.co_index.T; values=data.co_values; p=len(ids)
            topo=topology[ids].reshape(p,-1)
            # Ordered receiver roles; reversed pair factors are also included,
            # making object relabeling independent of the public query order.
            outputs=[]; weights=[]; receivers=[]
            for flip in (False,True):
                ind=ids[:,[1,0,2]] if flip else ids
                counts=values[:,[0,2,1,3]] if flip else values[:,:4]
                feat=topology[ind].reshape(p,-1)
                feat=feat[:,None,None,:].expand(p,4,3,-1)
                kind=torch.eye(4,device=feat.device)[None,:,None,:].expand(p,4,3,-1)
                role=torch.eye(3,device=feat.device)[None,None,:,:].expand(p,4,3,-1)
                age=values[:,4:6,None,None].permute(0,2,3,1).expand(p,4,3,-1)
                out=self.co_network(torch.cat([feat,kind,role,age],-1)).reshape(-1,self.struct_dim)
                outputs.append(out)
                weights.append(.5*torch.expm1(counts)[:,:,None].expand(p,4,3).reshape(-1))
                receivers.append(ind[:,None,:].expand(p,4,3).reshape(-1))
            v,prec=torch.cat(outputs).chunk(2,-1)
            cm,cp=aggregate_factors(v,F.softplus(prec)+1e-4,torch.cat(weights),torch.cat(receivers),len(topology))
            prec=logp.exp()+cp.exp()-1
            mean=(mean*logp.exp()+cm*cp.exp())/prec
            logp=prec.log()
        return torch.cat([topology,mean,logp],-1),-logp

    def co_loss(self,z,data):
        pred=self.co_head(z,data.batch,data.co_index); y=data.co_values
        count=F.smooth_l1_loss(pred[:,:4],y[:,:4])
        known=y[:,5]>0
        age=F.smooth_l1_loss(pred[known,4],y[known,4]) if known.any() else z.sum()*0
        return count+age+.25*F.binary_cross_entropy_with_logits(pred[:,5],y[:,5])

    def joint_loss(self,data,z=None):
        from .lg_vae_sgm import targets
        if z is None:
            z,_=self.encode(data)
        loss=self.attribute_loss(z,data)+self.co_loss(z,data)
        if self.train_topology:
            scores,types,mask,_=self.decode(z,data.batch,data.q)
            loss=loss+F.cross_entropy(scores[mask],targets(data)[mask])+F.cross_entropy(types,data.x[:,0].long())
        return loss
