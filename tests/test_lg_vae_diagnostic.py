import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'.deps/lg_vae'),str(ROOT/'src')]
import pytest
import torch
from torch_geometric.data import Batch
from latentworld.lg_vae_diagnostic import PairMLPDecoder, pack, reconstruction_loss, oracle_indices
from test_official_lg_vae import row, cfg, graph_data, build_model

torch.set_num_threads(1)


def test_probe_is_permutation_equivariant_and_excludes_padding():
    decoder=PairMLPDecoder(8,5,2,16).eval()
    z=torch.randn(5,8); batch=torch.tensor([0,0,0,1,1]); q=torch.tensor([.02,.04])
    perm=torch.tensor([2,0,1,4,3])
    edge,node,mask,_=decoder(z,batch,q)
    other,other_node,other_mask,_=decoder(z[perm],batch,q)
    p0=torch.tensor([2,0,1]); p1=torch.tensor([1,0])
    torch.testing.assert_close(other[0],edge[0][p0][:,p0])
    torch.testing.assert_close(other[1,:2,:2],edge[1,:2,:2][p1][:,p1])
    torch.testing.assert_close(other_node,node[perm])
    assert mask.sum()==8 and torch.equal(mask,other_mask)
    assert not mask[1,2,:].any() and not mask[1,:,2].any()


def test_frozen_latent_probe_cannot_backpropagate_to_archive():
    data,_=graph_data(row(),['contains','under'],spectral=False)
    original=torch.randn(3,8,requires_grad=True)
    items=[{'z':original,'q':torch.tensor(.02)}]
    z,q,batch=pack(items,[data],[0],'cpu')
    decoder=PairMLPDecoder(8,5,2,16)
    loss,_=reconstruction_loss(decoder,z,q,batch); loss.backward()
    assert not z.requires_grad and original.grad is None
    assert sum(float(p.grad.abs().sum()) for p in decoder.parameters() if p.grad is not None)>0


def test_oracle_updates_only_latent_and_selection_ignores_errors():
    data,_=graph_data(row(),['contains','under'],spectral=False)
    batch=Batch.from_data_list([data])
    decoder=build_model(cfg(),['contains','under']).decoder.requires_grad_(False)
    before={k:v.clone() for k,v in decoder.state_dict().items()}
    z=torch.nn.Parameter(torch.randn(3,8)); initial=z.detach().clone()
    opt=torch.optim.Adam([z],lr=.01)
    loss,_=reconstruction_loss(decoder,z,torch.tensor([.02]),batch)
    loss.backward();opt.step()
    assert not torch.equal(z.detach(),initial)
    assert all(torch.equal(before[k],v) for k,v in decoder.state_dict().items())
    assert all(p.grad is None for p in decoder.parameters())
    assert oracle_indices([{'step':1},{'step':25},{'step':50}], [25,50,75,100])==[1,2]


def load_expander():
    spec=importlib.util.spec_from_file_location('expand_reuse',ROOT/'scripts/expand_sgm_graph_training.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


def test_checked_copy_rejects_changes_and_never_overwrites(tmp_path):
    m=load_expander();src=tmp_path/'source';dst=tmp_path/'destination'
    src.write_text('original');digest=m.sha(src)
    m.checked_copy(src,dst,digest)
    assert dst.read_text()=='original'
    dst.write_text('valuable new content')
    with pytest.raises(ValueError):m.checked_copy(src,dst,digest)
    assert dst.read_text()=='valuable new content'
    src.write_text('changed')
    with pytest.raises(ValueError):m.checked_copy(src,tmp_path/'other',digest)
    assert not (tmp_path/'other').exists()


def test_scale_keeps_training_and_validation_recipe():
    old=json.loads((ROOT/'configs/lg_vae_sgm_500.json').read_text())
    new=json.loads((ROOT/'configs/lg_vae_sgm_1000.json').read_text())
    assert {k for k in new if new[k]!=old[k]}=={'train_scenes','intermediate_train_graphs'}
    assert new['train_scenes']==1000 and new['intermediate_train_graphs']==2000
    assert new['updates']==40000 and new['val_scenes']==20
