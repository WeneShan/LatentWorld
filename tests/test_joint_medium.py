from itertools import combinations
import numpy as np
import pytest
import torch
from latentworld.medium_evidence import MediumEvidence
from latentworld.joint_benchmark import WindowEvidence
from latentworld.medium_scoring import choose_search,score_samples,budget_masks
from latentworld.common import write_json
from latentworld.medium_data import balanced_batches, pack, search_tasks, selection_panel, shards


def test_controlled_only_split_and_legacy_selection_panel(tmp_path):
    manifest = dict(offset=100, layouts=12, schema='new', arms=['controlled'])
    write_json(tmp_path/'train/manifest.json',manifest)
    files = shards(tmp_path,'train',manifest)
    assert len(files)==12 and {f.name for f in files}=={'controlled'}
    assert len(selection_panel(files))==8
    batches = list(balanced_batches(files,4,12,41,60))
    assert all(f in files and 0<=t<60 for _,refs in batches for f,t in refs)
    assert list(balanced_batches(files,4,12,41,60,start=6))==batches[6:]
    del manifest['arms']
    write_json(tmp_path/'train/manifest.json',manifest)
    archived = shards(tmp_path,'train')
    assert len(archived)==24 and len(selection_panel(archived))==16
    with pytest.raises(ValueError,match='protocol differ'):
        shards(tmp_path,'train',dict(manifest,arms=['controlled']))


def test_task_groups_are_public_nested_and_independent_of_dynamics():
    cfg = dict(query_seed=7351, objects=32, query_policy='public_groups')
    groups, queries = search_tasks(cfg, 4100000, 60)
    groups = {frozenset(g) for g in groups}
    assert len(groups)==8 and set.union(*map(set,groups))==set(range(32))
    for q in queries:
        assert len(set(q))==8
        assert frozenset(q[:4]) in groups and frozenset(q[4:]) in groups
    assert queries==search_tasks(dict(cfg,redraw=1.,exception=0.),4100000,60)[1]
    assert queries!=search_tasks(cfg,4100001,60)[1]


def test_jupyter_work_slice_has_a_time_buffer():
    from run_joint_medium_jupyter import available_minutes
    assert available_minutes(29*60)==0
    assert available_minutes(60*60)==30
    assert available_minutes(12*3600)==600


def test_sparse_evidence_matches_every_old_key_and_zero_exposure():
    sites=['L%d'%j for j in range(8)]
    people=[dict(description='object%d'%j,category='cup') for j in range(4)]
    public={'nodes':[dict(id=l,type='furniture') for l in sites],'edges':[]}
    old=WindowEvidence(public,people,sites,full_inspection=True)
    new=MediumEvidence(public,people,sites)
    for t,(a,b) in enumerate([(0,1),(0,4),(5,1)],1):
        events=[dict(event_id='%d/%d'%(t,j),time=t*2+j,location=sites[k],exhaustive=True,detection_probability=1.,
                     records=[dict(people[obj],relation='under') for obj in obs])
                for j,(k,obs) in enumerate([(a,[0,2]),(b,[1])])]
        new.window(events)
        old.window(events)
    roles,values,weight=new.sample_counts(np.random.default_rng(1),[999]*3,999)
    assert np.all(weight==1)
    assert new.absence_only()==old.absence_only()
    assert new.snapshot()==old.snapshot()
    expected={(tuple(r['objects']),tuple(r['locations'])):r['counts']+[r['age'],int(r['known'])] for r in old.co_snapshot()}
    assert len(roles)==len(expected)
    for (a,b,l,r),v in zip(roles,values):
        assert expected[((new.objects[a],new.objects[b]),(sites[l],sites[r]))]==v.tolist()
    ids,vals,w=new.sample_counts(np.random.default_rng(3),[2,3,4],5)
    assert len(vals)<=14
    assert w.sum()==pytest.approx(len(expected))
    assert not new.window(events)


@pytest.mark.parametrize('q',[4,8])
def test_search_matches_enumeration_and_is_truth_blind(q):
    rng=np.random.default_rng(341)
    samples=rng.integers(8,size=(37,q))
    result=choose_search(samples,8,[2,3,4])
    for b,chosen in result.items():
        subsets=list(combinations(range(8),b))
        coverage=[np.isin(samples,ss).all(1).sum() for ss in subsets]
        assert chosen==budget_masks(8,b)[np.argmax(coverage)]
    x=np.tile(np.arange(q)%3,(32,1))
    score=score_samples(x,x[0],8,[4])
    assert score['pair_brier']==0 and score['kernel_score']==0 and score['search4']==1
    assert choose_search(x,8,[4])[4]==15


def test_truth_never_enters_condition_and_queries_are_nested():
    ids=list(range(16,48))
    row=dict(z=torch.randn(54,48),object_indices=ids,candidate_indices=list(range(16)),
             public_query=[9,3,21,19,10,1,17,24],y=np.arange(32)%16,teacher=np.eye(16)[np.arange(32)%16])
    a,b=[pack([row],q,'cpu') for q in (4,8)]
    assert set(a)=={'memory','mask','objects','candidates'}
    assert a['memory'].shape==(1,54,96)
    assert torch.equal(a['memory'],b['memory']) and torch.equal(a['objects'],b['objects'][:,:4])
    augmented=pack([row]*4,8,'cpu',supervised=True,teacher=True,augment=True)
    assert torch.equal(augmented['teacher'].argmax(-1),augmented['y'])
    for idx in range(4):
        truth=(augmented['objects'][idx]-16)%16
        assert torch.equal(augmented['candidates'][idx][augmented['y'][idx]],truth)


def test_occupied_bin_flow_matches_the_discrete_euler_jump_law():
    from train_joint_medium import draws
    class CopyPartner:
        def marginal(self,objects,**unused):
            return torch.zeros(1,objects.shape[1],2)
        def correct(self,base,public,x,t):
            other=x.flip([1])
            copy=torch.nn.functional.one_hot(other.clamp_max(1),2).float()*40
            return torch.where((other<2)[:,:,None],copy,base)
    torch.manual_seed(170)
    result=draws(CopyPartner(),dict(objects=torch.zeros(1,2,dtype=torch.long)),'flow',8192,4)
    # Same-bin jumps sample iid fair bits; later reveals copy the earlier bit.
    survival=np.exp(-np.cumsum([1/4,1/3,1/2]))
    jump=np.diff(np.r_[0,1-survival,1])
    assert np.mean(result[:,0]==result[:,1])==pytest.approx(1-.5*sum(jump**2),abs=.018)
