"""Small deterministic physical worlds for the Stage 3 integration test, independent of production files."""
import hashlib
import numpy as np

from latentworld.active_search import permute_marginals_exact
from latentworld.voi_query_planner import init_belief


def smoke_tasks(bench, house, day, split):
    is_b2 = bench == 'b2'
    seed = 42
    rooms = np.repeat(['Kitchen','Bedroom','Living room','Study'],6).tolist() if is_b2 else ['Kitchen','Kitchen','Hall','Hall']
    r = len(rooms)
    support = np.arange(24).reshape(6,4) if is_b2 else np.array([[0,1],[2,3]])
    if is_b2:
        dist = np.zeros((25,25))
        dist[:24,:24] = np.where(np.equal.outer(rooms,rooms),3.5,10.5)
        dist[24,:24] = dist[:24,24] = 5.25
        np.fill_diagonal(dist,0)
        floorplan = dist
    else:
        # Two physical room centers and a hub. One pair of sites has a CLOSE edge.
        dist = np.full((7,7), np.inf)
        np.fill_diagonal(dist,0)
        for i in range(4):
            dist[i,4+i//2] = dist[4+i//2,i] = 1.75
        dist[0,1] = dist[1,0] = 1.5
        dist[4:6,6] = dist[6,4:6] = 3.5
        for via in range(7):
            dist = np.minimum(dist,dist[:,[via]]+dist[[via],:])
        floorplan = dict(dist=dist, hub_idx=6, num_receptacles=4, rec_rooms=rooms,
                         rec_labels=['sink','shelf','bench','cabinet','center@Kitchen','center@Hall','hub'])
    for i in range(4 if is_b2 else 2):
        # Across the four B2 outcomes a single common first visit misses in three.
        gen = np.random.default_rng([901,int(is_b2),day,i,int(split=='test')])
        slots = (np.tile(np.arange(4),8) if is_b2 else np.r_[np.zeros(31,int),1])
        draws = np.broadcast_to(slots[:,None],(32,len(support))).copy()
        shuffled = permute_marginals_exact(draws, gen)
        if not is_b2 and i == 1:
            draws = np.repeat([[0,0],[1,1]], [20,12], axis=0)
            shuffled = draws.copy()
            np.random.default_rng(172).shuffle(shuffled[:,1])
        valid = np.ones_like(support,bool)
        legal = np.zeros((len(support),r),bool)
        legal[np.arange(len(support))[:,None],support] = True
        def belief(x):
            return init_belief(x,support,valid,r,epsilon=.02,beta=1.,legal_sites=legal if is_b2 else None)
        yield dict(benchmark=bench,house=house,day=day,step=i+1,episode_id=day*4+i,seed=seed,
                   family=(('linked','mixed','independent')[house-7900000] if is_b2 else 'general'),
                   timing='redraw', joint=belief(draws),shuffled=belief(shuffled),
                   truth=support[:,i].copy(),active=bool(i),floorplan=floorplan,hub=len(dist)-1,
                   rooms=rooms,sites=[f'Site {j}' for j in range(r)],
                   objects=[f'Object {j}' for j in range(len(support))],
                   draws_sha256={name:hashlib.sha256(x.astype('u1').tobytes()).hexdigest()
                                 for name,x in [('joint',draws),('shuffled',shuffled)]})
