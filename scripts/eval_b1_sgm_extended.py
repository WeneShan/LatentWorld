"""Score Benchmark 1 locked SGM NEP models (HEAT, GCN, MLP) and SGM heuristics/Oracle with the full 8-metric suite."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from omegaconf import OmegaConf

from latentworld.common import SGM, read_json, write_json
from latentworld.extended_metrics import score_extended
from latentworld.routine_data import answer, evaluations, households, private_house, public_house
from memsearch.graphs import load_graph
from memsearch.models import make_model
from routine_sgm_heuristics import oracle_prob, public_predictions
from train_joint_nep import model_for, probabilities
from train_routine_nep import batch, forecast, graph_tape


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sgm-run', type=Path, required=True)
    p.add_argument('--orig-run', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()

    cfg = read_json(args.orig_run / 'protocol.json')
    files = households(args.dataset, 'test', cfg)
    refs = evaluations(files, cfg)
    n_samples = cfg['evaluation_samples']
    rows = []

    # 1. SGM NEP models: nep (NEP-HEAT), nep_gcn, nep_mlp
    example = graph_tape(refs[0][0])[0]
    edge_width = example['edge_attr'].shape[-1] + 4 * cfg['history'] + 1
    for name in ('nep', 'nep_gcn', 'nep_mlp'):
        if name == 'nep':
            model = model_for(dict(x=example['x'], edge_attr=torch.empty(1, edge_width)))
        else:
            arch = {'nep_mlp': 'mlp', 'nep_gcn': 'gcn'}[name]
            mcfg = OmegaConf.load(SGM / 'configs/model' / f'{arch}.yaml').model
            model = make_model(
                mcfg,
                SimpleNamespace(get_feature_size=lambda: example['x'].shape[1]),
                SimpleNamespace(get_feature_size=lambda: edge_width),
            )
        for seed in cfg['seeds']:
            ckpt_path = (args.orig_run if name == 'nep' else args.sgm_run) / str(seed) / f'{name}.pt'
            ck = torch.load(ckpt_path, map_location='cpu')
            model.load_state_dict(ck['model'])
            prob = probabilities(forecast(model, refs, cfg, batch), ck['calibration']).numpy()
            for (f, t), marginal in zip(refs, prob):
                house_id = int(f.parent.name)
                rng = np.random.default_rng([seed, house_id, t, 191])
                draws = (rng.random((n_samples, 4)) < marginal[:, 1]).astype(np.int64)
                tie_rng = np.random.default_rng([seed, house_id, t, 555])
                m = score_extended(draws, answer(f, t), k=2, hit_k=2, tie_rng=tie_rng)
                rows.append(dict(
                    house=house_id, step=t + 1, seed=seed, method=name,
                    family=private_house(f)['family'], reset=bool(public_house(f)['reset'][t]), **m
                ))
        print(f'B1 SGM extended done: {name}', flush=True)

    # 2. Heuristics & Exact Joint Oracle
    priors = load_graph(str(SGM / 'priors/detailed_prior_graph.pickle'))
    for node in priors.nodes:
        node.normalize_edges_to_me()
    steps = {x - 1 for x in cfg['times'] + cfg['ordinary_eval']}
    for f in files:
        tape = read_json(f.with_suffix('.public.json.gz'))
        pub = public_house(f)
        priv = private_house(f)
        house_id = int(f.parent.name)
        for t, fc in public_predictions(tape, priors, steps):
            truth = answer(f, t)
            joint = oracle_prob(pub, pub['queries'][t], t, priv['initial'], priv['family'], cfg['redraw'])
            for seed in cfg['seeds']:
                stream = [seed, house_id, t, 191]
                u = np.random.default_rng(stream).random((n_samples, 4))
                for mname, marginal in fc.items():
                    draws = (u < marginal[:, 1]).astype(np.int64)
                    tie_rng = np.random.default_rng([seed, house_id, t, 555])
                    m = score_extended(draws, truth, k=2, hit_k=2, tie_rng=tie_rng)
                    rows.append(dict(
                        house=house_id, step=t + 1, seed=seed, method=mname,
                        family=priv['family'], reset=bool(pub['reset'][t]), **m
                    ))
                ids = np.random.default_rng(stream).choice(16, n_samples, p=joint)
                odraws = (ids[:, None] >> np.arange(4)) & 1
                tie_rng = np.random.default_rng([seed, house_id, t, 555])
                m = score_extended(odraws, truth, k=2, hit_k=2, tie_rng=tie_rng)
                rows.append(dict(
                    house=house_id, step=t + 1, seed=seed, method='routine_oracle',
                    family=priv['family'], reset=bool(pub['reset'][t]), **m
                ))
    print('B1 heuristics & oracle extended done', flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, rows)


if __name__ == '__main__':
    main()
