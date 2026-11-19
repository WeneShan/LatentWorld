"""Complete training, freeze the selections, then score the SGM paper baselines."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from latentworld.common import ROOT, SGM_PYTHON, read_json, worker_environment, write_json
from report_routine_search import report


HMS_COMMIT = '06d24fefdfd91980d08479471a4f5a02402f1631'
EXISTING = ('flow','ar','nep')
LEARNED = ('nep_mlp','nep_gcn','hms_static')
NAMES = {'random':'Random','priors':'Priors','myopic':'Myopic','frequentist':'Frequentist',
         'bayesian':'Bayesian','hms_static':'HMS (symbolic)','nep_mlp':'NEP-MLP',
         'nep_gcn':'NEP-GCN','nep':'NEP-HEAT','ar':'Autoregressive','flow':'Flow',
         'flow_shuffled':'Flow (object-shuffled)','routine_oracle':'Oracle (known routine)'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_link(src, dest):
    if not dest.exists():
        dest.symlink_to(src.resolve())
    if dest.resolve() != src.resolve():
        raise ValueError('Data or checkpoint link changed: ' + str(dest))


def budget_report(run, cfg, split):
    keys = ['found'+str(b) for b in (4,5,6,7)]
    methods = [*cfg['methods'],'flow_shuffled']
    scores = {m: {} for m in methods}
    for seed in cfg['seeds']:
        for model in cfg['methods']:
            for row in read_json(run/str(seed)/(model+'_'+split+'.json.gz')):
                key = (row['house'], row['step'], row['seed'])
                scores[row['method']][key] = row
    ref = scores['flow']
    expected = {(i, t, s) for i in range(cfg['offsets'][split], cfg['offsets'][split]+cfg[split])
                for t in cfg['times']+cfg['ordinary_eval'] for s in cfg['seeds']}
    if any(set(rows) != expected for rows in scores.values()):
        raise ValueError('Budget evaluation is not paired')
    results = {}
    lines = ['# Four targets found within a furniture-check budget', '',
             f'{split} · {cfg[split]} households · seeds {cfg["seeds"]} · four distinct targets per decision.',
             'One fixed non-adaptive plan per decision. Four checks is the original primary outcome. '
             'Five to seven checks are supplementary. Two and three checks give 0% and eight give 100% '
             'for every method because each target has its own disjoint pair of legal sites.', '',
             '| Dynamics | Step | Predictor | 4 checks | 5 checks | 6 checks | 7 checks |',
             '|---|---|---|---:|---:|---:|---:|']
    for family in ('linked','independent'):
        for reset in (True, False):
            label = 'redraw' if reset else 'ordinary'
            cell = results[family+'_'+label] = {}
            items = sorted(k for k, r in ref.items() if r['family']==family and r['reset']==reset)
            for method in methods:
                rows = [scores[method][k] for k in items]
                if any((r['family'], r['reset']) != (family, reset) for r in rows):
                    raise ValueError('Mismatched context')
                means = np.mean([[r[key] for key in keys] for r in rows], axis=0)
                cell[method] = dict(zip(keys, means.tolist()))
                lines.append('| '+' | '.join([family,label,NAMES[method],*[f'{v:.2%}' for v in means]])+' |')
            bayes_keys = ['expected'+str(b) for b in (4,5,6,7)]
            bayes = np.mean([[scores['routine_oracle'][k][v] for v in bayes_keys] for k in items], axis=0)
            cell['oracle_conditional_expectation'] = dict(zip(bayes_keys, bayes.tolist()))
            lines.append('| '+' | '.join([family,label,'Oracle (theoretical expectation)',*[f'{v:.2%}' for v in bayes]])+' |')
    lines.extend(['', 'Oracle has privileged knowledge of the true dynamics family and initial placement. '
                  'It filters the same public sensor prefix; future positions and realized random flips are unavailable.',
                  'The original single-object predictors are extended by multiplying their four location marginals. '
                  'Each model supplies 1,024 sampled configurations per decision. Tied plans share credit.'])
    write_json(run/(split+'_budgets.json'), results)
    (run/(split+'_budgets.md')).write_text('\n'.join(lines)+'\n')


def run(a):
    dest, parent, data = a.run.resolve(), a.parent.resolve(), a.dataset.resolve()
    cfg = read_json(dest/'protocol.json')
    orig = read_json(parent/'protocol.json')
    if any(cfg[k] != v for k, v in orig.items() if k != 'methods'):
        raise ValueError('Parent evaluation or training protocol changed')
    source = parent/'source'
    for path in ('scripts/train_routine_flow.py','src/latentworld/routine_flow.py','scripts/train_joint_nep.py',
                 'src/latentworld/routine_data.py','src/latentworld/household_routines.py','vendor/sgm/memsearch/models.py'):
        if sha(source/path) != sha(ROOT/path):
            raise ValueError('Parent code changed: '+path)
    if subprocess.check_output(['git','-C',str(dest/'HMS'),'rev-parse','HEAD'],text=True).strip() != HMS_COMMIT:
        raise ValueError('Unexpected HMS source revision')
    checked_link(parent/'cache', dest/'cache')
    for path, fingerprint in read_json(parent/'selection_locked.json').items():
        if sha(parent/path) != fingerprint:
            raise ValueError('Original selection changed: '+path)
        if path.endswith('.pt'):
            (dest/path).parent.mkdir(exist_ok=True)
            checked_link(parent/path, dest/path)
    def execute(script, params, log, legacy):
        command = [SGM_PYTHON if legacy else sys.executable, '-u', str(ROOT/'scripts'/script), *map(str, params)]
        env = worker_environment() if legacy else os.environ.copy()
        if legacy:
            env['FYP_TEXT_CACHE_DIR'] = str(ROOT.parent/'dataset/modeling_env_dynamics/cache/text_embeddings')
        print(log, flush=True)
        with (dest/'logs'/log).open('a') as stream:
            subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    def neural(phase, model, seed, split):
        legacy = model not in ('ar','flow')
        script = 'train_routine_nep.py' if legacy else 'train_routine_flow.py'
        execute(script, [phase,'--config',dest/'protocol.json','--dataset',data,'--run',dest,
                         '--method',model,'--seed',seed,'--split',split], f'{model}_{seed}_{phase}_{split}.log', legacy)
    for seed in cfg['seeds']:
        if not (dest/str(seed)/'hms_static_fit.json').exists():
            neural('fit','hms_static',seed,'val')
    sources = ['scripts/train_routine_nep.py','scripts/routine_hms.py','scripts/routine_sgm_heuristics.py',
               'scripts/finish_routine_paper_baselines.py','src/latentworld/routine_metrics.py',
               'scripts/run_routine_paper_baselines.sh','vendor/sgm/priors/detailed_prior_graph.pickle']
    lock = dict(protocol=sha(dest/'protocol.json'), original_lock=sha(parent/'selection_locked.json'),
                hms_revision=HMS_COMMIT, sources={s:sha(ROOT/s) for s in sources}, checkpoints={})
    for seed in cfg['seeds']:
        for model in LEARNED:
            fit = read_json(dest/str(seed)/(model+'_fit.json'))
            lock['checkpoints'][f'{seed}/{model}'] = dict(**fit,sha256=sha(dest/str(seed)/(model+'.pt')))
    lock_path = dest/'selection_locked.json'
    if lock_path.exists() and read_json(lock_path) != lock:
        raise ValueError('Comparison has already been locked with different inputs')
    write_json(lock_path, lock)
    for split in ('val','test'):
        for seed in cfg['seeds']:
            for model in (*EXISTING, *LEARNED):
                path = dest/str(seed)/(model+'_'+split+'.json.gz')
                if not path.exists():
                    neural('evaluate', model, seed, split)
                if model in EXISTING:
                    # Re-scoring must recover every published four-check decision,
                    # not merely match a rounded overall percentage.
                    old, new = read_json(parent/str(seed)/path.name), read_json(path)
                    if len(old)!=len(new) or any(any(r[k]!=s[k] for k in r) for r,s in zip(old,new)):
                        raise ValueError(f'Previous predictions changed for {seed}/{model}/{split}')
        if not all((dest/str(s)/(m+'_'+split+'.json.gz')).exists()
                   for s in cfg['seeds'] for m in ('random','priors','myopic','frequentist','bayesian','routine_oracle')):
            execute('routine_sgm_heuristics.py',['--run',dest,'--dataset',data,'--split',split],f'heuristics_{split}.log',True)
        report(dest,cfg,split)
        budget_report(dest,cfg,split)
    write_json(dest/'completed.json', dict(seeds=cfg['seeds'],test_households=cfg['test'],
               decisions_per_method=cfg['test']*6*len(cfg['seeds']),matched_original_records=True))
    print('Completed',dest/'test_report.md',dest/'test_budgets.md',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('run','parent','dataset'):
        parser.add_argument('--'+key, type=Path, required=True)
    run(parser.parse_args())
