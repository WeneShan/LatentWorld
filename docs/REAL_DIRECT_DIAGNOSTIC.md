# Real Direct Current and Rule Imitation

This round diagnoses the failed real-SGM Teacher before any further compression or Flow training. The previous selected Bottleneck model scored 2.60% Accuracy / 0.2773 NDCG after 20,200 updates; its validation diagnostic baselines scored 22.85% and 34.15%. The original artifacts and failed gate remain unchanged.

## Confirmed interface observations

- All 100 train / 20 validation scenes pass public-ID uniqueness, reference hashing, candidate membership, timestamp boundary, manifest hash and description-matched truth-label checks. Candidate counts vary from 32 to 79; each query is scored separately, without candidate padding.
- The query identifies a **description-matching set**, not a unique simulator object. In validation, 601 of 2,000 queries have multiple valid locations. Distinct furniture instances may have identical descriptions. Their public references remain distinct; truth object IDs are evaluation-only.
- The prior uses public object and furniture categories. The previous neural serialization omitted these fields from current queries, bound facts and layout records. This diagnostic includes those already-public categories and labels. The evidence writer still never receives queries, hidden world states, target labels or simulator object IDs.
- Previous candidate-order checks had aligned maximum logit error **0**, but low strict top-1 consistency. Many highest scores were tied. This is not evidence of misaligned candidate indices. New reports keep strict top-1 consistency but separately check aligned logits, tolerance-based top sets, top margins and tie frequency.

The frozen T5 descriptor limit is 128 tokens in this diagnostic (previously 64). GPU preflight measures evidence and query lengths and rejects truncation. No trainable parameter shape or memory-only scoring path changes. The shared Fourier clock, reference encoding, BCE and pairwise ranking remain.

Because category serialization and the text-length limit also change, comparing this direct model with the archived compressed model is **not a compression-only causal comparison**. A gain locates a working path; it cannot on its own prove compression caused the previous failure.

## Two independent objectives

Both models bypass the Bottleneck entirely and start independently from the same recorded controlled compressed checkpoint. Its Bottleneck weights are unused and frozen; all diagnostic checkpoints use phase `direct_diagnostic`, lack Flow-target qualification and explicitly forbid downstream training.

1. **Direct Current** uses the simulator's description-matched current-location positives. At prefix `p`, inputs contain only static public layout and observations `steps[:p]`; labels are from `labels.steps[p]`. The target step's observation is unavailable to the writer.
2. **Rule Imitation** uses `last_observed_then_prior` targets computed from exactly that prefix and a prior fitted only on the training split. No current simulator truth enters this objective's target builder. World truth is still used separately to measure Accuracy/NDCG.

The rule has ties on 3,077/10,000 train and 588/2,000 validation queries. Training supervises **all exact rule-score maximizers**. A list-index tie breaker is not a world fact and conflicts with reference permutation augmentation. Evaluation reports both membership in the rule's maximizing set and exact agreement with its original first-listed winner. The original rule's world Accuracy/NDCG is recomputed unchanged, not replaced with an easier metric.

Each update consistently renames the full public layout, observations, candidate IDs and positive labels by one random bijection. Object categories and facts do not change. Rule targets are produced before augmentation and then remapped with the same bijection. No history tasks, language loss, temporal-pair loss, LLM, Flow or SGM training run in this round.

## Evaluation and interpretation

Both objectives train on the same 10,000 current prefixes, with a 20,000-update cap. Periodic train/val evaluation uses a fixed stride; validation Accuracy then NDCG selects Direct Current, while validation rule agreement then NDCG selects Rule Imitation. Each selected checkpoint receives a complete 10,000-query training evaluation and 2,000-query validation evaluation. Test scenes are not opened.

Validation also scores normal, zero, other-scene, random and row-permuted evidence. Direct memories have variable lengths; the evaluator never stacks them as fixed 128-slot tensors. Four candidate/ID permutations at three prefixes per scene include public layout and correctly remapped labels.

Direct Current's diagnostic gate uses relative baselines: Accuracy above category prior and at least the last-observed rule, positive lower scene-bootstrap NDCG intervals over both, and useful zero/swap-memory sensitivity. It does **not** require 95% world-state accuracy under partial observation. The 95% agreement requirement applies only to the deterministic rule-imitation sanity task. Candidate-score equivariance is a numerical contract, separate from world accuracy and arbitrary tie breaking.

A complete negative result in one objective does not suppress the other independent experiment. Completion and diagnostic success are separate statuses. Neither authorizes Flow. Low train scores narrow the search to input representation, Reader or optimization; by themselves they do not prove an implementation bug. High train/low validation suggests a transfer problem. Any later claim about the Bottleneck requires matching the repaired interface and initialization.

## Artifacts and budgets

`preflight/interface_audit.json` includes corpus statistics and ten real sample traces with raw/canonical references, the actual 64-dimensional reference code, object query fields, every candidate's descriptors and labels, and GPU logits before/aligned after permutation. `training_prior.json` is frozen from training only. Each objective saves optimizer/sampler/augmentation RNG alongside latest weights, selected weights, periodic train/val reports, complete final reports and its diagnostic gate.

`real_direct_pipeline` inherits job 2997534's 4,689 seconds plus all earlier charges. Before this run, the existing 8-hour round has 17,140 seconds left; the 24-hour total has 63,474 seconds left. The Slurm request is one GPU, one CPU, 64 GB, 3h50m maximum, with a 40-minute completion buffer. Stage caps are 10m preflight and 90m per objective. No budget is reset, no unrelated job is cancelled and no automatic requeue/resubmission is enabled.
