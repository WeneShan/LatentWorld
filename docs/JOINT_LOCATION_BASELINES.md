# Supplementary methods for the 300-household joint search benchmark

The published Flow and NEP results are reused at their locked checkpoints. The supplementary evaluation uses the original 300/20/20 split, public inventory and observation tape, four targets, eight locations, prediction times 10, 30 and 60, and the same search action and tie policy. The prior final-test comparison was already public when these additional methods were specified.

| Method | Evidence and prediction rule |
|---|---|
| Uniform prior | Each object's location is uniform, as specified by the benchmark's stationary marginals. Ties in decisions follow the original evaluator's public order. |
| Last seen | Copy the latest positive sighting of each object. Use a uniform marginal before its first sighting. |
| Inspection frequency | Divide sightings of an object at a site by actual inspections of that site. Uninspected sites receive the uniform prior score. Normalize the scores across sites, with a uniform fallback if all are zero. |
| Beta evidence | Each object/site pair starts with Beta(1,7), mean 1/8. Add hits and confirmed local misses. Normalize posterior means over the eight sites. |
| Dynamic Bayes product | Track a categorical belief per object. Condition on both exhaustive inspections together, then propagate one step with the public 20% redraw rate and uniform one-object redraw distribution. |
| Joint k-nearest neighbors | Retrieve similar training windows in the frozen codec's latent space and predict a histogram of their **four-object configurations**, with one uniform pseudo-observation in total. |
| Oracle reference | Use the archived exact conditional distribution with the known benchmark dynamics and uncertainty over the household's hidden regime. It is scored as a model-aware decision reference. |

The last-seen, frequency and Beta rules adapt the Myopic, Frequentist and Bayesian comparisons of the original SGM paper to the public four-object inventory. [Kurenkov et al., ICML 2023, §5.3](https://proceedings.mlr.press/v202/kurenkov23a/kurenkov23a.pdf#page=7)

The first five rules form a joint forecast by multiplying four normalized marginals. These are adaptations to this benchmark. The frequency and Beta rules use evidence only at inspected sites. The last-seen rule deliberately uses only the last positive sighting. The dynamic Bayesian filter has access to the simulator's aggregate redraw rate.

Joint kNN uses the original train-only latent normalization, aligns object and candidate node rows by their public registry order, and appends the mean of remaining context nodes. It measures Euclidean distance on this vector, breaks neighbor ties by training-row order, and chooses k from 8, 32, 128 or 512 using mean joint Brier over all validation windows. Only training examples enter the neighbor index. Test forecasts are formed before attaching evaluation labels. The supplemental methods are deterministic conditional on the archived representation. NEP and Flow retain their three training seeds.

All methods share the original joint Brier and budgeted search evaluator. For each context the report distinguishes success on the realized world from expected success under the reference posterior. The summary averages historical training seeds within a context and bootstraps paired differences by household. The reference maximizes expected search utility and can lose to another method on a finite sample of realized worlds.

From the repository root, use the existing experimental environment, extracted data and model artifacts described in the [300-household release](../results/2026-11-18_joint_location_flow_300/README.md). For a checkout restored from the release, also copy the archived run metadata into the extracted run directory with `cp -rn results/2026-11-18_joint_location_flow_300/. runs/joint_nep_300_3204536/`.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python scripts/compare_joint_baselines.py \
  --dataset ../dataset/joint_nep_300_3204536 \
  --run runs/joint_nep_300_3204536 --output runs/joint_baselines_new
```
