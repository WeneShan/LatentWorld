# IEEE RA-L Manuscript (`Observable-Outcome Belief Factorization for Multi-Object Search under Imperfect and Occluded Inspections`)

This directory contains the complete **8-page IEEE Robotics and Automation Letters (`ieeeconf`, US Letter 10pt initial blind submission, anonymized)** manuscript, PaperCept-ready plain-ASCII abstract, verified 44-entry bibliography, reproducible vector figure generator, figures, and compiled PDF.

## Files
- [`main.tex`](main.tex): Complete 8-page `ieeeconf` IEEE RA-L blind-review manuscript source (`Anonymous Authors`, Times Roman/Math via `T1` + `mathptmx`, raw and plain abstract `<= 1,200` chars, zero overfull boxes, zero LaTeX font warnings, zero undefined citations/references).
- [`abstract_plain.txt`](abstract_plain.txt): Ready-to-paste 7-bit plain-ASCII PaperCept submission abstract (`<= 1,200` chars, zero TeX commands or non-ASCII punctuation).
- [`ieeeconf.cls`](ieeeconf.cls): Official IEEE PaperCept `ieeeconf` class file.
- [`references.bib`](references.bib): 44 verified BibTeX citations (`IEEEtran.bst` + `IEEEtranBSTCTL` listing up to 6 authors before `et al.`).
- [`main.pdf`](main.pdf): Compiled 8-page IEEE RA-L blind-review submission PDF.
- [`generate_paper_figures.py`](generate_paper_figures.py): Deterministic script regenerating `figures/fig1_teaser.pdf`, `fig2_architecture.pdf`, `fig3_mechanisms_and_homer.pdf`, and `fig4_scaling_and_pareto.pdf` directly from the prospective `results/2026-12-07_bstar_*/` and sealed `results/2026-12-06_v5_*/` JSON archives plus the tracked VirtualHome keyframe `assets/virtualhome/renders/upgrade3_case_study/comparison_split_keyframe.png`.

## Double-Anonymous Supplement Packaging (`git archive`)
To export a clean, standalone double-anonymous supplement archive from tracked Git objects (automatically excluding ignored `__pycache__` bytecode and historical V1--V4 scripts/results):

```bash
git archive --format=tar.gz -o bstar_anonymous_supplement.tar.gz HEAD \
  paper \
  assets/virtualhome/renders/upgrade3_case_study/comparison_split_keyframe.png \
  docs/V5_PROTOCOL.md docs/V5_STAGE2.md docs/V5_BSTAR_PROTOCOL.md \
  src/latentworld/v5_batch_replay.py \
  src/latentworld/v5_benchmarks.py \
  src/latentworld/v5_factorized_search.py \
  src/latentworld/v5_models.py \
  scripts/v5_experiment_io.py scripts/v5_synthetic.py \
  scripts/v5_run_e1_e3.py scripts/v5_run_e2_q12.py scripts/v5_run_e4_homer.py scripts/v5_run_e5_timing.py \
  scripts/v5_array.slurm scripts/run_v5_gpudebug_fastlane.slurm scripts/run_v5_sat3090_pack.slurm \
  scripts/bstar_io.py scripts/bstar_packed_tree.py scripts/bstar_selector.py \
  scripts/bstar_run_fresh_e1_e2.py scripts/bstar_run_e4_occlusion_filter.py scripts/bstar_run_e5_timing.py \
  scripts/reproduce_bstar_confirmatory_cis.py scripts/run_bstar_worker.slurm \
  tests/test_v5_benchmarks_and_models.py tests/test_v5_factorized_search.py tests/test_bstar_selector.py \
  results/2026-12-06_v5_e1_e3/summary.json \
  results/2026-12-06_v5_e2_q12/summary.json \
  results/2026-12-06_v5_e4_homer/summary.json \
  results/2026-12-06_v5_e5_timing/summary.json results/2026-12-06_v5_e5_timing/rows.jsonl \
  results/2026-12-07_bstar_fresh_e1_e2/summary.json \
  results/2026-12-07_bstar_fresh_e1_e2/household_paired_means.json \
  results/2026-12-07_bstar_fresh_e1_e2/calibrated_locks.json \
  results/2026-12-07_bstar_e4_occlusion/summary.json \
  results/2026-12-07_bstar_e5_timing/summary.json results/2026-12-07_bstar_e5_timing/rows.jsonl
```

## Rebuild (Full Checkout or Extracted Supplement Archive)
```bash
cd paper

# Regenerate all 4 vector figures from results/2026-12-07_bstar_*/ and results/2026-12-06_v5_e1_e3/
python3 generate_paper_figures.py

# Verify all 5 Holm tests, pooled Q=12 CIs, cross-budget CIs, and 55 locked calibration digests
python3 ../scripts/reproduce_bstar_confirmatory_cis.py

# Compile with Tectonic (or standard pdflatex + bibtex)
tectonic main.tex
```
