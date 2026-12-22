# Glioma Research Project

## Research objective

Develop a time-aware longitudinal glioma segmentation model
using actual elapsed time between MRI scans.

The proposed method is Delta-t ConvGRU with time-dependent
memory decay. A secondary objective is calibrated uncertainty
estimation for tumor volume changes.

## Instructions for AI agents

- Read README.md and HANDOFF.md first.
- Read all research reports under reports/.
- Inspect existing code, configurations and tests.
- Continue from the latest completed research day.
- Preserve previous experimental results.
- Never fabricate measurements or claim unsupported novelty.
- Use reproducible patient-level experiments.
- Investigate failures and record negative results.
- Keep README and HANDOFF.md updated after each research day.

## Scientific constraints

- Preserve the frozen patient split of 17/4/4.
- Keep held-out test images and masks untouched during development. From Day 6
  this means every patient in the frozen Day 6 lockbox.
- Prevent patient leakage and future-information leakage.
- Use fair training budgets for model comparisons.
- Separate measured results from estimates.
- Distinguish oracle persistence from independent predictions.
- Treat the 25-patient cohort as a development pilot.

## Hardware constraints

- Primary development device: MacBook M1 with 8 GB RAM.
- Use MPS wherever supported.
- Maintain at least 6 GiB of free disk space.
- Use bounded data loading.
- Avoid full-volume disk caching, except the compressed Day 6 slice cache.

## Data privacy

- Never commit raw MRI data or patient-level manifests.
- Never commit private predictions, figures or model checkpoints.
- Respect dataset usage terms.
- Do not assume that GitHub contains the original research data.
- Inspect Git exclusions before every commit and push.

## Research records

The reports directory is the primary record of completed
experiments. Verify all numerical claims against those reports.

Do not proceed to publication-quality claims until experiments
have been validated on a sufficiently large unseen cohort.
