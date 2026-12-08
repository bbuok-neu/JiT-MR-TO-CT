# Experiment Plan

**Problem**: Zero-shot MRI-to-CT synthesis using CT-only training and MIND-based ControlNet conditioning.
**Method Thesis**: Same-slice PatchNCE with a spatial distance mask can make ControlNet learn cleaner structural features from intensity-perturbed CT MIND, improving MRI-to-CT transfer because MIND(CT) and MIND(MRI) share local structure.
**Date**: 2026-05-14

## Claim Map

| Claim | Why It Matters | Minimum Convincing Evidence | Linked Blocks |
|-------|----------------|-----------------------------|---------------|
| C1: PatchNCE improves modality-invariant structure extraction in ControlNet | This is the core novelty beyond direct MIND conditioning | Better PSNR/SSIM/MAE and visibly cleaner bone/edge structure than direct MIND+ControlNet under the same end-to-end setting | B1, B2, B5 |
| C2: Same-slice negatives with spatial masking are sufficient for a practical first version | Keeps the method simple and easy to reproduce | Similar or better gains than heavier variants, with stable training and no extra MR labels | B2, B3 |

## Paper Storyline

- Main paper must prove: PatchNCE supervision on ControlNet features improves zero-shot MRI-to-CT synthesis over direct MIND+ControlNet and strong diffusion baselines.
- Appendix can support: sensitivity to PatchNCE layer choice, patch count, distance threshold, and loss weight.
- Experiments intentionally cut from the first implementation: MIND-similarity false-negative filtering, VICReg, and MIND reconstruction heads.

## Experiment Blocks

### Block 1: Main Zero-Shot Result

- Claim tested: C1.
- Why this block exists: Establish whether the proposed contrastive ControlNet improves final synthesis quality.
- Dataset / split / task: Existing MR/CT train-test split; train uses CT-only MIND conditions, test uses MIND(MR).
- Compared systems: direct MIND+ControlNet end2end baseline, PatchNCE-ControlNet, and external reported/available baselines such as MIDiffusion and FGDM when comparable.
- Metrics: PSNR, SSIM, MAE; optionally LPIPS or edge/bone-focused metrics if available.
- Setup details: same optimizer, epochs, image size, batch size, and sampling steps as baseline.
- Success criterion: PatchNCE improves the direct MIND+ControlNet baseline consistently and does not degrade visual structure.
- Failure interpretation: PatchNCE layer selection, weight, or false negatives may be hurting; inspect feature maps and reduce contrastive strength.
- Table / figure target: Main quantitative table and representative qualitative figure.
- Priority: MUST-RUN.

### Block 2: Novelty Isolation

- Claim tested: C1 and C2.
- Why this block exists: Show that the gain comes from same-slice PatchNCE rather than merely stronger intensity augmentation.
- Dataset / split / task: Same as Block 1.
- Compared systems: baseline perturbation only, two-view perturbation without PatchNCE, PatchNCE without spatial distance mask, PatchNCE with spatial distance mask.
- Metrics: PSNR, SSIM, MAE, training stability, loss curves.
- Setup details: keep all non-contrastive hyperparameters fixed.
- Success criterion: PatchNCE with spatial mask is best or most stable among minimal variants.
- Failure interpretation: negative sampling may be too hard/too easy; tune distance threshold and layer selection.
- Table / figure target: Main ablation table.
- Priority: MUST-RUN.

### Block 3: Simplicity Check

- Claim tested: C2.
- Why this block exists: Defend the first method against overbuilt alternatives.
- Dataset / split / task: Same as Block 1.
- Compared systems: shallow-only PatchNCE, mid-only PatchNCE, shallow+mid PatchNCE, all selected levels.
- Metrics: PSNR, SSIM, MAE, GPU memory, time per iteration.
- Setup details: default `patchnce_weight=0.05`, `patchnce_dim=128`, sampled patches fixed.
- Success criterion: a compact layer set achieves most of the gain.
- Failure interpretation: ControlNet useful structural features may emerge at a different depth than expected.
- Table / figure target: Appendix ablation unless decisive.
- Priority: MUST-RUN if first PatchNCE result is positive; otherwise NICE-TO-HAVE.

### Block 4: Hyperparameter Sensitivity

- Claim tested: Robustness of C1.
- Why this block exists: Avoid a fragile one-setting claim.
- Dataset / split / task: Same as Block 1.
- Compared systems: weights `0.01/0.05/0.1`, distances `3/5/9`, patches `128/256/512`.
- Metrics: PSNR, SSIM, MAE, memory, convergence.
- Setup details: one factor at a time from the default config.
- Success criterion: at least a small stable region around the chosen default.
- Failure interpretation: method may need adaptive weighting or layer-specific weights.
- Table / figure target: Appendix.
- Priority: NICE-TO-HAVE.

### Block 5: Failure and Qualitative Diagnosis

- Claim tested: C1.
- Why this block exists: Top-tier review will care where zero-shot transfer still breaks.
- Dataset / split / task: Hard test slices with low contrast, unusual anatomy, or artifacts.
- Compared systems: direct MIND+ControlNet vs PatchNCE-ControlNet.
- Metrics: visual panels plus local edge/structure analysis if available.
- Setup details: save MIND input, generated CT, target CT, and error map.
- Success criterion: PatchNCE visibly reduces structural hallucination or edge noise in representative cases.
- Failure interpretation: MIND invariance is insufficient for some regions; may motivate a later MIND-similarity filter or reconstruction auxiliary.
- Table / figure target: Main qualitative figure and appendix failure cases.
- Priority: MUST-RUN after a trained model exists.

## Run Order and Milestones

| Milestone | Goal | Runs | Decision Gate | Cost | Risk |
|-----------|------|------|---------------|------|------|
| M0 | Sanity | tiny dataset dataloader, one forward/backward, finite PatchNCE loss | code path runs without breaking baseline | minutes to 1 GPU-hour | MONAI hooks or feature dimensions mismatch |
| M1 | Baseline | reproduce direct MIND+ControlNet end2end | baseline reaches previous quality range | full training run | branch may differ from older local results |
| M2 | Main method | PatchNCE default run | improves or matches baseline with cleaner structure | full training run | loss weight too high may hurt generation |
| M3 | Decision ablations | mask/no-mask, two-view/no-NCE, layer choice | isolates novelty | 3-6 runs | compute budget |
| M4 | Paper polish | qualitative panels, sensitivity, failure cases | figures tell a convincing story | variable | visual improvements may be slice-dependent |

## Compute and Data Budget

- Total estimated GPU-hours: one baseline plus one main PatchNCE run first; ablations only after M2 passes.
- Data preparation needs: existing `ct/train`, `ct/test`, `mr/test` layout; training MR is not required for the zero-shot claim.
- Human evaluation needs: qualitative inspection of generated CT structure and error maps.
- Biggest bottleneck: ControlNet feature extraction for two MIND views may increase memory/time.

## Risks and Mitigations

- Risk: same-slice negatives include anatomically similar structures and create false negatives.
- Mitigation: spatial distance mask first; later add MIND-similarity filtering only if needed.

- Risk: PatchNCE dominates flow-matching loss.
- Mitigation: start with `patchnce_weight=0.05`, log separate losses, and include a `0.01` fallback.

- Risk: feature hooks depend on MONAI ControlNet internals.
- Mitigation: keep feature collection isolated behind a small adapter and preserve normal ControlNet outputs.

## Final Checklist

- [ ] Main paper tables are covered
- [ ] Novelty is isolated
- [ ] Simplicity is defended
- [ ] Frontier contribution is justified or explicitly not claimed
- [ ] Nice-to-have runs are separated from must-run runs