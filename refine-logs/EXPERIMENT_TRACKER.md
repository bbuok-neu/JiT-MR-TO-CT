# Experiment Tracker

| Run ID | Milestone | Purpose | System / Variant | Split | Metrics | Priority | Status | Notes |
|--------|-----------|---------|------------------|-------|---------|----------|--------|-------|
| R001 | M0 | dataloader sanity | baseline dataset, stage=end2end | train/test tiny | batch shapes | MUST | TODO | verify CT target and MIND condition |
| R002 | M0 | PatchNCE smoke | two-view MIND + PatchNCE | train tiny | flow loss, PatchNCE loss | MUST | TODO | finite backward pass |
| R003 | M1 | reproduce baseline | direct MIND+ControlNet end2end | full split | PSNR, SSIM, MAE | MUST | TODO | no PatchNCE |
| R004 | M2 | main method | same-slice PatchNCE + spatial mask | full split | PSNR, SSIM, MAE | MUST | TODO | default weight 0.05 |
| R005 | M3 | novelty ablation | two-view perturbation without PatchNCE | full or subset | PSNR, SSIM, MAE | MUST | TODO | isolate augmentation effect |
| R006 | M3 | mask ablation | PatchNCE without spatial mask | full or subset | PSNR, SSIM, MAE | MUST | TODO | test false-negative risk |
| R007 | M3 | layer ablation | shallow/mid/shallow+mid | subset first | PSNR, SSIM, memory | NICE | TODO | run after R004 |
| R008 | M4 | qualitative diagnosis | baseline vs PatchNCE | selected hard cases | panels, error maps | MUST | TODO | paper figure candidates |