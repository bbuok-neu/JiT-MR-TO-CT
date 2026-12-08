# Contrastive Zero-Shot MRI-to-CT Implementation Plan

## Goal

Build on the ControlNet zero-shot MRI-to-CT branch where JiT/base diffusion and ControlNet are trained from scratch. Add same-slice PatchNCE supervision to encourage ControlNet to extract cleaner modality-invariant structural features from MIND conditions.

## Baseline Entry Points

- `main_controlnet.py`: CLI, dataloader creation, model creation, optimizer, training loop.
- `dataset_zeroshot.py`: CT/MR loading, CT intensity perturbation, MIND computation.
- `denoiser_controlnet.py`: Base DiffusionModelUNet, ControlNet, flow-matching loss, sampling.
- `engine_controlnet.py`: per-epoch training/evaluation loop and TensorBoard logging.

## Phase 1: Minimal Same-Slice PatchNCE

1. Extend `dataset_zeroshot.py` so training can return two independently intensity-augmented MIND views from the same CT slice:
   - `ct_target`: z-score normalized CT target.
   - `mind_view1`: MIND(aug1(CT)).
   - `mind_view2`: MIND(aug2(CT)).
   - Keep test output unchanged: `ct_target`, `MIND(MR)`.

2. Add CLI switches in `main_controlnet.py`:
   - `--enable_patchnce`
   - `--patchnce_weight`
   - `--patchnce_layers`
   - `--patchnce_dim`
   - `--patchnce_temperature`
   - `--patchnce_num_patches`
   - `--patchnce_min_neg_distance`

3. Add training-only projection heads in `denoiser_controlnet.py`:
   - One projection head per selected ControlNet feature level.
   - Input: ControlNet feature map `B x C_l x H_l x W_l`.
   - Output: normalized contrastive embedding `B x d x H_l x W_l`.
   - Projection heads are optimized during training and not used at inference.

4. Expose ControlNet intermediate features:
   - Prefer using lightweight forward hooks on selected ControlNet blocks.
   - Keep normal ControlNet residual output behavior unchanged for generation.
   - Only collect features when `enable_patchnce` and model is training.

5. Implement `losses_patchnce.py`:
   - Same-location features across two views are positives.
   - Other spatial locations from the same slice are candidate negatives.
   - Exclude negatives whose feature-map coordinate distance is below `patchnce_min_neg_distance`.
   - Use sampled anchors to control memory.

6. Modify `Denoiser_ControlNet.forward`:
   - Default path remains the existing flow-matching loss.
   - If PatchNCE is enabled and a second MIND view is provided, run ControlNet on both views with the same `zt` and `t`.
   - Compute `loss_total = loss_flow + patchnce_weight * loss_patchnce`.
   - Return either scalar loss or a small dict internally so `engine_controlnet.py` can log both components.

7. Update `engine_controlnet.py`:
   - Accept batches with either two items or three items.
   - Log `train/loss_flow`, `train/loss_patchnce`, and `train/loss_total` when available.
   - Preserve backward compatibility for stage1 and non-PatchNCE training.

## Phase 2: Verification

1. Syntax/import check on changed files.
2. CPU smoke test with a tiny fake dataset if dependencies are available.
3. Confirm non-PatchNCE baseline command still constructs dataloaders and model.
4. Confirm PatchNCE command produces finite flow and contrastive losses.
5. Inspect TensorBoard scalar names and checkpoint compatibility.

## Phase 3: Experiment Defaults

Recommended first run:

```bash
python main_controlnet.py \
  --data_path /path/to/dataset \
  --stage end2end \
  --enable_patchnce \
  --patchnce_weight 0.05 \
  --patchnce_layers down0 down1 down2 \
  --patchnce_dim 128 \
  --patchnce_temperature 0.07 \
  --patchnce_num_patches 256 \
  --patchnce_min_neg_distance 5 \
  --output_dir ./output_patchnce_end2end
```

Ablation order after the first successful run:

1. Baseline: no PatchNCE.
2. PatchNCE weight: `0.01`, `0.05`, `0.1`.
3. Layers: shallow only, mid only, shallow+mid.
4. Negative distance: `3`, `5`, `9`.
5. Number of sampled patches: `128`, `256`, `512`.