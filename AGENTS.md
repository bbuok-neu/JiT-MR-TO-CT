## Current Research Direction

The first implementation target for the zero-shot MRI-to-CT method is:

`same-slice PatchNCE + spatial distance mask`

Use this as the default design when discussing or implementing the contrastive ControlNet improvement.

Implementation assumptions:
- Positive samples are same-location patch features from two intensity-augmented views of the same CT slice.
- Negative samples are other patch locations from the same slice.
- Apply a spatial distance mask so nearby patches are excluded from the negative set.
- Do not include MIND-similarity false-negative filtering, VICReg, or MIND reconstruction heads in the first implementation unless explicitly requested.
- Projection heads are training-only modules attached to selected ControlNet feature levels for contrastive loss computation.
- The working branch for this task is `codex/contrastive-patchnce`.