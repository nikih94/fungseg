# Removing optional FIVES training support

FIVES support is isolated and disabled by default. To remove it completely:

1. Remove `data.use_fives` from `DEFAULT_CONFIG` in `src/utils/config.py` and from maintained YAML configurations that declare it.
2. Remove FIVES record loading from shared training/preflight setup in `src/data/training_setup.py`. Remove `FivesPatchDataset` (including its geometry-weight-builder pass-through), `combine_training_datasets`, and auxiliary dataset construction from `src/data/training_setup.py`; remove its compatibility re-export, FIVES record logging, patch diagnostics, and fold counts from `src/train.py`. Remove FIVES membership metadata and record pass-through from `src/analysis/training_memory.py`, whose benchmark uses the shared training-loader factory. Restore the static-cached (or direct, when disabled) fungal dataset as the direct argument to the training loader; do not remove `src/data/patch_cache.py`, whose training and validation caches are independent of FIVES.
   Remove the non-inoculum FIVES index extension in inoculum-spreading batch construction; keep the fungal sampler and augmentation safeguards.
   Also remove the `fives_patch_records` pass-through in `src/leave_one_out.py` and shared `run_training_stage` arguments. Both inner and refit stages currently receive auxiliary FIVES training records; FIVES never enters outer metadata membership or evaluation.
3. Delete `src/data/fives.py`, `src/visualize_fives_patches.py`, and `tests/test_fives.py`.
4. Remove FIVES sections and file references from `README.md`, `DESCRIPTION.md`, `PATCHING_DESCRIPTION.md`, and `AGENTS.md`, then delete this file.
5. Confirm that `rg -n "FIVES|fives|use_fives" --glob '!data/**' .` has no feature references and run the full unit test suite.
