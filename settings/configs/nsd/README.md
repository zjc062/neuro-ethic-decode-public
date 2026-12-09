# NSD settings

The NSD workflows use the four MindEye2 participants numbered 1, 2, 5 and 7. Run `python main.py --dataset nsd --list` from the repository root to see the workflow names.

| Workflow | Settings |
| --- | --- |
| `nsd/session_budget` | The released reconstructions, the CLIP model, the session conditions and their paired comparisons are in [session_budget.json](session_budget.json). |
| `nsd/alignment_and_refinement` | The ordered 64 test image IDs, checkpoints and generation settings are in [alignment_and_refinement.json](alignment_and_refinement.json). The five generation stages use one saved random seed per participant and recipient image, shared across the matched and mismatched controls. [Stage seeds](alignment_stage_seeds.csv) |
| `nsd/input_processing`, `nsd/spatial_smoothing`, `nsd/input_processing_recovered` | The beta files, voxel geometry, feature encoder, CPU profile, ridge penalties and spatial smoothing parameters are in [input_processing.json](input_processing.json). |

The [image assignment table](image_assignments.csv) records one row for each participant and nonshared image. The `partition` column identifies the training or development set. For the mismatched training control, sort the participant’s training images by `donor_order` and use the next image’s target, wrapping at the end. The `profile_order` column identifies the 160 images in the development profile and their order. Test images are drawn from the shared test gallery.

The public MindEye2 dataset and the CLIP B/32 model use their upstream `main` branches. For a run with a separately staged release, select its model and data locations in the corresponding JSON file.
