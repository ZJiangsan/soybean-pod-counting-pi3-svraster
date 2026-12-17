# Pi3-Guided Image Pair Selection and Bundle Adjustment for Accelerated 3D Soybean Pod Counting from Single-Pass Handheld Video

Jiangsan Zhao, Jianwei Tian and Xuean Cui

[Reproduce the paired results](#reproduce-the-papers-paired-comparisons) · [Test plant 138-3-1](example/README.md) · [Download the video and checkpoints](https://github.com/ZJiangsan/soybean-pod-counting-pi3-svraster/releases/tag/plant-138-3-1-v1)

An operator filmed each individually presented soybean plant beside a crop row in one circular pass at a single height under natural light. Recording took about 16 s per plant. Pi3 predicts camera geometry to select which frames to match and to initialize bundle adjustment (BA). The refined poses support SVRaster reconstruction and the projection of Mask R-CNN detections onto a labeled 3D surface.

## What the experiments measured

- **Image pairing.** On 29 recordings held out from pairing development, guided selection improved the share of reconstructed points near a reference surface on 24 recordings relative to temporal pairing at the same pair budget. The median paired gain was 10.85 percentage points at a tolerance of 1% of reference length. This separate geometry experiment is described in the manuscript and Methods S1.
- **Camera preparation.** Across 2,608 matched frames from 28 plants, median times were 91.3 s for GPU-assisted Pi3-guided BA and 550.6 s for CPU-based COLMAP. The median within-plant reduction was 83.2%. Summing across plants gave 1.29 versus 5.69 hours, a cumulative saving of 4.40 hours (77.3%). The timers exclude shared input preparation, reconstruction and counting.
- **Visible pod counts.** With identical reconstruction settings, segmentation masks and counting rules, mean absolute errors were 4.64 pods per plant for guided BA and 4.57 for COLMAP. The paired difference was 0.07 pods (95% bootstrap interval −1.43 to 1.82). Annotators marked distinguishable pods in 3D and consulted source video for ambiguous cases. Review followed inspection of prediction discrepancies. The study evaluated individually presented plants and did not validate intact canopies or physical harvest totals.

The public example includes the original video, 76 frames, Mask R-CNN weights, SVRaster and Nerfacto checkpoints, camera parameters and cached counting inputs. The release tag preserves the original code and assets. Use the instructions on the main branch for the current manuscript.

## Reproduce the paper's paired comparisons

From this directory, run the following with Python 3 and NumPy.

```bash
python -m pip install numpy
python reproduce.py
```

Compare the output with [expected.txt](expected.txt). The script reproduces the full-view timing and count statistics from [paired.csv](paired.csv). It does not rerun the 29-recording geometry experiment. Each row in paired.csv represents one plant. The 28 plants contributed 2,608 matched frames. The columns guided_s and colmap_s are elapsed camera preparation times in seconds from the paired same-node experiment. The guided and colmap columns contain pod counts from the full reconstruction comparison. The manual and reviewed columns contain original and reviewed annotation totals. Neither is an independent physical harvest count. The counting rules were developed retrospectively on this cohort.

The script resamples plants 30,000 times, keeping the two methods paired. Median time reduction is the median of the 28 individual reductions. Timing excludes SVRaster and pod counting. The archived reconstruction job had a different COLMAP timer. Use the paired benchmark for timing claims.

## Research scripts

| Directory | Purpose |
| --- | --- |
| video_workflow | Original raw-video processing, Nerfacto training, camera export and reference counting. See python video_workflow/run.py prepare --help for inputs. This earlier workflow has different defaults from the final paired comparison. |
| detector | Archived seven-image grouped Mask R-CNN training code. The example includes a checkpoint and hash checks for plant 138-3-1. The paired study used cached masks. |
| soybean_full_guided095 | Pi3, guided matching and bundle adjustment, SVRaster training, rendering and mask lifting. Its original report includes intermediate experiments. |
| soybean_colmap28 | Native COLMAP baseline, reconstruction, shared strict counting and evaluation. The archived report reads guided predictions from references.csv. |
| soy_time28 | Separate camera timing experiment with balanced method order on the same node for each plant. |

Both reconstruction directories retain their own versions of soybean_overnight/svraster, including mask prediction, projection, cross-view association and ownership. The comparison uses cached masks for both routes. Do not substitute fresh detector predictions for only one route.

## Running the research jobs

These are Slurm scripts for the original study layout. Only the paired analysis and synthetic CPU tests can run from the included files alone. Field images, annotations, model weights, camera manifests, instance masks, seed clouds and GPU environments are external. The paired jobs begin with selected frames. The earlier video workflow has separate environment and data requirements.

Before submitting jobs to Slurm, adapt cases.json paths and the seed directories in scene.py, the archived run names in soy_time28/run.py, the Slurm partition and the Python paths in each launcher. The case readers expand $HOME. The camera export environment is now named $HOME/venvs/camera_export. Supply Pi3 and model.safetensors under $HOME/Pi3, PyCOLMAP in the COLMAP environment and SVRaster revision 3503131b5558f5e5eaaab01881129a5f3bd79ad3 under $HOME/soybean_svraster_trial/vendor/svraster. The launchers check environment imports. Each GPU array allows five concurrent tasks.

After preparing those inputs, submit the following jobs separately. Wait for the reconstruction outputs before benchmarking and update the run paths.

```bash
bash soybean_full_guided095/submit.sh
bash soybean_colmap28/submit.sh native
bash soy_time28/submit.sh paired
```

To apply the same strict rule to a completed guided run, use the new adapter below for each index from 0 through 27. Supply a new destination. It checks the plant and frame order and links to the existing counting directory. Compare the strict field in each resulting result.json with the guided column of paired.csv by plant name. The adapter has not been validated on the Trinity outputs.

```bash
python soybean_colmap28/recount_guided.py "$GUIDED_RUN" "$NEW_OUTPUT" 0
```

## CPU tests

```bash
python -m pip install numpy scipy pillow opencv-python-headless scikit-image scikit-learn
python soybean_full_guided095/soybean_overnight/svraster/test_cpu.py
python soybean_colmap28/soybean_overnight/svraster/test_cpu.py
```

These synthetic tests cover mask projection and association, ownership, recovery, input preservation and missing cases. They do not validate trained models or full GPU reconstruction.
