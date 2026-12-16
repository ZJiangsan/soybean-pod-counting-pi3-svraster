# Accelerating 3D soybean pod counting from handheld field video through Pi3-guided bundle adjustment

Jiangsan Zhao, Jianwei Tian and Xuean Cui

[Test plant 138-3-1](example/README.md) · [Model and video releases](https://github.com/ZJiangsan/soybean-pod-counting-pi3-svraster/releases)

The video and checkpoints are separate release assets. See the example instructions for availability and test commands.

## Reproduce the paper's paired comparisons

From this directory, run the following with Python 3 and NumPy.

```bash
python -m pip install numpy
python reproduce.py
```

Compare the output with expected.txt. Each row in paired.csv represents one plant. The 28 plants contributed 2,608 matched frames. The columns guided_s and colmap_s are elapsed camera preparation times in seconds from the paired same-node experiment. The guided and colmap columns contain pod counts from the full reconstruction comparison. The manual and reviewed columns contain original and reviewed annotation totals. Neither is an independent physical harvest count. The counting rules were developed retrospectively on this cohort.

The script resamples plants 30,000 times, keeping the two methods paired. Median time reduction is the median of the 28 individual reductions. Timing excludes SVRaster and pod counting. The archived reconstruction job had a different COLMAP timer. Use the paired benchmark for timing claims.

## Research scripts

| Directory | Purpose |
| --- | --- |
| video_workflow | Original raw-video processing, Nerfacto training, camera export and reference counting. See python video_workflow/run.py prepare --help for inputs. This earlier workflow has different defaults from the final paired comparison. |
| detector | Archived seven-image grouped Mask R-CNN training code. The specific checkpoint used for the frozen masks still needs verification. |
| soybean_full_guided095 | Pi3, guided matching and bundle adjustment, SVRaster training, rendering and mask lifting. Its original report includes intermediate experiments. |
| soybean_colmap28 | Native COLMAP baseline, reconstruction, shared strict counting and evaluation. The archived report reads guided predictions from references.csv. |
| soy_time28 | Separate camera timing experiment with balanced method order on the same node for each plant. |

Both reconstruction directories retain their own versions of soybean_overnight/svraster, including mask prediction, projection, cross-view association and ownership. The comparison uses cached masks for both routes. Do not substitute fresh detector predictions for only one route.

## Running the research jobs

These are Slurm scripts for the original study layout. Only the paired analysis and synthetic CPU tests can run from the included files alone. Field images, annotations, model weights, camera manifests, instance masks, seed clouds and GPU environments are external. The paired jobs begin with selected frames. The earlier video workflow has separate environment and data requirements.

Before submission, adapt cases.json paths and the seed directories in scene.py, the archived run names in soy_time28/run.py, the Slurm partition and the Python paths in each launcher. The case readers expand $HOME. The camera export environment is now named $HOME/venvs/camera_export. Supply Pi3 and model.safetensors under $HOME/Pi3, PyCOLMAP in the COLMAP environment and SVRaster revision 3503131b5558f5e5eaaab01881129a5f3bd79ad3 under $HOME/soybean_svraster_trial/vendor/svraster. The launchers check environment imports. Each GPU array allows five concurrent tasks.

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
