# Testing the 138-3-1 example

This example was selected after evaluation. Three plants matched the reviewed reference with Pi3-guided BA. Among them, 138-3-1 also matched with COLMAP and had the fewest frames. Both routes produced 55 pods from 76 frames. The reference is a reviewed annotation count. Equal totals do not establish correct instance matching. The separate Nerfacto-refined workflow yielded 53 after cleanup.

## Reviewer instructions

The scripts require the separate plant assets. Check [Releases](https://github.com/ZJiangsan/soybean-pod-counting-pi3-svraster/releases) for the plant archive. If absent, the model files have not been supplied here yet. Download SHA256SUMS and all plant-138.zip files into an empty directory. Set CODE to the absolute path of this repository and run from the download directory on Linux.

```bash
sha256sum -c SHA256SUMS
if test -f plant-138.zip.part0000; then cat plant-138.zip.part* > plant-138.zip; fi
unzip plant-138.zip
python -m pip install numpy scipy
python "$CODE/example/test_plant.py" count
```

The count test repeats association, filtering, merging and strict recovery from cached projections and assignments. Inspect recount/0/result.json and recount/assignments/FieldSoybeanVideos__138-3-1/strict.npz. No checkpoint inference is required for this test.

For the detector use a CUDA-enabled matching PyTorch and torchvision installation with NumPy and Pillow. Run the following on a GPU.

```bash
python "$CODE/example/test_plant.py" mask
```

The script verifies the detector and image hashes and tests the first reconstruction test view using the archived thresholds. Compare the printed 2D detection totals and inspect mask_test/masks/overlays. A single image does not give the 3D count.

For rendering use the CUDA environment of SVRaster revision 3503131b5558f5e5eaaab01881129a5f3bd79ad3 and supply its checkout path.

```bash
python "$CODE/example/test_plant.py" render --repo /path/to/svraster
```

Inspect geometry/rgb_checks and geometry/rgb_metrics.json. Start from a fresh extraction to avoid reusing cached renders. Nerfacto is a separate comparison model. Its checkpoint and config are archival. Restoring a training run requires mapping paths to the corresponding processed data and matching Nerfstudio environment.

## Preparing the assets on the original cluster

Run python example/collect_138.py to build an archive locally. It checks the run identity, frame order, detector and image hashes, required files and ZIP integrity. Use --help for overrides if multiple recordings or models are found. Verify the chosen Nerfacto run corresponds to the study. The collector only checks its path and file presence. It includes the original video, three checkpoints, testing frames, settings and cached counting inputs. It excludes optimizer files from the SVRaster directory. Allow room for two copies during splitting. With an authenticated GitHub CLI, --publish creates the public plant release. This option requires network access and write permission.
