# 3D Soybean Pod Counting from Field Video with Pi3 Pose Refinement for SVRaster

**The full scripts will be available here soon.**

This repository accompanies *Three-dimensional reconstruction of soybean plants from handheld field video for pod phenotyping* by Jiangsan Zhao, Jianwei Tian, and Xuean Cui.

## Study overview

The study reconstructs individual soybean plants from handheld RGB field videos and counts pods visible in the reconstructed surfaces.

- **Camera pose refinement.** Pi3 estimates initial camera poses. Guided image pairing and bundle adjustment refine those poses for SVRaster reconstruction. The study benchmarks camera preparation time and reconstruction agreement across camera routes.
- **3D pod counting.** Mask R-CNN detects individual pods in video frames. Their masks are projected onto the reconstructed surface and linked across views. A cleanup step merges supported fragments and removes detached point clusters.
- **Evaluation.** The counting experiment measures the effect of cleanup on 33 recordings reconstructed with Nerfacto-refined Pi3 poses. Manual CloudCompare point annotations provide the reference counts.

## Planned release

The full release will include scripts for camera pose refinement, reconstruction, 3D pod counting and cleanup, and evaluation, along with instructions for reproducing the workflow.
