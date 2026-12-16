Run bash soy_time28/submit.sh paired from HOME on Trinity.
Each task benchmarks Pi3 + guided BA and native COLMAP sequentially on one
node using the full saved frame lists. Half run guided first, half COLMAP first.
All tasks use 12 CPU threads and one allocated GPU. COLMAP runs on CPU as
in the original experiment. Five concurrent tasks are allowed. Images are
read for verification before timing. Both wall timers include process startup
and camera export. Guided includes Pi3, split assignment, Nerfstudio camera
conversion and refinement, with no radiance-field training. Native COLMAP
includes feature extraction, exhaustive matching, mapping and export. Common
input preparation, verification, SVRaster and counting are outside the timers.
One run per plant per method. This is a timing replication, not new counts.
The published 574.4 seconds refers to the earlier separate COLMAP run.
Use only the new paired times together for a same-node estimate.
The optional guided argument replaces paired to run guided alone, comparing
to archived COLMAP times with unknown hardware matching.
Outputs are in a new directory. Return the soy_time28_*.zip under HOME even
if incomplete. The archive contains timings and diagnostic metadata only.
