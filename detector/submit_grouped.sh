#!/usr/bin/env bash
set -euo pipefail
code=$(cd "$(dirname "$0")" && pwd)
data=${1:-$HOME/soybean_annotations}
python_bin=${SOYBEAN_PYTHON:-$HOME/venvs/nerfstudio/bin/python}
mkdir -p "$data/runs"
root=$(mktemp -d "$data/runs/grouped_maskrcnn_XXXXXXXX")
root=$(cd "$root" && pwd)
mkdir "$root/code" "$root/inputs"
cp "$code/"*.py "$code/train_grouped.sbatch" "$root/code/"
PYTHONPATH="$root/code" "$python_bin" - "$data" "$root/inputs" <<'PY'
import json
import shutil
import sys
from pathlib import Path
from check_soybean_seven import digest, inspect_dataset

source, snapshot = map(Path, sys.argv[1:])
manifest = inspect_dataset(source)
if not any(row['multipart_pods'] for row in manifest):
    raise SystemExit('No multipart pod groups found in the seven input files. Check the annotation directory.')
for row in manifest:
    for ext, field in (('.png', 'image_sha256'), ('.json', 'annotation_sha256')):
        name = row['stem'] + ext
        shutil.copyfile(source / name, snapshot / name)
        if digest(snapshot / name) != row[field]:
            raise RuntimeError(f'Input changed while copying: {name}')
(snapshot / 'manifest.json').write_text(json.dumps(manifest, indent=2))
PY
job=$(sbatch --parsable --output="$root/slurm-%A_%a.log" "$root/code/train_grouped.sbatch" "$root" "$python_bin")
printf 'TRAINING_ARRAY %s\nOUTPUT %s\n' "$job" "$root"
