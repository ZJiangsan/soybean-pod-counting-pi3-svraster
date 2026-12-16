from pathlib import Path
import sys
from common import read,write
def assign(run):
    split = read(run/'split.json')
    path = run/'processed/transforms.json'
    data = read(path)
    if sorted(f['file_path'] for f in data['frames'])!=sorted(split['train']+split['test']):
        raise ValueError('Pi3 did not process the full frame set')
    data.update(train_filenames=split['train'],val_filenames=split['test'],test_filenames=split['test'])
    write(path,data)


assign(Path(sys.argv[1]))
