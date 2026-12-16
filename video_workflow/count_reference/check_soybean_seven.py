#!/usr/bin/env python3
"""Validate and fingerprint all seven explicitly selected manual pairs."""
import argparse
import hashlib
from pathlib import Path
import soybean_seven_reference as reference


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def inspect_dataset(data):
    manifest = []
    for stem in reference.VIEWS:
        for extension in ('.png', '.json'):
            path = data / (stem + extension)
            if not path.is_file():
                raise FileNotFoundError(f'Missing manual pair file: {path}. Put all seven PNG/JSON pairs in the project root.')
        view = reference.annotations(data, stem)
        truth = reference.ground_truth(view)
        if not truth or any(box is None or not mask.any() for box, mask in truth):
            raise ValueError(f'{stem}: annotation contains no usable pods or an empty polygon.')
        record = dict(stem=stem, image=str(view[0].resolve()), size=list(view[1]), pods=len(truth),
                      polygons=sum(map(len, view[2])), multipart_pods=sum(len(g)>1 for g in view[2]),
                      annotation_sha256=digest(data / (stem + '.json')), image_sha256=digest(view[0]))
        manifest.append(record)
        print('SEVEN_PAIR', stem, 'pods', record['pods'], 'polygons', record['polygons'], 'multipart_pods', record['multipart_pods'], 'size', record['size'], flush=True)
    print('SEVEN_PREFLIGHT_PASSED pairs=7 total_pods=' + str(sum(r['pods'] for r in manifest)), flush=True)
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path.cwd())
    inspect_dataset(p.parse_args().data)
