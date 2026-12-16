import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
import statistics
import sys
import zipfile

ROUTES = ('initial', 'guided_ba', 'refined', 'colmap')

def read(path):
    return json.loads(path.read_text())

def write(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')

def frames(branch):
    data = branch / 'data'
    result = {}
    for split in ('train', 'test'):
        manifest = read(data / f'transforms_{split}.json')
        for index, frame in enumerate(manifest['frames']):
            source = (data / frame['file_path']).resolve(strict=True)
            name = Path(frame['file_path']).stem
            if name in result:
                raise ValueError(f'Duplicate frame {name}')
            w, h = frame['w'], frame['h']
            if any(abs(float(frame.get(key, manifest.get(key, 0)))) > 1e-12
                   for key in ('k1','k2','k3','k4','p1','p2')):
                raise ValueError(f'Non-pinhole camera for {name}')
            fx = w / (2 * math.tan(frame['camera_angle_x'] / 2))
            fy = h / (2 * math.tan(frame['camera_angle_y'] / 2))
            result[name] = dict(id=name, source=str(source), width=w, height=h,
                                intrinsics=[fx, fy, w * frame['cx_p'], h * frame['cy_p']],
                                pose=frame['transform_matrix'], distortion=[0]*6,
                                training_index=index if split == 'train' else None)
    return result

def image_key(frame):
    return (frame['width'], frame['height'], frame['training_index'] is not None,
            hashlib.sha256(Path(frame['source']).read_bytes()).hexdigest())

