import numpy as np
import itertools
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from fragment_merge import pair_evidence

def cleanup(xyz, labels, poses, voxel, assignment):
    rgb = np.zeros_like(xyz)
    ids = np.unique(assignment[assignment>0])
    indices = {k: np.flatnonzero(assignment == k) for k in ids}
    candidates = []
    for a, b in itertools.combinations(ids, 2):
        e = pair_evidence(xyz, indices[a], indices[b], labels, poses, voxel)
        if e and e['accepted']:
            candidates.append((len(e['same_mask_views']), a, b))
    result = assignment.copy()
    merges, used = [], set()
    for n, a, b in sorted(candidates, key=lambda row: (-row[0], row[1], row[2])):
        if a in used or b in used:
            continue
        result[indices[b]] = a
        rgb[indices[b]] = rgb[indices[a][0]]
        used.update((a,b))
        merges.append(dict(source=int(b), target=int(a), shared_views=n))
    cleaned, nearby = original_proximity(xyz, result.copy(), voxel, rgb)
    return cleaned, merges, nearby


def original_proximity(xyz, result, voxel, rgb):
    assigned = result > 0
    keys, sizes = np.unique(result[assigned], return_counts=True)
    small = np.quantile(sizes, .25) if len(sizes) else 0
    index = {k: np.flatnonzero(result == k) for k in keys}
    trees = {k: cKDTree(xyz[index[k]]) for k in keys if len(index[k]) > small}
    nearby = []
    for a in keys[sizes <= small]:
        ix = index[a]
        options = []
        for b, tree in trees.items():
            if len(index[b]) < 2 * len(ix):
                continue
            d = tree.query(xyz[ix])[0]
            median, nearest = float(np.median(d)), float(d.min())
            if median <= 10 * voxel and nearest <= 5 * voxel:
                options.append((median, nearest, b))
        if options:
            median, nearest, b = min(options)
            result[ix] = b
            rgb[ix] = rgb[index[b][0]]
            nearby.append(dict(source=int(a), target=int(b), median_gap=median, minimum_gap=nearest))
    return result, nearby


def denoise(xyz, result, voxel):
    assigned = result > 0
    keep = assigned.copy()
    for a in np.unique(result[assigned]):
        ix = np.flatnonzero(result == a)
        points = xyz[ix]
        tree = cKDTree(points)
        graph = tree.sparse_distance_matrix(tree, 4 * voxel, output_type='coo_matrix')
        _, groups = connected_components(graph, directed=False)
        counts = np.bincount(groups)
        core = counts.argmax()
        core_tree = cKDTree(points[groups == core])
        for g, count in enumerate(counts):
            if g == core or count > 40 or count > .15 * len(ix):
                continue
            group = groups == g
            if core_tree.query(points[group])[0].min() >= 7 * voxel:
                keep[ix[group]] = False
    return keep
