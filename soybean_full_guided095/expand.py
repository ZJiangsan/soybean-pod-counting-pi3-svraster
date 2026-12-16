import numpy as np
from ownership import assign_votes

def expand(core, tracks, full):
    # At alpha 1.0 every matching full-mask point is eligible, with core precedence.
    lookup = {}
    for row in tracks:
        for item in row['observations']:
            key = item['view'], item['instance_id']
            if key in lookup:
                raise ValueError('Ambiguous mask owner')
            lookup[key] = row['pod_id']
    votes = np.zeros((len(core), len(tracks)), np.uint16)
    for view in range(full.shape[1]):
        for local in np.unique(full[:, view]):
            owner = lookup.get((view, int(local)))
            if owner:
                votes[full[:, view] == local, owner-1] += 1
    result = assign_votes(votes, list(range(1, len(tracks)+1)))[0]
    result[core > 0] = core[core > 0]
    return result


