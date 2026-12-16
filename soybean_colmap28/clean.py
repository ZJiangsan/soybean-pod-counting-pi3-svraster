"""Remove detached reconstruction components using the earlier plant cloud as a seed."""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


def clean(mesh_path, rgb_path, seed_path, output):
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    rgb = o3d.io.read_point_cloud(str(rgb_path))
    seed = np.asarray(o3d.io.read_point_cloud(str(seed_path)).points)
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    points = np.asarray(rgb.points)
    triangle_count, point_count = len(faces), len(points)
    if not len(faces) or not len(points) or not rgb.has_colors() or len(seed) < 100:
        raise ValueError('Missing mesh triangles, RGB points, or usable seed cloud')
    if not all(np.isfinite(a).all() for a in (vertices, points, seed)):
        raise ValueError('Nonfinite coordinates')
    seed = seed[np.linspace(0, len(seed)-1, min(len(seed), 250_000), dtype=int)]
    span = np.linalg.norm(np.quantile(seed, .99, axis=0) - np.quantile(seed, .01, axis=0))
    if span <= 0:
        raise ValueError('Degenerate reference cloud')
    labels, counts, _ = mesh.cluster_connected_triangles()
    labels, counts = np.asarray(labels), np.asarray(counts)
    # Count support at one representative vertex per triangle.
    representative = vertices[faces[:, 0]]
    near = cKDTree(seed).query(representative, workers=4)[0] <= .02 * span
    votes = np.bincount(labels[near], minlength=len(counts))
    anchored = (votes >= 12) & (votes >= .02 * counts)
    if not anchored.any():
        raise ValueError('No seeded mesh component; check that both exports share coordinates')
    # Preserve nearby detached plant fragments without propagating through chains of noise.
    connected = anchored[labels]
    anchor_vertices = vertices[np.unique(faces[connected])]
    floating = np.flatnonzero(~connected)
    keep = anchored.copy()
    if len(floating):
        distance = cKDTree(anchor_vertices).query(representative[floating], workers=4)[0]
        keep[labels[floating[distance <= .035 * span]]] = True
    keep_faces = keep[labels]

    # Assign each RGB sample to its closest original triangle before removing components.
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    selected = []
    for start in range(0, len(points), 150_000):
        batch = o3d.core.Tensor(points[start:start+150_000].astype(np.float32))
        nearest = scene.compute_closest_points(batch, nthreads=4)['primitive_ids'].numpy()
        if np.any(nearest >= len(faces)):
            raise ValueError('Failed to assign RGB samples to mesh triangles')
        selected.append(np.flatnonzero(keep_faces[nearest])+start)
    indices = np.concatenate(selected)
    if len(indices) == 0:
        raise ValueError('No RGB samples on retained components')
    rgb = rgb.select_by_index(indices)
    mesh.remove_triangles_by_mask(~keep_faces)
    mesh.remove_unreferenced_vertices()
    name = mesh_path.name.removesuffix('__surface.ply')
    for folder, filename, writer, geometry in (
        ('surfaces', mesh_path.name, o3d.io.write_triangle_mesh, mesh),
        ('rgb_point_clouds', rgb_path.name, o3d.io.write_point_cloud, rgb),
    ):
        path = output / folder / filename
        temporary = path.with_name(path.stem + '.partial.ply')
        if not writer(str(temporary), geometry):
            raise OSError(f'Failed to write {temporary}')
        temporary.replace(path)
    print(json.dumps(dict(recording=name, mesh_components=len(counts),
                          retained_components=int(keep.sum()), triangles_before=triangle_count,
                          triangles_after=int(keep_faces.sum()), rgb_before=point_count,
                          rgb_after=len(indices)), sort_keys=True))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('mesh', 'rgb', 'seed', 'output'):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    clean(a.mesh, a.rgb, a.seed, a.output)
