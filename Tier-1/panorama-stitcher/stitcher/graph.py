"""Stretch goal: N-image stitching with automatic ordering.

Every pair of photos is matched, pairs that really overlap become edges of a
graph, and from that graph we recover
  * which photos belong to the panorama (the largest connected component),
  * a reference photo near the middle (so errors do not pile up on one side),
  * the chain of homographies from every photo to the reference,
  * the left-to-right order - no matter in which order the files were given.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import Config
from .features import Features, match
from .homography import find_homography


@dataclass
class Edge:
    i: int
    j: int                 # i < j
    H: np.ndarray          # maps pixels of image j to pixels of image i
    inliers: int
    matches: int
    ia: np.ndarray         # matched keypoint indices (all matches that passed the ratio test)
    ib: np.ndarray
    mask: np.ndarray       # RANSAC inlier flag per match

    @property
    def inlier_ratio(self) -> float:
        return self.inliers / max(self.matches, 1)


THRESH_BASE_DIM = 1280     # Config.ransac_thresh is meant for photos up to this size


def scaled_thresh(fi: Features, fj: Features, cfg: Config) -> float:
    """RANSAC threshold in pixels of these photos: the same angle of view spans more pixels in larger ones."""
    return cfg.ransac_thresh * max(1.0, max(*fi.size, *fj.size) / THRESH_BASE_DIM)


def match_pair(fi: Features, fj: Features, cfg: Config):
    """Return an Edge-like tuple (H, inliers, n_matches, ia, ib, mask) for photos i, j."""
    ia, ib = match(fi, fj, cfg)
    if len(ia) < 4:
        return None, 0, len(ia), ia, ib, np.zeros(len(ia), bool)
    cfg = replace(cfg, ransac_thresh=scaled_thresh(fi, fj, cfg))
    H, mask = find_homography(fj.pts[ib], fi.pts[ia], cfg)       # j -> i
    return H, int(mask.sum()), len(ia), ia, ib, mask


def is_valid(inliers: int, matches: int, cfg: Config) -> bool:
    """Brown & Lowe style acceptance test: enough inliers AND clearly more than chance."""
    return inliers >= cfg.min_inliers and inliers > cfg.inlier_base + cfg.inlier_frac * matches


def match_all(feats: Sequence[Features], cfg: Config) -> Tuple[List[Edge], List[Tuple[int, int, int, int]]]:
    """Match all pairs. Returns (valid edges, [(i, j, inliers, matches)] for every pair tried)."""
    edges, tried = [], []
    for i, j in combinations(range(len(feats)), 2):
        H, inl, nm, ia, ib, mask = match_pair(feats[i], feats[j], cfg)
        tried.append((i, j, inl, nm))
        if H is not None and is_valid(inl, nm, cfg):
            edges.append(Edge(i, j, H, inl, nm, ia, ib, mask))
    return edges, tried


def largest_component(n: int, edges: Sequence[Edge]) -> List[int]:
    adj: Dict[int, List[int]] = {k: [] for k in range(n)}
    for e in edges:
        adj[e.i].append(e.j)
        adj[e.j].append(e.i)
    seen, best = set(), []
    for s in range(n):
        if s in seen:
            continue
        comp, q = [], deque([s])
        seen.add(s)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        if len(comp) > len(best):
            best = comp
    return sorted(best)


def max_spanning_tree(nodes: Sequence[int], edges: Sequence[Edge]) -> List[Edge]:
    """Kruskal on inlier counts: keeps the most reliable links, drops redundant ones."""
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree = []
    for e in sorted((e for e in edges if e.i in parent and e.j in parent), key=lambda e: -e.inliers):
        a, b = find(e.i), find(e.j)
        if a != b:
            parent[a] = b
            tree.append(e)
    return tree


def _tree_adjacency(nodes, tree):
    adj = {n: [] for n in nodes}
    for e in tree:
        adj[e.i].append((e.j, e))
        adj[e.j].append((e.i, e))
    return adj


def choose_reference(nodes: Sequence[int], tree: Sequence[Edge]) -> int:
    """Tree centre: the photo whose farthest neighbour (in hops) is closest.

    Using the centre as reference keeps the chain of homographies short in both
    directions, which minimises accumulated error and perspective stretch.
    """
    adj = _tree_adjacency(nodes, tree)

    def eccentricity(s):
        dist, q = {s: 0}, deque([s])
        while q:
            u = q.popleft()
            for v, _ in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return max(dist.values())

    return min(nodes, key=lambda n: (eccentricity(n), -sum(e.inliers for _, e in adj[n])))


def edge_homography(e: Edge, parent: int, child: int) -> np.ndarray:
    """Homography mapping the child's pixels to the parent's pixels."""
    if e.i == parent and e.j == child:
        return e.H
    if e.j == parent and e.i == child:
        return np.linalg.inv(e.H)
    raise ValueError("edge does not join parent and child")


def traverse(ref: int, nodes: Sequence[int], tree: Sequence[Edge]):
    """BFS from the reference. Returns (H_to_ref, parent, children-order list)."""
    adj = _tree_adjacency(nodes, tree)
    H_ref: Dict[int, np.ndarray] = {ref: np.eye(3)}
    parent: Dict[int, Optional[int]] = {ref: None}
    order, q = [ref], deque([ref])
    while q:
        u = q.popleft()
        for v, e in adj[u]:
            if v not in H_ref:
                Hv = H_ref[u] @ edge_homography(e, u, v)
                H_ref[v] = Hv / Hv[2, 2]
                parent[v] = u
                order.append(v)
                q.append(v)
    return H_ref, parent, order
