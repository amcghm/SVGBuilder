"""
SVG Path Processing Utilities

Contains functions for processing and manipulating SVG path data, such as
merging visually similar paths using a Union-Find algorithm.
"""

import os
import numpy as np
from tqdm.auto import tqdm

from utils.union_find import UnionFind


def merge_similar_paths(path2id: dict, sim_triplets_path: str, similarity_threshold: float) -> tuple[dict, dict]:
    """
    Merges similar SVG paths based on pre-computed similarities using Union-Find.

    Args:
        path2id (dict): A dictionary mapping path strings to integer IDs.
        sim_triplets_path (str): Path to the .npy file containing similarity triplets (id1, id2, similarity).
        similarity_threshold (float): The threshold for merging paths.

    Returns:
        tuple[dict, dict]: A tuple containing the updated path2id mapping and the id2path mapping.
    """

    if not os.path.exists(sim_triplets_path):
        raise FileNotFoundError(f"{sim_triplets_path} not found! Please run build_sim_triplets.py first.")

    sim_triplets = np.load(sim_triplets_path)

    # Sort in descending order based on the third element (similarity)
    sorted_triplets = sim_triplets[np.argsort(-sim_triplets[:, 2])]
    sorted_triplets = [(int(t[0]), int(t[1]), float(t[2])) for t in sorted_triplets]

    sim_pair_map = dict()
    for i, j, val in sorted_triplets:
        sim_pair_map[i, j] = sim_pair_map[j, i] = val

    uf = UnionFind(len(path2id))

    for i, j, val in tqdm(sorted_triplets, desc="Merging similar paths"):
        # Find the parent nodes corresponding to i and j
        father_i, father_j = uf.find(i), uf.find(j)
        # Check the similarity between the two; if it is greater than or equal to the threshold, merge them
        if sim_pair_map.get((father_i, father_j), 0) >= similarity_threshold:
            uf.union(father_i, father_j)

    id2path = {v: k for k, v in path2id.items()}
    
    parent_map = {i: uf.find(i) for i in range(len(path2id))}
    for k, v in path2id.items():
        path2id[k] = parent_map[v]

    return path2id, id2path
