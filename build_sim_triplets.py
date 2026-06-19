"""
Step 2: Compute Similarity Triplets

This script pre-computes the Jaccard similarity matrix between all SVG paths in the
training set. The resulting triplets are saved to disk and are required by the main
training script to merge visually similar paths.
"""

import os
import numpy as np
import torch
from tqdm.auto import tqdm
from loguru import logger

from utils.common import svg_to_img, path_to_svg
from utils.dataset_processor import SVGDatasetProcessor


os.environ['CUDA_VISIBLE_DEVICES'] = '0'

data_dir = "data/ColorSVG-100K/preprocessed"
similarity_threshold = 0.92
sim_batch_size = 1000

logger.info(f"Loading dataset to build path mappings...")
processor_ds = SVGDatasetProcessor(f"{data_dir}/train.json", "train")
path2id = processor_ds.path2id

output_npy = f"{data_dir}/sim_triplets.npy"
output_pt = f"{data_dir}/path_imgs.pt"

if os.path.exists(output_npy):
    logger.info(f"{output_npy} already exists. Skipping computation.")
    exit(0)

if os.path.exists(output_pt):
    logger.info(f"Loading precomputed path images from {output_pt}...")
    path_imgs = torch.load(output_pt)
else:
    logger.info("Converting paths to images. This may take a while...")
    # Convert all paths to images
    path_imgs = [
        torch.tensor(
            svg_to_img(path_to_svg(d), convert_to_gray=True, return_np=True), 
            dtype=torch.bool
        ) for d in tqdm(path2id.keys())
    ]
    # Convert to torch tensor
    path_imgs = torch.stack(path_imgs, dim=0)
    torch.save(path_imgs, output_pt)

path_imgs = path_imgs.cuda()

sim_triplets = []
logger.info("Computing Jaccard similarities...")
for i in tqdm(range(len(path_imgs))):
    # Insert a dimension at the 0th dimension
    expanded_tensor = path_imgs[i].unsqueeze(0)
    similarity_list = []
    for j in range(0, len(path_imgs), sim_batch_size):
        batch_end = min(j + sim_batch_size, len(path_imgs))
        path_imgs_batch = path_imgs[j:batch_end]

        intersection = (expanded_tensor & path_imgs_batch).sum(dim=(-2, -1))
        union = (expanded_tensor | path_imgs_batch).sum(dim=(-2, -1))

        similarity = (intersection / union)
        similarity[similarity.isinf()] = 0

        similarity_list.append(similarity)
    
    similarity_line = torch.cat(similarity_list)

    j_indices = torch.where(similarity_line >= similarity_threshold)[0]
    sim_triplets += [(i, j.item(), similarity_line[j].item()) for j in j_indices if i < j.item()]

# Convert triplets to a numpy array
sim_triplets = np.array(sim_triplets)
np.save(output_npy, sim_triplets)
logger.info(f"Successfully saved {len(sim_triplets)} triplets to {output_npy}")
