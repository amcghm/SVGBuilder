import numpy as np
from scipy import linalg
from collections import defaultdict
from tqdm.auto import tqdm
from loguru import logger

import torch
import torch.nn.functional as F

import clip

from transformers import CLIPProcessor, CLIPModel

from utils.common import *


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Numpy implementation of the Frechet Distance.
    The Frechet distance between two multivariate Gaussians X_1 ~ N(mu_1, C_1)
    and X_2 ~ N(mu_2, C_2) is
            d^2 = ||mu_1 - mu_2||^2 + Tr(C_1 + C_2 - 2*sqrt(C_1*C_2)).

    Stable version by Dougal J. Sutherland.

    Params:
    -- mu1   : Numpy array containing the activations of a layer of the
               inception net (like returned by the function 'get_predictions')
               for generated samples.
    -- mu2   : The sample mean over activations, precalculated on an
               representive data set.
    -- sigma1: The covariance matrix over activations for generated samples.
    -- sigma2: The covariance matrix over activations, precalculated on an
               representive data set.

    Returns:
    --   : The Frechet Distance.
    """

    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)

    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    assert mu1.shape == mu2.shape, "Training and test mean vectors have different lengths"
    assert sigma1.shape == sigma2.shape, "Training and test covariances have different dimensions"

    diff = mu1 - mu2

    # Product might be almost singular
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        msg = ("fid calculation produces singular product; " "adding %s to diagonal of cov estimates") % eps
        print(msg)
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    # Numerical error might give slight imaginary component
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError("Imaginary component {}".format(m))
        covmean = covmean.real

    tr_covmean = np.trace(covmean)

    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean


def calculate_activation_statistics(features):
    if isinstance(features, list):
        features = np.vstack(features)

    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)

    return mu, sigma


def fid(pred_image_features, label_image_features):
    # calculate_activation_statistics
    mu1, sigma1 = calculate_activation_statistics(pred_image_features)
    mu2, sigma2 = calculate_activation_statistics(label_image_features)

    # FID
    fid_value = calculate_frechet_distance(mu1, sigma1, mu2, sigma2)

    return fid_value


def clip_score(text_features, pred_image_features, label_image_features):
    if isinstance(text_features, np.ndarray):
        text_features = torch.tensor(text_features)
    if isinstance(pred_image_features, np.ndarray):
        pred_image_features = torch.tensor(pred_image_features)
    if isinstance(label_image_features, np.ndarray):
        label_image_features = torch.tensor(label_image_features)

    clip_score_t = F.cosine_similarity(text_features, pred_image_features).mean().item()
    clip_score_i = F.cosine_similarity(pred_image_features, label_image_features).mean().item()

    return clip_score_t, clip_score_i


def novelty(train_svg_str_ls: list[str], pred_svg_str_ls: list[str]) -> float:
    """
    https://arxiv.org/abs/2207.04632
    Calculate Novelty: the "Novel" score is the percentage of generated data
    that does not appear in the training set

    :param list[str] train_svg_str_ls: List of all svg_str items in the training set
    :param list[str] pred_svg_str_ls: List of all predicted/generated svg_str items
    :return float: novelty
    """
    train_svg_str_set = set(train_svg_str_ls)
    cnt = sum(1 for pred_svg_str in pred_svg_str_ls if pred_svg_str not in train_svg_str_set)

    return cnt / len(pred_svg_str_ls)


def uniqueness(pred_svg_str_ls: list[str]) -> float:
    """
    https://arxiv.org/abs/2207.04632
    Calculate Uniqueness: the "Unique" score is the percentage of data
    that only appears once in the generated samples

    :param list[str] pred_svg_str_ls: List of all predicted/generated svg_str items
    :return float: uniqueness
    """
    counter = defaultdict(int)
    for pred_svg_str in pred_svg_str_ls:
        counter[pred_svg_str] += 1

    cnt = sum(1 for count in counter.values() if count == 1)

    return cnt / len(pred_svg_str_ls)


def compute_metrics(eval_preds, train_ds):
    logger.info('Computing metrics...')
    clip_model_name = "openai/clip-vit-base-patch16"

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    logger.info('Loading CLIP for computing metrics...')
    torch.cuda.empty_cache()
    clip_processor = CLIPProcessor.from_pretrained(clip_model_name)
    clip_model = CLIPModel.from_pretrained(clip_model_name).to(device)
    logger.info('CLIP loaded')

    texts, predictions, labels, times = eval_preds
    metrics = dict()

    text_features = []
    pred_image_features = []
    label_image_features = []

    clip_model.eval()
    with torch.no_grad():
        for text, pred, label in tqdm(zip(texts, predictions, labels), 'Computing CLIP Score'):
            text_input_ids = clip_processor(text=text, return_tensors="pt")["input_ids"].to(device)
            t_feat = clip_model.get_text_features(text_input_ids)
            if hasattr(t_feat, 'pooler_output'):
                t_feat = t_feat.pooler_output
            elif hasattr(t_feat, 'text_embeds'):
                t_feat = t_feat.text_embeds
            elif isinstance(t_feat, tuple):
                t_feat = t_feat[0]
            text_feature = t_feat.view(-1).cpu().numpy()

            pred_image = svg_to_img(pred)
            label_image = svg_to_img(label)

            pred_image = png_to_jpg_white(pred_image)
            label_image = png_to_jpg_white(label_image)

            pred_image_input = clip_processor(images=pred_image, return_tensors="pt")["pixel_values"].to(device)
            label_image_input = clip_processor(images=label_image, return_tensors="pt")["pixel_values"].to(device)

            p_feat = clip_model.get_image_features(pred_image_input)
            if hasattr(p_feat, 'pooler_output'):
                p_feat = p_feat.pooler_output
            elif hasattr(p_feat, 'image_embeds'):
                p_feat = p_feat.image_embeds
            elif isinstance(p_feat, tuple):
                p_feat = p_feat[0]
            pred_image_feature = p_feat.view(-1).cpu().numpy()

            l_feat = clip_model.get_image_features(label_image_input)
            if hasattr(l_feat, 'pooler_output'):
                l_feat = l_feat.pooler_output
            elif hasattr(l_feat, 'image_embeds'):
                l_feat = l_feat.image_embeds
            elif isinstance(l_feat, tuple):
                l_feat = l_feat[0]
            label_image_feature = l_feat.view(-1).cpu().numpy()

            text_features.append(text_feature)
            pred_image_features.append(pred_image_feature)
            label_image_features.append(label_image_feature)

    text_features = np.vstack(text_features)
    pred_image_features = np.vstack(pred_image_features)
    label_image_features = np.vstack(label_image_features)

    # FID
    fid_val = fid(pred_image_features, label_image_features)
    metrics["fid"] = round(fid_val, 3)

    # CLIPScore
    clip_score_t, clip_score_i = clip_score(text_features, pred_image_features, label_image_features)
    metrics["clip_score_t"] = round(clip_score_t * 100, 3)
    metrics["clip_score_i"] = round(clip_score_i * 100, 3)

    # Uniqueness
    uniqueness_score = uniqueness(predictions)
    metrics["uniqueness"] = round(uniqueness_score * 100, 3)

    # Novelty
    train_svg_str_ls = [item['svg_str'] for item in train_ds]
    novelty_score = novelty(train_svg_str_ls, predictions)
    metrics["novelty"] = round(novelty_score * 100, 3)

    # Generation Speed per SVG
    generation_speed_per_svg = sum(times) / len(times)
    metrics["generation_speed_per_svg"] = round(generation_speed_per_svg, 3)

    del clip_model
    torch.cuda.empty_cache()

    # HPS
    hps_ls = []
    logger.info('Loading Human Preference Classifier for computing metrics...')
    hpc, preprocess = clip.load("ViT-L/14", device=device)
    params = torch.load("hpc/hpc.pt")['state_dict']
    hpc.load_state_dict(params)
    logger.info('Human Preference Classifier loaded')
    with torch.no_grad():
        for text, pred in tqdm(zip(texts, predictions), 'Computing HPS'):
            text_input_ids = clip.tokenize(text).to(device)
            pred_image = svg_to_img(pred)
            pred_image = png_to_jpg_white(pred_image)
            pred_image = preprocess(pred_image).unsqueeze(0).to(device)

            image_features = hpc.encode_image(pred_image)
            text_features = hpc.encode_text(text_input_ids)

            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            hps = image_features @ text_features.T
            hps_ls.append(hps.item())
    
    hps = sum(hps_ls) / len(hps_ls)
    
    metrics["HPS"] = round(hps * 100, 3)

    return metrics
