"""
Evaluation module for SVG Generation Model

Handles the evaluation loop, including running the generation process,
computing metrics, and saving the results.
"""
import os
import json
import torch
from tqdm.auto import tqdm
from loguru import logger

from utils.generation_utils import generate_svg
from metrics import compute_metrics


def evaluate(
    tokenized_ds,
    mode,
    clip_model,
    svg_decoder,
    wte,
    lm_head,
    clip_processor,
    vocab,
    id2token,
    config,
    device,
    train_ds,
    save_result=False,
    save_generation=False
):
    logger.info(f"Starting evaluation on {mode} set...")
    svg_decoder.eval()
    wte.eval()
    lm_head.eval()

    texts, predictions, labels, times = [], [], [], []

    with torch.no_grad():
        for data in tqdm(tokenized_ds, desc=f"Evaluating on {mode}", total=len(tokenized_ds)):
            text_input_ids = data['text_input_ids'].to(device).unsqueeze(dim=0)
            
            pred_svg_str, infer_time = generate_svg(
                text_input_ids=text_input_ids,
                clip_model=clip_model,
                svg_decoder=svg_decoder,
                wte=wte,
                lm_head=lm_head,
                processor=clip_processor,
                vocab=vocab,
                id2token=id2token,
                svg_max_length=config['svg_max_length'],
                device=device,
                top_k=0,
                top_p=0.5,
            )
            
            texts.append(data['text'])
            labels.append(data['svg_str'])
            predictions.append(pred_svg_str)
            times.append(infer_time)

    metrics = compute_metrics((texts, predictions, labels, times), train_ds)

    if save_result:
        with open(os.path.join(config['output_dir'], f"{mode}_result.json"), 'w', encoding='utf-8') as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

    if save_generation:
        generation = [{'text': t, 'prediction': p, 'label': l, 'time': i} for t, p, l, i in zip(texts, predictions, labels, times)]
        with open(os.path.join(config['output_dir'], f"{mode}_generation.json"), 'w', encoding='utf-8') as f:
            json.dump(generation, f, ensure_ascii=False, indent=2)

    return metrics
