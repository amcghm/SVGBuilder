"""
Main Training Script for SVG Generation

This script implements the training loop for an SVG Decoder conditioned on
CLIP features. It uses a GPT-2 model to sequentially decode SVG paths,
offsets, scales, and colors.

Prerequisite:
Run `build_sim_triplets.py` first to generate the similarity triplets matrix
(`sim_triplets.npy`), which is used to merge visually similar paths.
"""

import os
import json
from loguru import logger
from tqdm.auto import tqdm
import wandb

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from transformers import AutoProcessor, CLIPModel, get_scheduler

from datasets import load_from_disk

# Local imports
from utils.common import *
from utils.dataset_processor import SVGDatasetProcessor
from utils.path_utils import merge_similar_paths
from model import build_svg_decoder
from data_processing import build_vocab, DataProcessor
from evaluation import evaluate

# --- Configuration ---
config = {
    'clip_model_name': 'openai/clip-vit-base-patch16',
    'num_train_epochs': 10,
    'batch_size': 12,
    'learning_rate': 6e-4,
    'weight_decay': 0.01,
    'd_model': 512,
    'output_dir': 'output',
    'data_dir': 'data/ColorSVG-100K/preprocessed',
    'text_max_length': 30,
    'svg_max_length': 512,
    'num_proc': 16,
    'metric_for_best_model': 'fid',
    'similarity_threshold': 0.92,
}
config['component_max_length'] = config['svg_max_length'] // 7 + 1
config['lower_is_better'] = True if config['metric_for_best_model'] in {'fid'} else False

def main():
    # --- Setup ---
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    os.environ['WANDB_MODE'] = 'offline'

    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    os.makedirs(config['output_dir'], exist_ok=True)
    logger.add(os.path.join(config['output_dir'], "file_{time}.log"))
    wandb.init(project='SVGBuilder', config=config)

    # --- Load Models and Processors ---
    logger.info("Loading CLIP model and processor...")
    clip_processor = AutoProcessor.from_pretrained(config['clip_model_name'])
    text_tokenizer = clip_processor.tokenizer
    clip_model = CLIPModel.from_pretrained(config['clip_model_name']).to(device)
    clip_model.eval()

    # --- Load and Preprocess Data ---
    logger.info("Loading and preprocessing datasets...")
    train_ds = SVGDatasetProcessor(f"{config['data_dir']}/train.json", "train")
    eval_ds = SVGDatasetProcessor(f"{config['data_dir']}/val.json", "eval")
    test_ds = SVGDatasetProcessor(f"{config['data_dir']}/test.json", "test")

    # Merge similar paths
    train_ds.path2id, id2path = merge_similar_paths(
        train_ds.path2id,
        f"{config['data_dir']}/sim_triplets.npy",
        config['similarity_threshold']
    )


    def replace_path(example):
        for path in example['svg']:
            path['d'] = id2path[train_ds.path2id[path['d']]]
        return example

    # Replace the original paths with the merged paths
    train_ds.dataset = train_ds.dataset.map(replace_path, num_proc=config['num_proc'])

    # --- Build Vocab and Tokenize ---
    logger.info("Building vocabulary and tokenizing data...")
    vocab, id2token = build_vocab(train_ds)
    with open(f"{config['output_dir']}/vocab.json", 'w') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    data_proc = DataProcessor(vocab, text_tokenizer, clip_model, clip_processor, config)

    # Preprocess train_ds to add incremental image features (cached)
    with_feats_path = f"{config['data_dir']}/with_feats"
    if os.path.exists(with_feats_path):
        logger.info(f"Loading preprocessed training data from {with_feats_path}")
        train_ds_with_feats = load_from_disk(with_feats_path)
    else:
        logger.info("Preprocessing training data to add incremental image features...")
        train_ds_with_feats = train_ds.dataset.map(data_proc.add_incremental_svg_imgs)
        train_ds_with_feats.save_to_disk(with_feats_path)

    train_tokenized_ds = train_ds_with_feats.map(data_proc.tokenize_train, remove_columns=train_ds_with_feats.column_names)
    test_tokenized_ds = test_ds.dataset.map(data_proc.tokenize_test_and_eval, remove_columns=test_ds.dataset.column_names)
    eval_tokenized_ds = eval_ds.dataset.map(data_proc.tokenize_test_and_eval, remove_columns=eval_ds.dataset.column_names)

    train_tokenized_ds.set_format("torch")
    test_tokenized_ds.set_format("torch")
    eval_tokenized_ds.set_format("torch")

    train_dataloader = DataLoader(train_tokenized_ds, batch_size=config['batch_size'], num_workers=6)

    # --- Build Model ---
    logger.info("Building SVG decoder model...")
    svg_decoder, wte, lm_head = build_svg_decoder(
        vocab_size=len(vocab),
        d_model=config['d_model'],
        n_head=8,
        bos_token_id=vocab['[BOS]'],
        eos_token_id=vocab['[EOS]']
    )
    svg_decoder.to(device)
    wte.to(device)
    lm_head.to(device)

    # --- Training Setup ---
    # Freeze the parameters of the CLIP model
    for param in clip_model.parameters():
        param.requires_grad = False

    params = list(svg_decoder.parameters()) + list(wte.parameters()) + list(lm_head.parameters())

    optimizer = torch.optim.Adam(params, lr=config['learning_rate'], weight_decay=config['weight_decay'])
    num_training_steps = config['num_train_epochs'] * len(train_dataloader)
    lr_scheduler = get_scheduler(
        name="linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps
    )

    # --- Training Loop ---
    logger.info("Starting training...")
    best_metric = None

    for epoch in range(config['num_train_epochs']):
        svg_decoder.train()
        wte.train()
        lm_head.train()
        for i, batch in tqdm(enumerate(train_dataloader), total=len(train_dataloader)):
            text_input_ids = batch['text_input_ids'].to(device)
            text_attention_mask = batch['text_attention_mask'].to(device)

            svg_input_ids = batch['svg_input_ids'].to(device)
            svg_attention_mask = batch['svg_attention_mask'].to(device)

            imgs_features = batch['imgs_features'].to(device)

            labels = batch['label'].to(device)

            with torch.no_grad():
                encoder_hidden_states = clip_model.text_model(
                    input_ids=text_input_ids,
                    attention_mask=text_attention_mask,
                )['last_hidden_state'] # [batch_size, text_max_length, d_model]

            # Concatenate inputs_embeds and input_imgs_features [batch_size, svg_max_length, d_model * 2]
            inputs_embeds = wte(svg_input_ids)
            input_imgs_features = torch.repeat_interleave(imgs_features, repeats=7, dim=1)
            input_imgs_features = input_imgs_features[:, :config['svg_max_length'], :]
            
            # If concatenating, the dimension of cross attention also needs to be increased to 512. Now trying to use addition directly, reducing the dimension to 512
            # inputs_embeds = torch.cat((inputs_embeds, input_imgs_features), dim=-1)
            inputs_embeds = inputs_embeds + input_imgs_features

            # Get the hidden states through decoder
            decoder_hidden_states = svg_decoder(
                inputs_embeds=inputs_embeds, attention_mask=svg_attention_mask,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=text_attention_mask)['last_hidden_state']

            lm_logits = lm_head(decoder_hidden_states)

            loss = F.cross_entropy(lm_logits.view(-1, lm_logits.size(-1)), labels.view(-1), ignore_index=vocab['[PAD]'])

            wandb.log({'loss': loss.item()})

            loss.backward()

            if i % 100 == 0:
                logger.info(f'epoch: {epoch}\tbatch:{i:03}\tloss:{loss}')
            
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()


        metrics = evaluate(
            eval_tokenized_ds.select(range(100)), 
            'eval', 
            clip_model, 
            svg_decoder, 
            wte, 
            lm_head, 
            clip_processor, 
            vocab, 
            id2token, 
            config, 
            device, 
            train_ds.dataset, 
            save_result=True, 
            save_generation=True
        )
        wandb.log({f'val/{k}': v for k, v in metrics.items()})
        logger.info(f"Epoch: {epoch}\nEval:\n{json.dumps(metrics, indent=2)}")

        current_metric = metrics[config['metric_for_best_model']]
        if not best_metric:
            best_metric = current_metric
            logger.info(f"New best model found with {config['metric_for_best_model']}: {best_metric}. Saving model.")
            torch.save(svg_decoder.state_dict(), f"{config['output_dir']}/svg_decoder.pth")
            torch.save(wte.state_dict(), f"{config['output_dir']}/wte.pth")
            torch.save(lm_head.state_dict(), f"{config['output_dir']}/lm_head.pth")
        else:
            is_better = (current_metric < best_metric) if config['lower_is_better'] else (current_metric > best_metric)
            if is_better:
                best_metric = current_metric
                logger.info(f"New best model found with {config['metric_for_best_model']}: {best_metric}. Saving model.")
                torch.save(svg_decoder.state_dict(), f"{config['output_dir']}/svg_decoder.pth")
                torch.save(wte.state_dict(), f"{config['output_dir']}/wte.pth")
                torch.save(lm_head.state_dict(), f"{config['output_dir']}/lm_head.pth")

    # --- Final Evaluation ---
    logger.info("Loading best model for final testing...")
    svg_decoder.load_state_dict(torch.load(f"{config['output_dir']}/svg_decoder.pth"))
    wte.load_state_dict(torch.load(f"{config['output_dir']}/wte.pth"))
    lm_head.load_state_dict(torch.load(f"{config['output_dir']}/lm_head.pth"))

    metrics = evaluate(
        test_tokenized_ds, 
        'test', 
        clip_model, 
        svg_decoder, 
        wte, 
        lm_head, 
        clip_processor, 
        vocab, 
        id2token, 
        config, 
        device, 
        train_ds.dataset, 
        save_result=True, 
        save_generation=True
    )
    wandb.log({f'test/{k}': v for k, v in metrics.items()})
    logger.info(f"Test:\n{json.dumps(metrics, indent=2)}")

if __name__ == '__main__':
    main()
