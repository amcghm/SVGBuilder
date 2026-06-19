"""
SVG Generation Utilities

Contains the core autoregressive generation loop for creating SVGs from
text prompts and intermediate visual features.
"""
import time
import torch
import torch.nn.functional as F

from utils.common import (
    blank_svg, 
    svg_to_img, 
    png_to_jpg_white, 
    top_k_top_p_filtering, 
    generate_svg_from_component_based_token_id
)

@torch.no_grad()
def generate_svg(
    text_input_ids,
    clip_model,
    svg_decoder,
    wte,
    lm_head,
    processor,
    vocab,
    id2token,
    svg_max_length,
    device,
    top_k=0,
    top_p=0.5,
):
    """
    Generates an SVG string autoregressively based on a text prompt.
    """
    start_time = time.time()
    
    encoder_hidden_states = clip_model.text_model(input_ids=text_input_ids)['last_hidden_state']
    past_preds = [vocab['[BOS]']]
    
    # Start with a blank SVG
    pred_svg_str = blank_svg()
    # Generate image features
    img = svg_to_img(pred_svg_str)
    img = png_to_jpg_white(img)
    input_img = processor(images=img, return_tensors="pt")["pixel_values"].to(device)
    features = clip_model.get_image_features(input_img)
    if hasattr(features, 'pooler_output'):
        input_imgs_features = features.pooler_output.unsqueeze(0)
    elif hasattr(features, 'image_embeds'):
        input_imgs_features = features.image_embeds.unsqueeze(0)
    elif isinstance(features, tuple):
        input_imgs_features = features[0].unsqueeze(0)
    else:
        input_imgs_features = features.unsqueeze(0)

    for _ in range(svg_max_length):
        svg_input_ids = torch.tensor(past_preds).unsqueeze(0).to(device)
        
        # Generate inputs_embeds
        inputs_embeds = wte(svg_input_ids) + input_imgs_features

        decoder_hidden_states = svg_decoder(
            inputs_embeds=inputs_embeds, 
            encoder_hidden_states=encoder_hidden_states
        )['last_hidden_state']
        
        lm_logits = lm_head(decoder_hidden_states)

        p_logits = lm_logits[:, -1, :]
        for i in range(p_logits.size(0)):
            logit = p_logits[i]
            filtered_logits = top_k_top_p_filtering(logit, top_k=top_k, top_p=top_p)
            next_token_id = torch.multinomial(F.softmax(filtered_logits, dim=-1), 1).item()

        if next_token_id == vocab['[EOS]']:
            break

        past_preds.append(next_token_id)

        # If 'b' is predicted, then an SVG can be generated
        if id2token[next_token_id].startswith('b'):
            pred_svg_str = generate_svg_from_component_based_token_id(past_preds, id2token)
            # Generate image features
            img = svg_to_img(pred_svg_str)
            img = png_to_jpg_white(img)
            input_img = processor(images=img, return_tensors="pt")["pixel_values"].to(device)
            features = clip_model.get_image_features(input_img)
            if hasattr(features, 'pooler_output'):
                input_img_features = features.pooler_output.unsqueeze(0)
            elif hasattr(features, 'image_embeds'):
                input_img_features = features.image_embeds.unsqueeze(0)
            elif isinstance(features, tuple):
                input_img_features = features[0].unsqueeze(0)
            else:
                input_img_features = features.unsqueeze(0)
            input_imgs_features = torch.cat((input_imgs_features, input_img_features), dim=1)
        # Otherwise, just copy the last one
        else:
            input_imgs_features = torch.cat((input_imgs_features, input_imgs_features[:, -1:, :]), dim=1)
    
    infer_time = time.time() - start_time

    try:
        final_svg_str = generate_svg_from_component_based_token_id(past_preds, id2token)
    except Exception:
        final_svg_str = blank_svg()

    return final_svg_str, infer_time
