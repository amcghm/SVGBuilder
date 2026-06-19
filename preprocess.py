"""
Step 1: SVG Preprocessing and Captioning Script

This script processes SVG data by normalizing dimensions to 100x100, 
converting floating-point coordinates to integers, and extracting path commands. 
It also uses BLIP-2 to generate image captions for each SVG and saves 
the processed dataset in JSON format.

Outputs format:
[
    {
        "text": "Image caption...",
        "svg": [
            {
                "d": "path data...",
                "fill": "color..."
            }
        ]
    }
]
"""

import os
import json
import shutil
import re
import random
import traceback
from io import BytesIO

import cairosvg
import numpy as np
from PIL import Image
from lxml import etree
from tqdm import tqdm
from transformers import Blip2Processor, Blip2ForConditionalGeneration

from utils.svglib.svg import SVG
from utils.svglib.geom import Bbox, Point
from utils.common import png_to_jpg_white, add_color

# Configuration
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
data_dir = "data/ColorSVG-100K"
output_dir = f"{data_dir}/preprocessed"
model_name = "Salesforce/blip2-opt-2.7b"


def normalize(svg_str: str) -> str:
    """Limits all SVG coordinates to 0-100 and converts floats to integers."""
    pattern = re.compile(r'(-?\d+(?:\.\d+)?)')

    svg_dom = etree.fromstring(svg_str)

    for element in svg_dom.iter():
        tag_match = re.match(r'{.*?}(.*)', element.tag)
        if tag_match:
            tag = tag_match.group(1)
            if tag == 'svg':
                element.set('width', '100')
                element.set('height', '100')
                viewbox_wh = list(map(lambda x: int(float(x)), element.attrib['viewBox'].split(' ')[-2:]))
                scale = 100 / viewbox_wh[0]
                element.set('viewBox', '0 0 100 100')
            elif tag == 'path':
                element.attrib['d'] = pattern.sub(lambda match: str(max(min(int(float(match.group(1)) * scale), 99), 0)), element.attrib['d'])

    return etree.tostring(svg_dom, pretty_print=True).decode('utf-8')


def clarify_path(svg_str: str) -> list | bool:
    """Separates commands and coordinates, standardizing commands to M, L, C, etc."""
    svg_dom = etree.fromstring(svg_str)

    command_pattern = re.compile(r'[A-Za-z]')
    number_pattern = re.compile(r'(-?\d+(?:\.\d+)?)')

    paths = []
    for element in svg_dom.iter():
        tag = re.match(r'{.*?}(.*)', element.tag).group(1)
        if tag == 'path':
            path = dict(element.attrib.items())

            commands = command_pattern.findall(path['d'])
            numbers = number_pattern.findall(path['d'])

            d = []
            number_idx = 0
            for command in commands:
                if command in {'M', 'L'}:
                    x = numbers[number_idx]
                    y = numbers[number_idx + 1]
                    d += [command, x, y]
                    number_idx += 2

                elif command == 'H':
                    y = numbers[number_idx]
                    d += ['L', x, y]
                    number_idx += 1

                elif command == 'V':
                    x = numbers[number_idx]
                    d += ['L', x, y]
                    number_idx += 1

                elif command == 'C':
                    x, y = numbers[number_idx], numbers[number_idx + 1]
                    d += [command, x, y]
                    x, y = numbers[number_idx + 2], numbers[number_idx + 3]
                    d += [x, y]
                    x, y = numbers[number_idx + 4], numbers[number_idx + 5]
                    d += [x, y]
                    number_idx += 6

                elif command == 'A':
                    return False

            path['d'] = ' '.join(d)
            paths.append(path)

    return paths


def augment(svg_path=None, svg_str=None, num_augmented=20):
    """Data augmentation logic for SVGs. Can scale, translate, and simplify."""
    augments = []
    if num_augmented:
        for _ in range(num_augmented):
            if svg_str:
                svg = SVG.from_str(svg_str).to_path().normalize(Bbox(100)).zoom(0.9)
            else:
                svg = SVG.load_svg(svg_path).to_path().normalize(Bbox(100)).zoom(0.9)

            svg = add_color(svg, svg_path, svg_str)

            scale = random.uniform(0.6, 1)

            bbox = svg.bbox().wh.x
            viewbox = svg.viewbox.wh.x
            translate_range = (viewbox - bbox) / 2
            translate_pos = Point(np.random.uniform(-translate_range, translate_range, 2))

            svg.zoom(scale).translate(translate_pos).simplify_heuristic()
            # svg.zoom(scale).translate(translate_pos)
            svg_str = normalize(svg.to_str(fill=True))

            augments.append(svg_str)

    # No data augmentation
    else:
        if svg_str:
            svg = SVG.from_str(svg_str).to_path().normalize(Bbox(100))
        else:
            svg = SVG.load_svg(svg_path).to_path().normalize(Bbox(100))
            
        svg = add_color(svg, svg_path, svg_str)
        # svg.simplify_heuristic()
        svg = svg.filter_empty()
        svg_str = normalize(svg.to_str(fill=True))
        augments.append(svg_str)

    return augments


def get_image_caption(svg_str: str, processor, model) -> str:
    """Generates an image caption using the BLIP-2 model."""
    png_bytes = cairosvg.svg2png(svg_str)
    image = Image.open(BytesIO(png_bytes))
    image = png_to_jpg_white(image)

    text = "a photography of"
    inputs = processor(image, text, return_tensors="pt").to('cuda')

    out = model.generate(**inputs)
    out = processor.decode(out[0], skip_special_tokens=True)

    return ' '.join(out.split())


def main():
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading BLIP-2 model ({model_name})...")
    processor = Blip2Processor.from_pretrained(model_name)
    model = Blip2ForConditionalGeneration.from_pretrained(model_name).cuda()

    train_file = f'{data_dir}/train.json'
    print(f"Loading training data from {train_file}...")
    with open(train_file, encoding='utf-8') as f:
        train_data = json.load(f)

    new_train = []
    last_svg_str = None

    for item in tqdm(train_data, desc="Processing SVGs"):
        try:
            svg_str_list = augment(svg_str=item['svg'], num_augmented=0)
        except Exception:
            traceback.print_exc()
            continue

        for svg_str in svg_str_list:
            img_caption = get_image_caption(svg_str, processor, model)
            paths = clarify_path(svg_str)

            if not paths:
                continue

            new_train.append({
                'text': img_caption,
                'svg': paths
            })
            last_svg_str = svg_str

    train_output = f'{output_dir}/train.json'
    print(f"Saving processed data to {train_output}...")
    with open(train_output, 'w', encoding='utf-8') as f:
        json.dump(new_train, f, ensure_ascii=False, indent=2)

    # Save the attributes of the last parsed SVG for reference
    if last_svg_str:
        svg_dom = etree.fromstring(last_svg_str)
        svg_attrib = dict(svg_dom.getroottree().getroot().attrib.items())
        with open(f'{output_dir}/attrib.json', 'w', encoding='utf-8') as f:
            json.dump(svg_attrib, f, ensure_ascii=False, indent=2)

    print("Copying remaining splits...")
    for split in ['val.json', 'test.json', 'test_small.json']:
        src = f'{data_dir}/{split}'
        dst = f'{output_dir}/{split}'
        if os.path.exists(src):
            shutil.copy(src, dst)

    print("Preprocessing Complete!")


if __name__ == '__main__':
    main()
