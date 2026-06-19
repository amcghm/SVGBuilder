"""
Dataset Utilities for SVG Generation

Contains the dataset processing logic, which manages SVG normalization, extraction
of path tokens, offsets, scales, and fill colors. Maintains the mapping states 
across datasets.
"""

import re
import json
from lxml import etree
from collections import defaultdict
from tqdm.auto import tqdm
from datasets import Dataset
from loguru import logger

from utils.common import hex_to_rgb


class SVGDatasetProcessor:
    def __init__(self, path, mode):
        self.path2id = dict()
        self.path_with_text = defaultdict(list)

        # State tracking sets for building vocabulary
        self.offset_x_set = set()
        self.offset_y_set = set()
        self.scale_set = set()
        self.r_set = set()
        self.g_set = set()
        self.b_set = set()

        if mode == 'train':
            self.dataset = self.load_data(path, mode)
        elif mode in {'eval', 'test'}:
            self.dataset = self.load_test_and_eval_data(path, mode)
        else:
            raise ValueError(f"Invalid mode: {mode}")

    def load_data(self, path, mode='train'):
        with open(path) as f:
            origin_data = json.load(f)

        id_counter = len(self.path2id)

        new_data = []
        for item in tqdm(origin_data, desc=f'Loading {mode} dataset'):
            new_item = {'text': item['text'], 'svg': []}
            svg_root = etree.Element('svg', width="100", height="100", viewBox="0 0 100 100", fill="none", xmlns="http://www.w3.org/2000/svg")
            for path in item['svg']:
                # Used to compose svg_str
                etree.SubElement(svg_root, 'path', d=path['d'], fill=path['fill'])
                # Normalize the Path to be centered at (0, 0) and find the offset x, y, and scale
                commands = re.findall(r'[A-Za-z]', path['d'])
                numbers = re.findall(r'\d+', path['d'])

                x = [int(numbers[i]) for i in range(0, len(numbers), 2)]
                y = [int(numbers[i]) for i in range(1, len(numbers), 2)]

                min_x, min_y = min(x), min(y)
                max_x, max_y = max(x), max(y)

                longest_length = max(max_x - min_x, max_y - min_y)

                try:
                    scale = 100 / longest_length
                except Exception:
                    break
                    
                center = [(max_x + min_x) / 2, (max_y + min_y) / 2]

                # Move the path center to (0, 0)
                x = [t - center[0] for t in x]
                y = [t - center[1] for t in y]

                # Scale the path to 100 x 100 until the longest edge touches the 100 x 100 boundary
                scaled_x = [max(min(int(t * scale), 49), -50) for t in x]
                scaled_y = [max(min(int(t * scale), 49), -50) for t in y]

                # Translate the data by (50, 50) to return to the all-positive region
                scaled_x = list(map(lambda val: val + 50, scaled_x))
                scaled_y = list(map(lambda val: val + 50, scaled_y))

                # Assemble into a complete path
                d = []
                number_idx = 0
                for command in commands:
                    if command in {'M', 'L'}:
                        d += [command, scaled_x[number_idx], scaled_y[number_idx]]
                        number_idx += 1
                    elif command == 'C':
                        d += [
                            command, 
                            scaled_x[number_idx], scaled_y[number_idx],
                            scaled_x[number_idx + 1], scaled_y[number_idx + 1],
                            scaled_x[number_idx + 2], scaled_y[number_idx + 2]
                            ]
                        number_idx += 3
                d = ' '.join(map(str, d))

                # Count path
                if mode == 'train':
                    if d not in self.path2id:
                        self.path2id[d] = id_counter
                        id_counter += 1
                    self.path_with_text[d].append(item['text'])

                try:
                    new_item['svg'].append({
                        'd': d,
                        'offset_x': center[0],
                        'offset_y': center[1],
                        'scale': scale,
                        'rgb_fill': hex_to_rgb(path['fill'])
                    })

                    if mode == 'train':
                        self.offset_x_set.add(f"x{center[0]}")
                        self.offset_y_set.add(f"y{center[1]}")
                        self.scale_set.add(f"s{scale}")
                        self.r_set.add(f"r{new_item['svg'][-1]['rgb_fill'][0]}")
                        self.g_set.add(f"g{new_item['svg'][-1]['rgb_fill'][1]}")
                        self.b_set.add(f"b{new_item['svg'][-1]['rgb_fill'][2]}")

                except Exception:
                    break
            else:
                new_item['svg_str'] = etree.tostring(svg_root, pretty_print=True).decode('utf-8')
                new_data.append(new_item)
        
        dataset = Dataset.from_list(new_data)
        dataset = dataset.shuffle(seed=42) if mode == 'train' else dataset
        logger.info(f'Length of {mode} dataset: {len(dataset)}')

        return dataset

    def load_test_and_eval_data(self, path, mode):
        with open(path) as f:
            origin_data = json.load(f)

        new_data = []
        for item in tqdm(origin_data, desc=f'Loading {mode} dataset'):
            new_item = {'text': item['category'], 'svg_str': item['svg']}
            new_data.append(new_item)

        dataset = Dataset.from_list(new_data)

        logger.info(f'Length of {mode} dataset: {len(dataset)}')

        return dataset
