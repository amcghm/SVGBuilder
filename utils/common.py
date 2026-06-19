import cairosvg
from PIL import Image
from io import BytesIO
from lxml import etree
import re
import hashlib
import numpy as np
from loguru import logger

import torch
import torch.nn.functional as F

from utils.svglib.svg import SVG


class UnionFind:
    def __init__(self, n):
        self.parent = [i for i in range(n)]
        self.rank = [0] * n

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x, y):
        root_x = self.find(x)
        root_y = self.find(y)
        if root_x == root_y:
            return
        if self.rank[root_x] < self.rank[root_y]:
            self.parent[root_x] = root_y
        elif self.rank[root_x] > self.rank[root_y]:
            self.parent[root_y] = root_x
        else:
            self.parent[root_y] = root_x
            self.rank[root_x] += 1


def hex_to_rgb(hex_color):
    color_name_to_rgb = {
        "silver": [192, 192, 192],
        "gray": [128, 128, 128],
        "black": [0, 0, 0],
        "white": [255, 255, 255],
        "red": [255, 0, 0],
        "green": [0, 128, 0],
        "blue": [0, 0, 255],
    }

    if hex_color in color_name_to_rgb:
        return color_name_to_rgb[hex_color]
    elif hex_color.startswith('url'):
        return [255, 255, 255]
    elif hex_color.startswith('rgb'):
        percent_match = re.match(r'rgb\((\d+\.?\d*)%,(\d+\.?\d*)%,(\d+\.?\d*)%\)', hex_color)
        absolute_match = re.match(r'rgb\((\d+),(\d+),(\d+)\)', hex_color)
        if percent_match:
            r_percent, g_percent, b_percent = map(float, percent_match.groups())
            r = int(round(r_percent * 255 / 100))
            g = int(round(g_percent * 255 / 100))
            b = int(round(b_percent * 255 / 100))
            return [r, g, b]
        elif absolute_match:
            r, g, b = map(int, absolute_match.groups())
            return [r, g, b]

    try:
        hex_color = hex_color.strip().lstrip("#")
        hex_color = hex_color + hex_color if len(hex_color) == 3 else hex_color

        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        return [r, g, b]
    except Exception as e:
        logger.error(f"{e}: {hex_color}")
        raise Exception


def scaled_path_to_normal_path(d: str, offset_x: float = 0, offset_y: float = 0, scale_factor: float = 1,
                               clip=True) -> str:
    # Extract path commands and numeric coordinates.
    commands = re.findall(r"[A-Za-z]", d)
    numbers = re.findall(r'-?\d+\.?\d*', d)

    x = np.array([int(numbers[i]) for i in range(0, len(numbers), 2)])
    y = np.array([int(numbers[i]) for i in range(1, len(numbers), 2)])

    # Restore coordinates to the original position and scale.
    x = (x - 50) / scale_factor + offset_x
    y = (y - 50) / scale_factor + offset_y

    # Clamp to valid canvas bounds.
    if clip:
        x = np.clip(np.round(x).astype(int), 0, 99)
        y = np.clip(np.round(y).astype(int), 0, 99)

    x = x.astype(str)
    y = y.astype(str)

    # Rebuild a normal SVG path `d` string.
    new_d = []
    number_idx = 0
    for command in commands:
        if command in {"M", "L"}:
            new_d += [command, x[number_idx], y[number_idx]]
            number_idx += 1

        elif command == "C":
            new_d += [
                command,
                x[number_idx],
                y[number_idx],
                x[number_idx + 1],
                y[number_idx + 1],
                x[number_idx + 2],
                y[number_idx + 2],
            ]
            number_idx += 3

    new_d = " ".join(new_d)
    return new_d


def path_to_svg(d: str, fill: str = "white"):
    # Convert a single path to an SVG string.
    svg_root = etree.Element(
        "svg",
        width="100",
        height="100",
        viewBox="0 0 100 100",
        fill="none",
        xmlns="http://www.w3.org/2000/svg",
    )
    etree.SubElement(svg_root, "path", d=d, fill=fill)
    svg_str = etree.tostring(svg_root, pretty_print=True).decode("utf-8")
    return svg_str


def paths_to_svg(paths: list[dict]) -> str:
    """
    Convert normalized paths back to an SVG string.

    :param list[dict] paths: Normalized paths.
    :return str: svg_str
    """
    svg_root = etree.Element(
        "svg",
        width="100",
        height="100",
        viewBox="0 0 100 100",
        fill="none",
        xmlns="http://www.w3.org/2000/svg",
    )

    for path in paths:
        if 'fill' in path:
            etree.SubElement(svg_root, "path", d=path['d'], fill=path['fill'])
        else:
            r, g, b = path["rgb_fill"]
            etree.SubElement(svg_root, "path", d=path['d'], fill=f"rgb({r}, {g}, {b})")

    svg_str = etree.tostring(svg_root, pretty_print=True).decode("utf-8")

    return svg_str


def scaled_paths_to_svg(scaled_paths):
    svg_root = etree.Element(
        "svg",
        width="100",
        height="100",
        viewBox="0 0 100 100",
        fill="none",
        xmlns="http://www.w3.org/2000/svg",
    )

    for scaled_path in scaled_paths:
        new_d = scaled_path_to_normal_path(scaled_path["d"], scaled_path["offset_x"], scaled_path["offset_y"],
                                           scaled_path["scale"])
        r, g, b = scaled_path["rgb_fill"]
        etree.SubElement(svg_root, "path", d=new_d, fill=f"rgb({r}, {g}, {b})")

    svg = etree.tostring(svg_root, pretty_print=True).decode("utf-8")
    return svg


def blank_svg():
    """
    Generate a blank SVG.

    :return str: Blank SVG string.
    """
    svg_root = etree.Element(
        "svg",
        width="100",
        height="100",
        viewBox="0 0 100 100",
        fill="none",
        xmlns="http://www.w3.org/2000/svg",
    )

    svg = etree.tostring(svg_root, pretty_print=True).decode("utf-8")

    return svg


def scaled_paths_to_incremental_svgs(scaled_paths: list, add_blank_first: bool = False) -> list[str]:
    """
    Build a list of SVGs by adding scaled paths one by one.

    Arguments:
        scaled_paths -- List of scaled paths.

    Returns:
        A list of SVG strings.
    """

    svg_list = []

    svg_root = etree.Element(
        "svg",
        width="100",
        height="100",
        viewBox="0 0 100 100",
        fill="none",
        xmlns="http://www.w3.org/2000/svg",
    )

    if add_blank_first:
        svg = etree.tostring(svg_root, pretty_print=True).decode("utf-8")
        svg_list.append(svg)

    for scaled_path in scaled_paths:
        new_d = scaled_path_to_normal_path(scaled_path["d"], scaled_path["offset_x"], scaled_path["offset_y"],
                                           scaled_path["scale"])
        r, g, b = scaled_path["rgb_fill"]
        etree.SubElement(svg_root, "path", d=new_d, fill=f"rgb({r}, {g}, {b})")
        svg = etree.tostring(svg_root, pretty_print=True).decode("utf-8")
        svg_list.append(svg)

    return svg_list


def svg_to_img(svg_str: str, convert_to_gray=False, return_np=False):
    # Render SVG to image (optionally grayscale).
    try:
        png_bytes = cairosvg.svg2png(svg_str)
        image = Image.open(BytesIO(png_bytes))
    except Exception as e:
        logger.error(e)
        image = Image.new('RGB', (100, 100), color='white')

    if convert_to_gray:
        image = image.convert("L")

    if return_np:
        return np.array(image)

    return image


def png_to_jpg_white(png_image, return_np=False):
    # Create a white background image.
    white_background = Image.new("RGB", png_image.size, (255, 255, 255))

    # Paste the PNG over the white background.
    try:
        white_background.paste(png_image, mask=png_image.split()[3])
    # Fallback: convert directly to RGB.
    except:
        white_background = png_image.convert('RGB')

    if return_np:
        return np.array(white_background)

    return white_background


def bytes_to_numpy_array(bytes):
    return np.array(Image.open(BytesIO(bytes)))


def top_k_top_p_filtering(logits, top_k=0, top_p=0.0, filter_value=-float("Inf")):
    """Filter a distribution of logits using top-k and/or nucleus (top-p) filtering
    Args:
        logits: logits distribution shape (vocabulary size)
        top_k >0: keep only top k tokens with highest probability (top-k filtering).
        top_p >0.0: keep the top tokens with cumulative probability >= top_p (nucleus filtering).
            Nucleus filtering is described in Holtzman et al. (http://arxiv.org/abs/1904.09751)
    """
    assert logits.dim() == 1  # batch size 1 for now - could be updated for more but the code would be less clear
    top_k = min(top_k, logits.size(-1))  # Safety check
    if top_k > 0:
        # Remove all tokens with a probability less than the last token of the top-k
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = filter_value

    if top_p > 0.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above the threshold
        sorted_indices_to_remove = cumulative_probs > top_p
        # Shift the indices to the right to keep also the first token above the threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        logits[indices_to_remove] = filter_value
    return logits


def generate_svg_from_output(origin_paths: str) -> str:
    origin_paths = origin_paths.split()
    origin_paths = list(filter(lambda x: x != "[PAD]", origin_paths))

    svg_root = etree.Element("svg", width="100", height="100", viewBox="0 0 100 100", fill="none",
                             xmlns="http://www.w3.org/2000/svg")

    token_idx = 0
    d = []

    while token_idx < len(origin_paths):
        if origin_paths[token_idx] == "[BOP]":
            if d:
                if d[-1].isalpha():
                    d.pop(-1)

                # If the first command is not M, prepend M.
                if d[0] != 'M':
                    d.insert(0, 'M')
                etree.SubElement(svg_root, "path", d=" ".join(d), fill="black")
                d.clear()

        elif origin_paths[token_idx].isalpha():
            d.append(origin_paths[token_idx])

        elif origin_paths[token_idx].isdigit():
            num = int(origin_paths[token_idx])
            x, y = num // 100, num % 100
            d.append(str(x))
            d.append(str(y))

        token_idx += 1

    if d:
        # If the first command is not M, prepend M.
        if d[0] != 'M':
            d.insert(0, 'M')
        etree.SubElement(svg_root, "path", d=" ".join(d), fill="black")
        d.clear()

    return etree.tostring(svg_root, pretty_print=True).decode("utf-8")


def generate_svg_from_component_based_token_id(token_ids: list[int], id2token, colorless=False) -> str:
    svg_root = etree.Element(
        "svg",
        width="100",
        height="100",
        viewBox="0 0 100 100",
        fill="none",
        xmlns="http://www.w3.org/2000/svg",
    )

    d = ""
    offset_x, offset_y, scale = 0, 0, 1
    r, g, b = 0, 0, 0

    for token_id in token_ids[1:]:
        token = id2token[token_id]
        if token[0] == "x":
            offset_x = float(token[1:])
        elif token[0] == "y":
            offset_y = float(token[1:])
        elif token[0] == "s":
            scale = float(token[1:])
            # In colorless mode, scale is the final token for one path.
            if colorless:
                new_d = scaled_path_to_normal_path(d, offset_x, offset_y, scale)
                etree.SubElement(svg_root, "path", d=new_d, fill="none", stroke='black')
        elif token[0] == "r":
            r = int(token[1:])
        elif token[0] == "g":
            g = int(token[1:])
        elif token[0] == "b":
            b = int(token[1:])
            # `b` is the final color token; assemble and append the path.
            new_d = scaled_path_to_normal_path(d, offset_x, offset_y, scale)
            etree.SubElement(svg_root, "path", d=new_d, fill=f"rgb({r}, {g}, {b})")
        else:
            d = token

    return etree.tostring(svg_root, pretty_print=True).decode("utf-8")


def get_fill_from_attrib(element: etree._Element) -> str:
    # Check direct `fill` attribute first.
    fill = element.attrib.get("fill", None)

    # Then parse `fill` from inline style if needed.
    style = element.attrib.get("style", None)
    if style and not fill:
        fill_match = re.search(r"fill:([^;]+)", style)
        if fill_match:
            fill = fill_match.group(1)

    return fill


def add_color(svg: SVG, svg_path=None, svg_str=None):
    group_i = 0
    g_fill_stack = []

    if svg_str:
        source = BytesIO(svg_str.encode('utf-8'))
    else:
        source = svg_path

    for event, element in etree.iterparse(source, events=("start", "end")):
        if element.tag.endswith("svg"):
            continue

        elif element.tag.endswith("g"):
            if event == "start":
                # Extract fill from current group.
                fill = get_fill_from_attrib(element)
                g_fill_stack.append(fill)
            else:
                g_fill_stack.pop()

        elif element.tag.endswith("path"):
            if event == "start":
                # Extract fill from current path.
                fill = get_fill_from_attrib(element)
                # If path has no fill, inherit from nearest parent group.
                if not fill:
                    if g_fill_stack:
                        # Find the nearest non-empty fill in the stack.
                        idx = len(g_fill_stack) - 1
                        fill = g_fill_stack[idx]
                        while not fill and idx >= 0:
                            idx -= 1
                            fill = g_fill_stack[idx]

                    fill = "none" if not fill else fill

                svg[group_i].color = fill
                group_i += 1

    return svg


def replace_fill_with_stroke(svg_str):
    """
    Replace all fills with strokes to outline paths instead of filling them.

    :param str svg_str: svg_str
    :return str: Updated SVG string.
    """
    svg_str = svg_str.replace('fill="black"', 'fill="none"')
    root = etree.fromstring(svg_str)
    paths = root.xpath("//*[local-name()='path']")
    for path in paths:
        path.set('stroke', 'black')
    new_svg_str = etree.tostring(root, pretty_print=True).decode('utf-8')

    return new_svg_str


def get_file_hash(file_path):
    """Compute the SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as file:
        buffer = file.read()
        hasher.update(buffer)
    return hasher.hexdigest()


def separate_cmd_and_coord_from_path_and_reduce_dim(d: str, width: int = 100) -> list:
    """
    Split path commands and coordinates into JSON-like records,
    flatten 2D coordinates to 1D, and normalize commands to M, L, and C.

    :param str d: path['d']
    :param int width: Maximum width in pixels, defaults to 100
    :return list: separated_d
    """
    separated_d = []

    command_pattern = re.compile(r"[A-Za-z]")
    number_pattern = re.compile(r"(-?\d+(?:\.\d+)?)")

    commands = command_pattern.findall(d)
    numbers = list(map(int, number_pattern.findall(d)))

    number_idx = 0
    for command in commands:
        if command in {"M", "L"}:
            x = numbers[number_idx]
            y = numbers[number_idx + 1]
            separated_d.append({"command": command, "coordinate": [x * width + y]})
            number_idx += 2

        elif command == "H":
            y = numbers[number_idx]
            separated_d.append({"command": "L", "coordinate": [x * width + y]})
            number_idx += 1

        elif command == "V":
            x = numbers[number_idx]
            separated_d.append({"command": "L", "coordinate": [x * width + y]})
            number_idx += 1

        elif command == "C":
            number1 = numbers[number_idx] * width + numbers[number_idx + 1]
            number2 = numbers[number_idx + 2] * width + numbers[number_idx + 3]
            number3 = numbers[number_idx + 4] * width + numbers[number_idx + 5]
            separated_d.append({"command": command, "coordinate": [number1, number2, number3]})
            number_idx += 6

    return separated_d


def replace_circle_with_path(svg_str):
    """
    Some source SVGs may contain <circle>, which svglib cannot parse,
    so convert circles to paths manually.

    :param _type_ svg_str: _description_
    :return _type_: _description_
    """
    source = BytesIO(svg_str.encode('utf-8'))
    context = etree.iterparse(source, events=('end',))
    for event, element in context:
        if element.tag.endswith('circle'):
            cx = float(element.attrib.get('cx'))
            cy = float(element.attrib.get('cy'))
            r = float(element.attrib.get('r'))

            path_d_template = 'M99 50 C99 77 77 99 50 99 C22 99 0 77 0 50 C0 22 22 0 50 0 C77 0 99 22 99 50 Z'
            # The template radius is 50, so scale to match the target radius.
            scale_factor = 50 / r
            new_path_d = scaled_path_to_normal_path(path_d_template, cx, cy, scale_factor, clip=False)

            new_element = etree.Element(element.tag.replace('circle', 'path'))
            new_element.attrib['d'] = new_path_d
            new_element.attrib['fill'] = element.attrib.get('fill')

            # Replace the original circle element with the new path element.
            element.getparent().replace(element, new_element)
            element.clear()

    new_svg_str = etree.tostring(context.root, pretty_print=True).decode("utf-8")
    return new_svg_str
