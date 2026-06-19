<h1 align="center">SVGBuilder</h1>

<p align="center">
    <a href="https://ojs.aaai.org/index.php/AAAI/article/view/32236"><img src="https://img.shields.io/badge/AAAI_2025-Paper-4285F4?style=for-the-badge&logoColor=white" style="border-radius: 10px;"></a>
    &nbsp;&nbsp;
    <a href="https://arxiv.org/abs/2412.10488"><img src="https://img.shields.io/badge/Arxiv-2412.10488-A52C25?style=for-the-badge&logo=arxiv&logoColor=white" style="border-radius: 10px;"></a>
    &nbsp;&nbsp;
    <a href="https://svgbuilder.github.io"><img src="https://img.shields.io/badge/Website-Project-2962FF?style=for-the-badge&logoColor=white" style="border-radius: 10px;"></a>
</p>

<p align="center">
    <img src="https://img.shields.io/badge/Task-SVG_Generation-6d4aff?style=for-the-badge&logo=task&logoColor=white" style="border-radius: 10px;">
    &nbsp;&nbsp;
    <a href="https://opensource.org/license/MIT"><img src="https://img.shields.io/badge/License-MIT-009CAB?style=for-the-badge&logo=book&logoColor=white" style="border-radius: 10px;"></a>
</p>

## 📝 Introduction

This is the repository for the paper [SVGBuilder: Component-Based Colored SVG Generation with Text-Guided Autoregressive Transformers](https://ojs.aaai.org/index.php/AAAI/article/view/32236), accepted by **AAAI 2025**.

![Model](assets/model.jpg)

**SVGBuilder** is a component-based autoregressive framework for efficient text-to-SVG generation, leveraging modular graphic construction to produce high-quality colored vector graphics with dramatically reduced computational cost and up to 604× faster generation than traditional optimization-based methods.

## ⚙️ Installation

We use [uv](https://docs.astral.sh/uv/) for extremely fast Python package management. 

**1. Install `uv` (if you haven't already):**

Please refer to the official uv documentation for installation instructions.

**2. Clone the repository:**

```bash
git clone https://github.com/amcghm/SVGBuilder.git
cd SVGBuilder
```

**3. Install dependencies:**

```bash
uv sync
```

**4. Download Pre-trained Models:**

Download `hpc.pt` from [align_sd](https://github.com/tgxs002/align_sd) and place it in the `./hpc` directory:

```bash
# Place the downloaded hpc.pt here:
./hpc/hpc.pt
```

## 📥 Dataset

Our model is trained and evaluated on the **ColorSVG-100K** dataset.

You can access the [ColorSVG-100K GitHub repository](https://github.com/amcghm/ColorSVG-100K) and download it from [GitHub Releases](https://github.com/amcghm/ColorSVG-100K/releases).

After downloading, please unzip the dataset and place it in the `./data` directory. The final directory structure should look like this:

```bash
data/ColorSVG-100K/
```

## 🛠️ Configuration

You can modify the training and dataset configurations (such as model paths, batch size, learning rate, etc.) by adjusting the `config` dictionary at the beginning of the `train.py` file.

## 🚀 Quick Start

Once everything is installed and configured, you can start the data processing and training pipeline. **Note that a GPU is required for these steps.**

**1. Preprocess the data:**
```bash
uv run preprocess.py
```

**2. Build similarity triplets:**
```bash
uv run build_sim_triplets.py
```

**3. Train the model:**
```bash
uv run train.py
```

## 📚 Citation

If you find our work helpful in your research, please cite our paper:

```bibtex
@inproceedings{chen2025svgbuilder,
  title     = {SVGBuilder: Component-Based Colored SVG Generation with Text-Guided Autoregressive Transformers},
  author    = {Chen, Zehao and Pan, Rong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {39},
  number    = {3},
  pages     = {2358--2366},
  year      = {2025}
}
```

## ⚖️ License

<a href="https://opensource.org/license/MIT"><img src="https://img.shields.io/badge/License-MIT-009CAB?style=for-the-badge&logo=book&logoColor=white" style="border-radius: 10px;"></a>

This project is licensed under the [MIT License](https://opensource.org/license/MIT).