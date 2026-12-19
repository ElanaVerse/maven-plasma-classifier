# MAVEN Plasma-Region Classifier

This repository provides Python code for classifying MAVEN SWIA ion spectra into
three plasma regions:

```text
0 = SW
1 = MSH
2 = MSP
```

It includes clean PyTorch model definitions and a pretrained CNN checkpoint for
direct inference.

## Installation

```bash
conda env create -f environment.yml
conda activate maven-plasma-classifier
pip install -e .
```

## Run the Demo

```bash
python scripts/run_demo.py
```

This uses the included example file:

```text
examples/input/20200809_demo.mat
```

and writes results to:

```text
examples/output/
```

The main demo figure is:

```text
examples/output/20200809_cnn2d_classification.png
```

## Classify Your Own File

```bash
python scripts/classify_mat.py \
  --input /path/to/YYYYMMDD.mat \
  --checkpoint checkpoints/cnn2d.pt \
  --arch cnn2d \
  --output-dir outputs/YYYYMMDD
```

To use a GPU, add:

```bash
--device cuda
```

The input `.mat` file should contain ion spectra with 48 energy channels. A
`time` variable is recommended.

## Outputs

Each run saves prediction files, a classification figure, a short summary, and
region time lists.

The prediction files contain sample IDs, center times, class probabilities, and
predicted classes.

## Models

Available model names:

```text
mlp
cnn2d
mlp_window50
```

The included pretrained checkpoint is for `cnn2d`.
