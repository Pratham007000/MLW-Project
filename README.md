# Low-Complexity CSI Feedback with Learning to Optimize (Csi-L2O)

A PyTorch implementation of **Csi-L2O**, a lightweight method for compressing and recovering channel state information (CSI) in FDD massive MIMO systems, along with simplified **CsiNet** and **TransNet** baselines.

This is an academic reimplementation of the method proposed in:

> Y. Ma, H. He, S. Song, J. Zhang, and K. B. Letaief, "Low-Complexity CSI Feedback for FDD Massive MIMO Systems via Learning to Optimize," *IEEE Transactions on Wireless Communications*, vol. 24, no. 4, April 2025. [doi:10.1109/TWC.2025.3531447](https://doi.org/10.1109/TWC.2025.3531447)

## The problem

A base station with many antennas needs to know the downlink channel to aim its signal at a user. In FDD systems, the user's device has to measure that channel and send it back, which uses a lot of uplink bandwidth. The device therefore compresses the channel into a short codeword, and the base station reconstructs it.

Neural autoencoders do this accurately, but their encoders can be too heavy for a phone. Csi-L2O reduces the encoder to a single matrix multiplication and moves the harder work to the base station.

## How Csi-L2O works

```mermaid
flowchart LR
    H["Channel h<br/>2048 values"] --> W["Phone<br/>s = W h"]
    W -->|"codeword, M values"| D["Base station<br/>10 LSTM-guided iterations"]
    D --> R["Reconstructed channel"]
```

- **Linear encoder:** a learned matrix `W` compresses 2048 real values (2 × 32 × 32) into `M` values. The compression ratio is `M / 2048`.
- **L2O decoder:** an iterative solver similar to ISTA. In each iteration, a small LSTM predicts the step size, momentum, mixing weight and soft threshold for every element.
- **Shared LSTM:** the same LSTM is applied to every element, so its size does not depend on `M`. This lets the decoder be reused at different compression ratios.
- **Sparse transform:** an MLP maps each 64-value channel row to 256 features, keeps the 51 largest, and maps them back.

## Models

| Model | Encoder | Decoder |
|---|---|---|
| **Csi-L2O** | One linear layer, no bias | 10 iterations guided by a 2-layer LSTM (hidden size 2) |
| **CsiNet** | Convolution + linear layer | Linear layer + 2 RefineNet blocks |
| **TransNet** | 2 convolutions + linear layer | Linear layer + 2-layer Transformer (8 heads) + 2 convolutions |

## Repository contents

| File | What it does |
|---|---|
| [`Csi-L2O-Full-Training-CR16.py`](Csi-L2O-Full-Training-CR16.py) | Defines Csi-L2O, loads weights trained at ratio 1/16, evaluates them on QuaDRiGa at five ratios, and plots the results. It does not train the model. |
| [`SOTA-Baselines-CSI-Feedback-COST2100.py`](SOTA-Baselines-CSI-Feedback-COST2100.py) | Trains and tests CsiNet on COST2100 indoor data. |
| [`TransNet-Benchmark-CR16.py`](TransNet-Benchmark-CR16.py) | Trains and tests TransNet on COST2100 indoor data. |
| [`count_complexity.py`](count_complexity.py) | Counts parameters and multiply-adds for all three models. Needs no data or weights. |
| [`results/complexity.csv`](results/complexity.csv) | Output of `count_complexity.py` at five ratios. |

Both baseline scripts run ratios 1/8, 1/4 and 1/64. They train for 500 epochs with Adam (learning rate 1e-3), MSE loss and a batch size of 200. TransNet also uses gradient clipping.

## Getting started

### 1. Install the dependencies

```bash
pip install torch numpy scipy h5py matplotlib
```

A CUDA GPU is recommended for training. The scripts fall back to the CPU if none is available.

### 2. Get the data and weights

These files are not included in the repository:

| File | Needed by | Expected contents |
|---|---|---|
| `DATA_Htrainin.mat`, `DATA_Htestin.mat` | CsiNet, TransNet | COST2100 indoor data, key `HT`, 2048 values per sample |
| `test_adp.mat` | Csi-L2O | QuaDRiGa test data, a 5-D array |
| `best_csi_l2o_cr16.pth` | Csi-L2O | Csi-L2O weights trained at ratio 1/16 |

### 3. Set the paths

The scripts were written for Kaggle, so their paths start with `/kaggle/`. To run them elsewhere, change:

- `DATA_DIR` in the two baseline scripts
- `QUADRIGA_PATH`, `MODEL_PATH` and `out_path` in the Csi-L2O script

### 4. Run

```bash
python SOTA-Baselines-CSI-Feedback-COST2100.py
python TransNet-Benchmark-CR16.py
python Csi-L2O-Full-Training-CR16.py
```

The baseline scripts print the test NMSE in dB for each ratio. The Csi-L2O script prints a results table and saves `figure7_quadriga.png`.

## Evaluation

Reconstruction quality is measured by normalized mean squared error, where lower is better:

$$\mathrm{NMSE} = \mathbb{E}\left[\frac{\lVert H - \hat{H} \rVert_2^2}{\lVert H \rVert_2^2}\right]$$

Csi-L2O is evaluated at ratios 1/64, 1/32, 1/16, 1/8 and 1/4 with the same decoder weights. Only the encoder matrix changes:

- **Below 1/16:** the trained matrix is reduced using SVD.
- **At 1/16:** the trained matrix is used unchanged.
- **Above 1/16:** random rows, scaled to the same length as the trained rows, are added to the trained matrix. A fixed seed keeps them the same on every run.

### Reading the plot

In the default `hybrid` mode, only the dashed **"Proposed (COST2100 weights)"** curve is measured by this code. All other curves are hard-coded reference values read from the paper's Figure 7, where the models were trained on QuaDRiGa with 128 antennas and 6-bit codewords. The measured curve uses a 32 × 32 crop and no quantization, so the two are not directly comparable. Setting `PLOT_MODE = 'paper'` plots only the reference values.

## Complexity

Cost of the models **as implemented here**, at ratio 1/16. One MAC is one multiply plus one add.

| Model | Encoder parameters | Encoder MACs | Decoder parameters | Decoder MACs |
|---|---:|---:|---:|---:|
| CsiNet | 262,314 | 0.299 M | 264,828 | 0.852 M |
| TransNet | 262,590 | 0.557 M | 289,914 | 2.654 M |
| **Csi-L2O** | 262,144 | **0.262 M** | 660 | 22.708 M |

The Csi-L2O encoder uses 53% fewer MACs than this TransNet encoder and 12% fewer than this CsiNet encoder. The saving is on the phone side only: the iterative decoder is the most expensive of the three. The decoder also needs the encoder matrix, which is counted once, under the encoder. The sparse transform (115,520 parameters) is left out because it does not affect the output.

The paper reports a larger encoder saving, 0.262 M against 17.072 M FLOPs, because it compares with the original TransNet, which has attention in its encoder.

To reproduce the table, run `python count_complexity.py`.

## Limitations

- The Csi-L2O training code and trained weights are not included.
- The Csi-L2O weights were trained on COST2100 but are tested on QuaDRiGa, so the measured curve is a cross-dataset test and not a direct reproduction of the paper's result.
- The paper applies the sparse transform inside every decoder iteration. Here it is a separate branch that does not affect the reconstructed output.
- CsiNet and TransNet are simplified versions of the original architectures.
- Codeword quantization, which the paper studies, is not implemented.

## Acknowledgement

The Csi-L2O method is the work of the paper's authors. Please cite the original paper if you use this method.
