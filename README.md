# Grokking on modular addition

A small reproduction of the core result from [Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets](https://arxiv.org/abs/2201.02177) (Power et al., 2022): a transformer trained on modular addition first memorizes its training set, then generalizes to unseen examples much later, long after training accuracy has reached 100%.

The data generation, model definition, training loop and plotting are written from scratch in plain PyTorch in a single notebook, [`grokking.ipynb`](grokking.ipynb). Nothing is adapted from the paper's code or from other reproductions. The transformer blocks themselves are PyTorch's built-in `nn.TransformerEncoderLayer`.

## Setup

| | |
|---|---|
| Task | `(a + b) mod 97`, all 9,409 pairs, input as the three tokens `[a, b, =]` |
| Split | 40% train, 60% validation, random |
| Model | 2-layer transformer, width 128, 4 heads, MLP width 512, no dropout, pre-layer-norm |
| Optimizer | AdamW, learning rate 1e-3, betas (0.9, 0.98), full-batch |
| Training | 10,000 steps, metrics logged every 100 |

The notebook is heavily commented: most lines carry a note on what they do and why, since the project was also an exercise in learning how a transformer is put together.

## Results

Training accuracy reaches 100% within the first 1,000 steps in every run. What changes with weight decay is whether, and when, validation accuracy follows.

| Weight decay | Validation accuracy at step 10,000 | Notes |
|---|---|---|
| 1.0 | 100% | Reached 100% by about step 4,000 (22% at step 1,000, 91% at step 3,000) |
| 0.3 | 60% | Still climbing slowly when the run ended |
| 0.0 | under 10% | Validation loss rises for the whole run |

With weight decay 1.0, validation loss sits above the level of uniform guessing during the memorization phase: the model is confidently wrong on unseen examples before it becomes right.

The runs also show occasional sharp spikes in the loss late in training, with brief matching dips in accuracy.

The notebook as committed is set to weight decay 0.3 and contains that run's output. Set `weight_decay=1.0` in the optimizer line to reproduce the first row.

## Predictions

The notebook opens with predictions written down before running the experiments, on four questions:

1. How does time-to-generalize change as the training fraction shrinks from 50% to 30%?
2. What happens with weight decay set to 0?
3. Is anything changing in the network while validation accuracy is flat?
4. Do harder operations grok at the same data fraction?

Only the second has been tested so far (the table above).

## Running it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch matplotlib ipykernel
```

Open `grokking.ipynb`, select the `.venv` kernel, and run the cells in order. A 10,000-step run takes about two minutes on an Apple M3 Max. The notebook sets `device = "mps"` for Apple Silicon; change it to `"cuda"` or `"cpu"` on other machines.

## Next steps

- Sweep the training fraction (30% to 50%) and measure the step at which validation accuracy reaches 99%.
- Compare operations at a fixed training fraction: subtraction, division, `a² + ab + b²`.
- Log the weight norm during training to look for progress during the validation plateau.
