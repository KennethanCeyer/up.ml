# Autograd MLP

Reverse-mode tape autograd training a 2 layer SiLU MLP with Huber loss, AdamW, and cosine warmup.

## Run

```bash
up run -O3 examples/01_autograd_mlp/main.up
```

## Output

<p align="center">
  <img src="./loss_curve_dark.svg#gh-dark-mode-only" width="640" alt="Autograd MLP output" />
  <img src="./loss_curve_light.svg#gh-light-mode-only" width="640" alt="Autograd MLP output" />
</p>

See [`main.up`](./main.up) for the complete source and [`output.txt`](./output.txt) for exact stdout.
