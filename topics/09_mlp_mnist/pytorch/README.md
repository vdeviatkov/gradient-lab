# PyTorch MLP on MNIST

[Topic and results](../README.md) · [Mathematics](../idea.md) ·
[PyTorch conventions](../../../docs/implementations/pytorch.md)

[Model](model.py) · [Public API](__init__.py) · [Experiment](experiment.py) ·
[Tests](tests/test_torch_mlp_mnist.py)

```bash
python -m pip install -e ".[dev,pytorch]"
python -m ml_scratch.pytorch.mlp_mnist.experiment
# Equivalent installed command: ml-pytorch-mlp-mnist
python -m pytest topics/09_mlp_mnist/pytorch/tests
```

This is the [NumPy design](../numpy/README.md) in CPU float64 tensors, built on the
[topic 07 PyTorch network](../../07_backpropagation/pytorch/README.md). One-hot batch targets go
through its hand-derived `_gradient` under `torch.no_grad()`. No `nn` module, loss module, or
optimizer is involved.

`autograd_gradient` is an independent oracle for the class-index loss. It rebuilds the layer views
over a cloned leaf tensor, evaluates the max-shifted cross-entropy from the forward pass alone,
and calls `torch.autograd.grad`. It never calls the manual backward pass, and it leaves the
parameters and `.grad` untouched. Tests require agreement within `rtol=1e-12` for every
architecture they use.

On full MNIST this backend printed the scalar output exactly, apart from wall-clock time.
[Tests](tests/test_torch_mlp_mnist.py) mirror the NumPy suite and add the autograd oracle.
