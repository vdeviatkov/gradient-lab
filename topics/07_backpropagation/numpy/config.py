import math
import random
from dataclasses import dataclass
from enum import Enum


class Activation(Enum):
    IDENTITY = "identity"
    SIGMOID = "sigmoid"
    TANH = "tanh"
    # Not differentiable at zero; see the gradient-checking caveat in idea.md.
    RELU = "relu"


class Loss(Enum):
    # Mean over outputs of (prediction - target)^2, then mean over samples.
    MEAN_SQUARED_ERROR = "mean_squared_error"
    # Sigmoid applied inside the loss, so the final layer must produce raw logits.
    BINARY_CROSS_ENTROPY = "binary_cross_entropy"
    # Softmax applied inside the loss, so the final layer must produce raw logits.
    SOFTMAX_CROSS_ENTROPY = "softmax_cross_entropy"


def _is_size(value):
    return type(value) is int and value > 0


@dataclass(frozen=True)
class DenseLayer:
    input_size: int
    output_size: int
    activation: Activation = Activation.IDENTITY

    def __post_init__(self):
        if not _is_size(self.input_size) or not _is_size(self.output_size):
            raise ValueError("layer sizes must be positive integers")
        if not isinstance(self.activation, Activation):
            raise ValueError("unknown activation")


@dataclass(frozen=True)
class NetworkTrainingConfig:
    learning_rate: float = 0.1
    max_epochs: int = 1000
    # Zero means one full-batch update per epoch.
    batch_size: int = 0
    shuffle: bool = True
    seed: int = 0
    # Stop once the epoch loss reaches this value; zero disables the check.
    target_loss: float = 0.0

    def __post_init__(self):
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not _is_size(self.max_epochs):
            raise ValueError("max_epochs must be a positive integer")
        if type(self.batch_size) is not int or self.batch_size < 0:
            raise ValueError("batch_size must be a non-negative integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be a uint32 integer")
        if not math.isfinite(self.target_loss) or self.target_loss < 0:
            raise ValueError("target_loss must be finite and non-negative")


@dataclass(frozen=True)
class NetworkTrainingResult:
    epochs: int
    converged: bool
    # Full-dataset loss measured after each epoch's updates.
    loss_per_epoch: tuple[float, ...]


def mt19937(seed):
    """A Random whose getrandbits(32) reproduces C++ std::mt19937{seed} word for word.

    Python seeds MT19937 with init_by_array, C++ with init_genrand, so the state is built here
    with init_genrand's recurrence and installed directly. The generator itself is the same.
    """
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be a uint32 integer")
    state = [seed]
    for index in range(1, 624):
        previous = state[-1]
        state.append((1812433253 * (previous ^ (previous >> 30)) + index) & 0xFFFFFFFF)
    engine = random.Random()
    # Position 624 means the first draw regenerates the whole block, as in a fresh C++ engine.
    engine.setstate((3, (*state, 624), None))
    return engine


def initial_parameters(layers, seed):
    """Flat Glorot or He uniform weights and zero biases, drawn exactly as the C++ network does.

    Glorot's limit sqrt(6 / (fan_in + fan_out)) balances forward and backward variance for
    activations symmetric about zero. ReLU zeroes half its inputs, so He's sqrt(6 / fan_in) is the
    factor-of-two correction.
    """
    engine = mt19937(seed)
    flat = []
    for layer in layers:
        fan_in, fan_out = layer.input_size, layer.output_size
        if layer.activation is Activation.RELU:
            limit = math.sqrt(6.0 / fan_in)
        else:
            limit = math.sqrt(6.0 / (fan_in + fan_out))
        for _ in range(fan_in * fan_out):
            flat.append(-limit + 2.0 * limit * (engine.getrandbits(32) / 4294967296.0))
        flat.extend([0.0] * fan_out)
    return flat


def validate_architecture(layers, loss):
    layers = tuple(layers)
    if not layers or not all(isinstance(layer, DenseLayer) for layer in layers):
        raise ValueError("a network needs at least one DenseLayer")
    for previous, layer in zip(layers, layers[1:]):
        if layer.input_size != previous.output_size:
            raise ValueError("layer sizes do not connect")
    if not isinstance(loss, Loss):
        raise ValueError("unknown loss")
    if loss is not Loss.MEAN_SQUARED_ERROR and layers[-1].activation is not Activation.IDENTITY:
        raise ValueError(
            "cross-entropy losses apply their own output transform, so the final layer must be "
            "linear"
        )
    if loss is Loss.SOFTMAX_CROSS_ENTROPY and layers[-1].output_size < 2:
        raise ValueError("softmax cross-entropy needs at least two outputs")
    return layers


@dataclass(frozen=True)
class GradientCheckResult:
    # ||a - n|| / (||a|| + ||n||): the verdict. Normalizing by the whole gradient keeps a
    # near-zero entry from reporting a large error, but the ratio degenerates when the entire
    # gradient vanishes, as at a minimum; read max_absolute_error there.
    relative_error: float
    # Diagnostics that locate a bug once the norm ratio says there is one.
    max_absolute_error: float
    max_elementwise_relative_error: float
    worst_parameter: int
    analytic_value: float
    numerical_value: float
    passed: bool
