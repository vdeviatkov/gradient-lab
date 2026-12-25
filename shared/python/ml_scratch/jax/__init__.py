"""JAX implementations. Scope double precision to backend calls, including on JAX 0.7."""

try:
    from jax import enable_x64
except ImportError:
    from jax.experimental import enable_x64

__all__ = ["enable_x64"]
