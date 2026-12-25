"""Define the error raised when training produces unusable numerical values."""


class DivergedError(FloatingPointError):
    """Indicate numerical divergence during fitting or validation."""
