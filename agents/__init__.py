"""The three trained agents.

NOTE ON IMPORT ORDER: PyTorch is imported *before* TensorFlow on purpose.  On
some installs, importing torch after TensorFlow has already been used in the
same process aborts with "LLVM ERROR: ... registered more than once".
Importing torch and torchvision first avoids it; the app needs both frameworks in one process.
"""
try:
    import torch  # noqa: F401  (must stay ahead of any TensorFlow use)
    import torchvision  # noqa: F401  (same reason: its native ops also clash)
except ImportError:  # the CNN agent reports a clear error when it is loaded
    pass

from .cnn_agent import CNNAgent
from .errors import AgentError, InputValidationError, ModelLoadError
from .lr_agent import FEATURE_ORDER, LRAgent
from .lstm_agent import LSTMAgent

__all__ = [
    "CNNAgent", "LSTMAgent", "LRAgent", "FEATURE_ORDER",
    "AgentError", "ModelLoadError", "InputValidationError",
]
