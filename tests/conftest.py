import sys
import warnings
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import agents  # noqa: E402,F401  (imports torch before TensorFlow)
import config  # noqa: E402
from agents import CNNAgent, LRAgent, LSTMAgent  # noqa: E402


@pytest.fixture(scope="session")
def cnn():
    return CNNAgent.load(config.CNN_PATH)


@pytest.fixture(scope="session")
def lstm():
    return LSTMAgent.load(config.LSTM_PATH, config.LSTM_PREPROCESSING_PATH)


@pytest.fixture(scope="session")
def lr():
    return LRAgent.load(config.LR_PATH)
