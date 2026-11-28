"""Agent 1 - CNN product recognition (PyTorch).

The RetailCNN architecture below is copied verbatim from the integration
notebook.  Class names, input size, normalisation statistics and the
low-confidence threshold are all read from the ``cnn_agent.pth`` checkpoint.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Sequence

from PIL import Image, UnidentifiedImageError

from config import MAX_IMAGE_MB
from .errors import InputValidationError, ModelLoadError


def _import_torch():
    try:
        import torch
        import torch.nn as nn
        from torchvision import transforms
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ModelLoadError(
            "PyTorch / torchvision are not installed. Run: pip install torch torchvision"
        ) from exc
    return torch, nn, transforms


def build_retail_cnn(num_classes: int = 5):
    """Rebuild the exact RetailCNN architecture used in training."""
    _, nn, _ = _import_torch()

    class RetailCNN(nn.Module):
        def __init__(self, num_classes=5):
            super(RetailCNN, self).__init__()

            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2),

                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),

                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
            )

            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.3),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(64, num_classes),
            )

        def forward(self, x):
            x = self.features(x)
            x = self.classifier(x)
            return x

    return RetailCNN(num_classes=num_classes)


def load_pil_image(data: bytes, name: str = "image") -> Image.Image:
    """Decode and validate an uploaded image (raises InputValidationError)."""
    if not data:
        raise InputValidationError(f"'{name}' is empty.")
    if len(data) > MAX_IMAGE_MB * 1024 * 1024:
        raise InputValidationError(f"'{name}' is larger than {MAX_IMAGE_MB} MB.")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InputValidationError(f"'{name}' is not a readable image file.") from exc
    return image.convert("RGB")


def pretty_class_name(class_name: str) -> str:
    """'131_chocolate' -> 'Chocolate (RPC #131)' (display only)."""
    prefix, _, rest = class_name.partition("_")
    if prefix.isdigit() and rest:
        return f"{rest.replace('_', ' ').title()} (RPC #{prefix})"
    return class_name


class CNNAgent:
    """Wraps the trained RetailCNN and its preprocessing."""

    def __init__(self, model, checkpoint: dict):
        torch, _, transforms = _import_torch()
        self._torch = torch
        self.model = model
        self.class_names: list[str] = list(checkpoint["class_names"])
        self.input_size: int = int(checkpoint["input_size"])
        self.mean = list(checkpoint["normalization_mean"])
        self.std = list(checkpoint["normalization_std"])
        self.threshold: float = float(checkpoint["low_confidence_threshold"])
        self.architecture: str = str(checkpoint.get("architecture", "RetailCNN"))
        self.transform = transforms.Compose([
            transforms.Resize((self.input_size, self.input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std),
        ])

    @classmethod
    def load(cls, path: Path) -> "CNNAgent":
        path = Path(path)
        if not path.is_file():
            raise ModelLoadError(f"CNN checkpoint not found: {path}")
        torch, _, _ = _import_torch()
        try:
            # The checkpoint only holds tensors and plain Python values, so the
            # safer weights_only=True loader is sufficient.
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            try:
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            except Exception as exc:
                raise ModelLoadError(f"Could not read CNN checkpoint: {exc}") from exc

        required = {"model_state_dict", "class_names", "input_size",
                    "normalization_mean", "normalization_std", "low_confidence_threshold"}
        missing = required - set(checkpoint)
        if missing:
            raise ModelLoadError(f"CNN checkpoint is missing keys: {sorted(missing)}")

        model = build_retail_cnn(num_classes=len(checkpoint["class_names"]))
        try:
            model.load_state_dict(checkpoint["model_state_dict"])
        except Exception as exc:
            raise ModelLoadError(
                f"Checkpoint weights do not match the RetailCNN architecture: {exc}"
            ) from exc
        model.eval()
        return cls(model, checkpoint)

    # ------------------------------------------------------------------ info
    def info(self) -> dict:
        return {
            "architecture": self.architecture,
            "classes": self.class_names,
            "input_size": f"{self.input_size} x {self.input_size}",
            "threshold": self.threshold,
        }

    # ------------------------------------------------------------- inference
    def predict(self, images: Sequence[tuple[str, Image.Image]]) -> list[dict]:
        """Classify cropped product images.

        ``images`` is a sequence of ``(name, PIL.Image)``.  Returns one dict
        per image with the top-1 class, its softmax confidence, the
        low-confidence flag and the full class distribution.
        """
        if not images:
            raise InputValidationError("At least one product image is required.")
        torch = self._torch
        batch = torch.stack([self.transform(img.convert("RGB")) for _, img in images])
        with torch.no_grad():
            probabilities = torch.softmax(self.model(batch), dim=1)
        confidences, indices = torch.max(probabilities, dim=1)

        results = []
        for (name, _), probs, conf, idx in zip(images, probabilities, confidences, indices):
            predicted = self.class_names[int(idx)]
            confidence = float(conf)
            results.append({
                "name": name,
                "predicted_class": predicted,
                "label": pretty_class_name(predicted),
                "confidence": confidence,
                "low_confidence": confidence < self.threshold,
                "probabilities": {c: float(p) for c, p in zip(self.class_names, probs)},
            })
        return results
