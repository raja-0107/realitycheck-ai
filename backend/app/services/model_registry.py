"""Singleton Model Registry: loads TensorFlow 2.x / Keras models once at startup."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, Optional

from app.audio_analysis.audio_detector import AudioSyntheticDetector
from app.audio_analysis.speech_detector import SpeechSyntheticDetector
from app.core.config import settings
from app.image_analysis.efficientnet_detector import EfficientNetAIDetector
from app.image_analysis.manipulation_detector import ImageManipulationDetector
from app.image_analysis.unet_localizer import UNetRegionLocalizer


class ModelRegistry:
    """Holds singleton instances of all image and audio/speech detection/localization models."""

    def __init__(
        self,
        efficientnet_dir: Optional[Path] = None,
        manipulation_dir: Optional[Path] = None,
        unet_dir: Optional[Path] = None,
        audio_dir: Optional[Path] = None,
        speech_dir: Optional[Path] = None,
    ) -> None:
        self.efficientnet = EfficientNetAIDetector(
            model_dir=efficientnet_dir or settings.efficientnet_dir
        )
        self.manipulation = ImageManipulationDetector(
            model_dir=manipulation_dir or settings.manipulation_dir
        )
        self.unet = UNetRegionLocalizer(model_dir=unet_dir or settings.unet_dir)
        self.audio_detector = AudioSyntheticDetector(
            model_dir=audio_dir or settings.audio_detector_dir
        )
        self.speech_detector = SpeechSyntheticDetector(
            model_dir=speech_dir or settings.speech_detector_dir
        )
        self._audio_explicit = audio_dir is not None
        self._speech_explicit = speech_dir is not None
        self._load_lock = threading.Lock()
        self._initialized = False

    def load_all(self, force_reload: bool = False) -> Dict[str, bool]:
        """Load all configured checkpoints once unless force_reload is True."""
        with self._load_lock:
            if self._initialized and not force_reload:
                result = {
                    "efficientnet": self.efficientnet.is_loaded,
                    "manipulation_classifier": self.manipulation.is_loaded,
                    "unet": self.unet.is_loaded,
                }
                if self._audio_explicit:
                    result["audio_detector"] = self.audio_detector.is_loaded
                if self._speech_explicit:
                    result["speech_detector"] = self.speech_detector.is_loaded
                return result
            eff_ok = self.efficientnet.load()
            manip_ok = self.manipulation.load()
            unet_ok = self.unet.load()
            audio_ok = self.audio_detector.load()
            speech_ok = self.speech_detector.load()
            self._initialized = True
            result = {
                "efficientnet": eff_ok,
                "manipulation_classifier": manip_ok,
                "unet": unet_ok,
            }
            if self._audio_explicit:
                result["audio_detector"] = audio_ok
            if self._speech_explicit:
                result["speech_detector"] = speech_ok
            return result

    def health_status(self) -> Dict[str, Any]:
        """Return structured load status for /api/health and diagnostics."""
        return {
            "initialized": self._initialized,
            "efficientnet": self.efficientnet.health_info(),
            "manipulation_classifier": self.manipulation.health_info(),
            "unet": self.unet.health_info(),
            "audio_detector": self.audio_detector.health_info(),
            "speech_detector": self.speech_detector.health_info(),
        }


_DEFAULT_REGISTRY: Optional[ModelRegistry] = None
_REGISTRY_LOCK = threading.Lock()


def get_model_registry() -> ModelRegistry:
    """Return the process-wide ModelRegistry singleton, loading models once."""
    global _DEFAULT_REGISTRY
    with _REGISTRY_LOCK:
        if _DEFAULT_REGISTRY is None:
            _DEFAULT_REGISTRY = ModelRegistry()
            _DEFAULT_REGISTRY.load_all()
        return _DEFAULT_REGISTRY
