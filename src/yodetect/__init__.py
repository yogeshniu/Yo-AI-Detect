"""Yo AI Detect: explainable writing-style signals, an optional trained model, and tools to measure them honestly."""
from .artifacts import clean, scan
from .bert import BertEngine, EngineUnavailable
from .calibration import Calibration
from .report import Analysis, analyze
from .signals import SignalsResult, analyze_signals

__version__ = "0.2.0"
__all__ = ["analyze", "analyze_signals", "Analysis", "SignalsResult", "BertEngine", "EngineUnavailable", "Calibration", "scan", "clean", "__version__"]
