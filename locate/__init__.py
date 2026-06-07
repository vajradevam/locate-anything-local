"""LocateAnything-3B + llama.cpp grounding library.

`config` holds paths, build profiles, quant registry and task templates;
`core` runs the model and parses / draws its boxes.
"""
from . import config
from .core import (
    Detection,
    Result,
    parse_detections,
    parse_timing,
    build_prompt,
    run,
    draw,
)

__all__ = [
    "config",
    "Detection",
    "Result",
    "parse_detections",
    "parse_timing",
    "build_prompt",
    "run",
    "draw",
]
