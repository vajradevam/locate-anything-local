"""Central configuration for the LocateAnything-3B + llama.cpp study.

Everything environment- or model-specific lives here so the rest of the code
stays generic. Edit the paths here if you move llama.cpp or the models.
"""
from __future__ import annotations
import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths. This file lives in locate/, so the project root is one level up.
# --------------------------------------------------------------------------- #
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR  = PROJECT_DIR / "models"
DATA_DIR    = PROJECT_DIR / "data"
OUTPUTS_DIR = PROJECT_DIR / "outputs"

# This model's mmproj uses a custom `locateanything` projector that stock
# llama.cpp rejects ("unknown projector type: locateanything"). It only loads on
# the author's fork (branch `mtmd-grounders`). Point LLAMA_CPP_DIR at wherever you
# built that fork; the path below is only a fallback when the env var is unset.
LLAMA_CPP_DIR = Path(os.environ.get("LLAMA_CPP_DIR", Path.home() / "llama.cpp-grounders"))

# --------------------------------------------------------------------------- #
# Build profiles.
#   cpu    : the CPU build, everything on the cores.
#   vulkan : the GGML_VULKAN=ON build; layers are offloaded to the Iris Xe iGPU.
#
# On this machine (i7-1165G7 + Iris Xe, shared system RAM) the iGPU has no
# dedicated VRAM, so "offload" means "run the matmuls on the GPU execution units
# using shared memory". That gives a modest but real speed-up on prompt
# processing and image encoding. `ngl` is the number of transformer layers to
# place on the GPU; the model has 36, so 99 means "all of them".
# --------------------------------------------------------------------------- #
BUILDS: dict[str, dict] = {
    "cpu": {
        "bin": LLAMA_CPP_DIR / "build" / "bin" / "llama-mtmd-cli",
        "ngl": 0,                # keep everything on CPU
        "mmproj_offload": False,
    },
    "vulkan": {
        "bin": LLAMA_CPP_DIR / "build-vulkan" / "bin" / "llama-mtmd-cli",
        "ngl": 99,               # offload all 36 layers to the Iris Xe
        "mmproj_offload": True,  # run the vision tower on the GPU too
    },
}

# --------------------------------------------------------------------------- #
# Model registry: hot-swappable quants.
# The repo ships one shared BF16 mmproj (the vision tower) and several quants of
# the language model. Add or restore entries here and `scripts/download_model.sh`
# can fetch them on demand.
# --------------------------------------------------------------------------- #
HF_REPO = "yuuko-eth/LocateAnything-3B-GGUF"
HF_BASE = f"https://huggingface.co/{HF_REPO}/resolve/main"

MMPROJ_FILE = "mmproj-LocateAnything-3B-BF16.gguf"

QUANTS: dict[str, str] = {
    "Q4_K_M": "LocateAnything-3B-Q4_K_M.gguf",   # recommended default (~2.1 GB)
    "Q5_K_M": "LocateAnything-3B-Q5_K_M.gguf",
    "Q6_K":   "LocateAnything-3B-Q6_K.gguf",
    "Q8_0":   "LocateAnything-3B-Q8_0.gguf",
    "BF16":   "LocateAnything-3B-BF16.gguf",
}
DEFAULT_QUANT = "Q4_K_M"


def model_path(quant: str = DEFAULT_QUANT) -> Path:
    return MODELS_DIR / QUANTS[quant]


def mmproj_path() -> Path:
    return MODELS_DIR / MMPROJ_FILE


# --------------------------------------------------------------------------- #
# Task prompt templates (from the model card / NVIDIA LocateAnything docs).
# The model is trained to respond to these specific instruction shapes. The
# {phrase} placeholder is filled with the thing you want located.
# --------------------------------------------------------------------------- #
TASK_TEMPLATES: dict[str, str] = {
    # single bounding box for one phrase
    "box":          "Locate the {phrase}.",
    # one instance matching a description
    "single":       "Locate a single instance that matches the following description: {phrase}.",
    # every instance matching a description (multi-box detection)
    "multi":        "Locate all the instances that match the following description: {phrase}.",
    # open-vocabulary detection over a category list
    "detect":       "Locate all the instances that matches the following description: {phrase}.",
    # GUI / region grounding
    "region":       "Locate the region that matches the following description: {phrase}.",
    # pointing (returns a single x,y point instead of a box)
    "point":        "Point to: {phrase}.",
    # scene-text detection (no phrase needed)
    "text":         "Detect all the text in box format.",
}

# --------------------------------------------------------------------------- #
# Sampling. The grounding task is deterministic, so greedy (temp 0) is the right
# default for the single most likely box. Coordinates are emitted as special
# tokens, so we must NOT skip special tokens (mtmd-cli renders them by default;
# llama-server would need --special).
# --------------------------------------------------------------------------- #
DEFAULT_SAMPLING = {
    "temp": 0.0,
    "n_predict": 2048,   # boxes are cheap, so leave headroom for many instances
    "ctx_size": 8192,
}

# --------------------------------------------------------------------------- #
# COCO-80 contiguous category names (detection-datasets/coco order; dog == 16).
# Reference data shared by the dataset extractor and the naming probe.
# --------------------------------------------------------------------------- #
COCO80 = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]
