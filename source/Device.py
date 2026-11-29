# TagLab
# A semi-automatic segmentation tool
#
# Copyright(C) 2019
# Visual Computing Lab
# ISTI - Italian National Research Council
# All rights reserved.

# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License (http://www.gnu.org/licenses/gpl.txt)
# for more details.

"""
Where the AI tools do their work: an NVIDIA GPU, the GPU of an Apple Silicon Mac, or the CPU.
"""

import torch
from PyQt5.QtCore import QSettings

USE_GPU_SETTING = "use-gpu"
USE_GPU_DEFAULT = True


def gpuType():
    """
    The kind of GPU PyTorch can use here: "cuda" (NVIDIA), "mps" (Apple) or None.
    """

    if torch.cuda.is_available():
        return "cuda"

    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"

    return None


def gpuEnabled():
    """
    The user's choice in the settings window.
    """

    return QSettings("VCLAB", "TagLab").value(USE_GPU_SETTING, defaultValue=USE_GPU_DEFAULT, type=bool)


def bestDevice():
    """
    The device a network should be loaded on now.
    """

    kind = gpuType() if gpuEnabled() else None

    if kind == "cuda":
        return torch.device("cuda:0")
    if kind == "mps":
        return torch.device("mps")

    return torch.device("cpu")


def releaseMemory():
    """
    Give back the GPU memory PyTorch keeps for reuse. Delete the networks first: what is still referenced stays.
    On a Mac this memory is the same memory the maps are held in.
    """

    kind = gpuType()
    if kind == "cuda":
        torch.cuda.empty_cache()
    elif kind == "mps":
        torch.mps.empty_cache()


def appleMemoryLimit():
    """
    Bytes of memory macOS recommends the GPU stays within, or None if it cannot be worked out.
    """

    try:
        return torch.mps.recommended_max_memory()
    except Exception:
        return None


def failureMessage(error, device):
    """
    What to tell the user when a network raised an error.
    """

    text = str(error)

    if "out of memory" in text.lower():
        message = "Out of memory. Try to reduce the viewing area by zooming in."
    else:
        message = "The segmentation failed: " + text

    if device is not None and device.type != "cpu":
        message += "\n\nIf this keeps happening, untick \"Run the AI tools on the GPU\" in the settings."

    return message
