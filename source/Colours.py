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
Colours of a map that are adjusted as it is drawn. The map itself, and what the tools read, stay as they are.
"""

import numpy as np

METADATA_KEY = "taglab_colours"

# what the colours are fitted to
AS_THEY_ARE, WHOLE_MAP, CURRENT_VIEW = "none", "map", "view"

STRENGTH_DEFAULT = 60

# these percentiles of each channel are stretched to these values
PERCENTILES = (1, 99)
STRETCHED = (5.0, 248.0)

# the middle tones of the channels are brought together, within these limits: a cast is mostly seen in them
GAMMA = (0.55, 1.8)

# a channel that varies less than this is not stretched as much as it could be: sand stays sand
LEAST_RANGE = 90.0

# how many pixels are looked at along each side, and how much of the map around the view (mm)
SAMPLES = 220
LEAST_VIEW_MM = 3000.0


class ColourSettings(object):

    def __init__(self, mode=AS_THEY_ARE, strength=STRENGTH_DEFAULT, brightness=0, contrast=0):

        self.mode = mode
        self.strength = strength         # 0 - 100, of the stretch
        self.brightness = brightness     # -100 - 100
        self.contrast = contrast         # -100 - 100

    def stretches(self):
        return self.mode != AS_THEY_ARE and self.strength > 0

    def isNeutral(self):
        return not self.stretches() and self.brightness == 0 and self.contrast == 0

    def toDict(self):
        return {"mode": self.mode, "strength": self.strength, "brightness": self.brightness,
                "contrast": self.contrast}

    @staticmethod
    def fromDict(data):

        settings = ColourSettings()
        if not isinstance(data, dict):
            return settings
        try:
            if data.get("mode") in (AS_THEY_ARE, WHOLE_MAP, CURRENT_VIEW):
                settings.mode = data["mode"]
            settings.strength = int(np.clip(int(data.get("strength", STRENGTH_DEFAULT)), 0, 100))
            settings.brightness = int(np.clip(int(data.get("brightness", 0)), -100, 100))
            settings.contrast = int(np.clip(int(data.get("contrast", 0)), -100, 100))
        except (TypeError, ValueError):
            return ColourSettings()
        return settings


def settingsOf(image):

    metadata = image.metadata if image is not None else None
    return ColourSettings.fromDict(metadata.get(METADATA_KEY) if isinstance(metadata, dict) else None)


def keepSettings(image, settings):

    # a new dictionary: images without metadata may be sharing one
    metadata = dict(image.metadata) if isinstance(image.metadata, dict) else {}
    if settings.isNeutral():
        metadata.pop(METADATA_KEY, None)
    else:
        metadata[METADATA_KEY] = settings.toDict()
    image.metadata = metadata


def pixelsOf(qimage):
    """
    The pixels of a 32 bit QImage, as rows x columns x (blue, green, red, alpha). They are not copied.
    """
    bits = qimage.constBits()
    bits.setsize(qimage.sizeInBytes())
    pixels = np.frombuffer(bits, np.uint8).reshape(qimage.height(), qimage.bytesPerLine())
    return pixels[:, :4 * qimage.width()].reshape(qimage.height(), qimage.width(), 4)


def colourRange(qimage, rect=None):
    """
    The colours of a part of a map (left, top, width, height): the low ones, the high ones and the middle ones, as three
    (blue, green, red), or None where there is no imagery.
    """
    if qimage.isNull() or qimage.depth() != 32:
        return None
    width, height = qimage.width(), qimage.height()
    left, top, w, h = rect if rect is not None else (0, 0, width, height)
    x0, x1 = int(max(0, left)), int(min(width, left + w))
    y0, y1 = int(max(0, top)), int(min(height, top + h))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None

    # the same pixels of the map whatever the view, so that the colours are steady when it moves a little
    step = max(1, int(2 ** np.round(np.log2(max(1.0, max(x1 - x0, y1 - y0) / float(SAMPLES))))))
    pixels = pixelsOf(qimage)[y0 + (-y0) % step:y1:step, x0 + (-x0) % step:x1:step].reshape(-1, 4)
    color = pixels[:, :3]
    imagery = (pixels[:, 3] > 10) & (color.max(axis=1) > 4) & (color.min(axis=1) < 251)
    if imagery.sum() < 50:
        return None
    low, middle, high = np.percentile(color[imagery], (PERCENTILES[0], 50, PERCENTILES[1]), axis=0)
    return low, high, middle


def viewRect(left, top, width, height, pixel_size):
    """
    What is looked at to adjust the colours of a view: the view, and what is around it if it is small. Fitted to a single
    coral, the colours would be those of any other.
    """
    least = LEAST_VIEW_MM / max(1e-6, pixel_size)
    w, h = max(width, least), max(height, least)
    return left + (width - w) / 2.0, top + (height - h) / 2.0, w, h


def lookupTable(settings, colours):
    """
    The table to adjust colours with: 1 x 256 x (blue, green, red, alpha).
    """
    values = np.arange(256, dtype=np.float64)
    table = np.zeros((1, 256, 4), np.uint8)

    fitted = [values] * 3
    if settings.stretches() and colours is not None:

        def stretch(tones, channel):
            low, high = float(colours[0][channel]), float(colours[1][channel])
            if high - low < LEAST_RANGE:
                middle = (low + high) / 2.0
                low, high = middle - LEAST_RANGE / 2.0, middle + LEAST_RANGE / 2.0
            a, b = STRETCHED
            return np.clip((tones - low) / (high - low) * (b - a) + a, 0.0, 255.0)

        middles = [float(np.clip(stretch(float(colours[2][channel]), channel), 10.0, 245.0)) for channel in range(3)]
        wanted = np.mean(middles)
        fitted = []
        for channel in range(3):
            gamma = np.clip(np.log(wanted / 255.0) / np.log(middles[channel] / 255.0), *GAMMA)
            fitted.append(255.0 * (stretch(values, channel) / 255.0) ** gamma)

    for channel in range(3):
        share = settings.strength / 100.0
        result = share * fitted[channel] + (1.0 - share) * values
        result = np.clip((result - 128.0) * 2.0 ** (settings.contrast / 100.0) + 128.0, 0.0, 255.0)
        result = 255.0 * (result / 255.0) ** (2.0 ** (-settings.brightness / 100.0))
        table[0, :, channel] = np.round(np.clip(result, 0.0, 255.0))
    table[0, :, 3] = values
    return table
