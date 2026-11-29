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
Find how a map must be moved and warped to fit another timepoint of the same place, from their DEMs.

The colours of a reef change too much between surveys to be matched, but its shape does not. The DEMs are compared tile
by tile after removing the slopes; first all the tiles together give one shift, then each gives its own, and the warp
(as of a free transform) that most of them agree on is taken, and refined.
"""

import cv2
import numpy as np
import rasterio as rio

# pixels of the map in a pixel of the images compared, in the first search and in the following ones
COARSE = 16
FINE = 6

# the same in mm, so that maps with other pixel sizes are compared at the same scale
REFERENCE_PIXEL = 0.5

# (side of the tiles, how far to look around, distance between tiles), in pixels of the images compared
COARSE_TILES = (100, 90, 50)
PASSES = ((160, 45, 80), (160, 24, 80), (128, 12, 64))

# how alike two tiles must be (correlation), and how far from the warp they may be (in pixels compared) to agree with it
MIN_CORRELATION = 0.40
TOLERANCE = 5.0

# the warp is good if at least this many tiles and this share of them agree
MIN_TILES = 12
MIN_AGREEMENT = 0.40


class AutoFitError(Exception):
    pass


def fit(source_dem, target_dem, source_size, target_size, box, start, pixel_size=REFERENCE_PIXEL, progress=None):
    """
    :param source_dem: file name of the DEM of the map to be moved
    :param target_dem: file name of the DEM of the map to fit
    :param source_size: (width, height) of the map to be moved
    :param target_size: (width, height) of the map to fit
    :param box: (left, top, right, bottom) of the part of the first map that matters
    :param start: 3x3 matrix, where the first map is thought to be on the second
    :param pixel_size: mm per pixel of the maps
    :returns: (3x3 matrix, share of the tiles that agree, typical disagreement in pixels of the map)
    """

    def tell(fraction):
        if progress is not None:
            progress(fraction)

    scale = max(0.25, REFERENCE_PIXEL / max(pixel_size, 1e-6))
    coarse, fine = COARSE * scale, FINE * scale

    left, top = max(0, box[0]), max(0, box[1])
    right, bottom = min(source_size[0], box[2]), min(source_size[1], box[3])
    if right - left < 200 * coarse / 16 or bottom - top < 200 * coarse / 16:
        raise AutoFitError("The outlines cover too small an area.")
    area = (left, top, right, bottom)

    # --- one shift for all

    a, a_ok = relief(source_dem, source_size, area, coarse)
    b, b_ok = relief(target_dem, target_size, (0, 0, target_size[0], target_size[1]), coarse)
    tell(0.2)

    matrix = np.array(start, dtype=np.float64)
    a_to_map = np.array([[coarse, 0, left], [0, coarse, top], [0, 0, 1.0]])
    b_to_map = np.diag([coarse, coarse, 1.0])
    moved, moved_ok = bring(b, b_ok, np.linalg.inv(b_to_map) @ matrix @ a_to_map, a.shape, COARSE_TILES[1])

    total, count = 0.0, 0
    for _, _, surface in surfaces(a, a_ok, moved, moved_ok, COARSE_TILES):
        total = total + surface
        count += 1
    if count < 3:
        raise AutoFitError("The two maps share too little relief to be compared.")

    _, _, _, (px, py) = cv2.minMaxLoc(total / count)
    margin = COARSE_TILES[1]
    local = np.array([[1, 0, (px - margin) * coarse], [0, 1, (py - margin) * coarse], [0, 0, 1.0]])
    matrix = matrix @ local
    tell(0.35)

    # --- a shift for each tile, and the warp they agree on

    a, a_ok = relief(source_dem, source_size, area, fine)
    b, b_ok = relief(target_dem, target_size, (0, 0, target_size[0], target_size[1]), fine)
    a_to_map = np.array([[fine, 0, left], [0, fine, top], [0, 0, 1.0]])
    b_to_map = np.diag([fine, fine, 1.0])
    tell(0.55)

    agreement, error = 0.0, 0.0
    for n, tiles in enumerate(PASSES):

        side, margin, _ = tiles
        moved, moved_ok = bring(b, b_ok, np.linalg.inv(b_to_map) @ matrix @ a_to_map, a.shape, margin)

        points, shifted = [], []
        for x, y, surface in surfaces(a, a_ok, moved, moved_ok, tiles):
            _, best, _, (px, py) = cv2.minMaxLoc(surface)
            if best < MIN_CORRELATION or not (0 < px < 2 * margin and 0 < py < 2 * margin):
                continue
            points.append((x + side / 2.0, y + side / 2.0))
            shifted.append((x + side / 2.0 + px - margin, y + side / 2.0 + py - margin))

        if len(points) < MIN_TILES:
            raise AutoFitError("Too little of the relief of the two maps is alike.")

        # from the first map to where it should be on it, then through the warp found so far
        points = cv2.perspectiveTransform(np.float64(points)[np.newaxis], a_to_map)[0]
        shifted = cv2.perspectiveTransform(np.float64(shifted)[np.newaxis], matrix @ a_to_map)[0]

        # at first only what a photograph can do to a plane piece of paper lying on a table
        tolerance = TOLERANCE * fine * (2.0 if n == 0 else 1.0)
        if n == 0:
            similar, agreed = cv2.estimateAffinePartial2D(points, shifted, method=cv2.RANSAC,
                                                          ransacReprojThreshold=tolerance, maxIters=10000,
                                                          confidence=0.999)
            found = None if similar is None else np.vstack((similar, [0, 0, 1.0]))
        else:
            found, agreed = cv2.findHomography(points, shifted, cv2.RANSAC, tolerance, maxIters=10000, confidence=0.999)

        if found is None:
            raise AutoFitError("No warp fits the relief of the two maps.")

        agreed = agreed.ravel() > 0
        matrix = found
        residual = cv2.perspectiveTransform(points[agreed][np.newaxis], matrix)[0] - shifted[agreed]
        agreement = float(agreed.mean())
        error = float(np.median(np.hypot(residual[:, 0], residual[:, 1])))
        tell(0.55 + 0.45 * (n + 1) / len(PASSES))

    if agreed.sum() < MIN_TILES or agreement < MIN_AGREEMENT:
        raise AutoFitError("The relief of the two maps agrees on too little ({:.0f}% of it).".format(100 * agreement))

    return matrix, agreement, error


def relief(filename, size, area, reduction):
    """
    The relief of a part of a map without its slopes, reduced, and where it is known.
    """

    left, top, right, bottom = area
    shape = (max(1, int(round((bottom - top) / reduction))), max(1, int(round((right - left) / reduction))))

    with rio.open(filename) as dem:
        # a DEM may have other pixels than the map
        fx, fy = dem.width / float(size[0]), dem.height / float(size[1])
        window = rio.windows.Window(left * fx, top * fy, (right - left) * fx, (bottom - top) * fy)
        heights = dem.read(1, window=window, boundless=True, fill_value=np.nan, out_shape=shape).astype(np.float32)
        nodata = dem.nodata

    known = np.isfinite(heights) & (heights > -9000)
    if nodata is not None and np.isfinite(nodata):
        known &= heights != nodata
    if known.sum() < 100:
        return np.zeros(shape, np.float32), known

    heights = np.where(known, heights, 0).astype(np.float32)
    weight = cv2.GaussianBlur(known.astype(np.float32), (0, 0), 12) + 1e-3
    heights = np.where(known, heights - cv2.GaussianBlur(heights, (0, 0), 12) / weight, 0).astype(np.float32)
    heights = cv2.GaussianBlur(heights, (0, 0), 1.2)
    unit = np.percentile(np.abs(heights[known]), 80) + 1e-9

    return np.clip(heights / unit, -3, 3).astype(np.float32), known


def bring(image, known, matrix, shape, margin):
    """
    An image as seen from the other one (matrix goes from the other to it), with a margin around.
    """

    m = matrix @ np.array([[1, 0, -margin], [0, 1, -margin], [0, 0, 1.0]])
    size = (shape[1] + 2 * margin, shape[0] + 2 * margin)
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    moved = cv2.warpPerspective(image, m, size, flags=flags)
    moved_known = cv2.warpPerspective(known.astype(np.uint8), m, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)

    return moved, moved_known > 0


def surfaces(a, a_known, moved, moved_known, tiles):
    """
    For each tile of the first image: its corner, and how alike it is to the other image, all around there.
    """

    side, margin, step = tiles
    for y in range(0, a.shape[0] - side + 1, step):
        for x in range(0, a.shape[1] - side + 1, step):
            if a_known[y:y + side, x:x + side].mean() < 0.9:
                continue
            far = side + 2 * margin
            if moved_known[y:y + far, x:x + far].mean() < 0.8:
                continue
            tile = a[y:y + side, x:x + side]
            if tile.std() < 0.2:
                continue
            yield x, y, cv2.matchTemplate(moved[y:y + far, x:x + far], tile, cv2.TM_CCOEFF_NORMED)
