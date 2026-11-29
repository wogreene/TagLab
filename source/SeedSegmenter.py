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
Outline a colony again from its outline at another timepoint: its size is known and so is, more or less, its place.

The way the network takes to it also tells whether it is still alive: it latches on to a living colony with confidence
and about where the old outline was, and on to anything or nothing where the colony has died. What is left of a
colony that has broken up is looked for in the part of the old outline that the new one does not take.
"""

import cv2
import numpy as np

from source.IsolateSegmenter import IsolatePoint, IsolateSegmenter, MIN_WINDOW_PX

# sides of the windows tried, as a multiple of the length of the colony, and of the width of a possible piece
WINDOWS_SEED = (1.4, 2.0, 3.0)
WINDOWS_PIECE = (1.5, 2.5, 4.0)
MAX_WINDOW_PX = 6000

# a line shorter than this (pixels of the map) says nothing
MIN_LINE_PX = 8

# pieces: how alive the colony must seem (in dead ones everything found was wrong), how many are looked for, how sure
# they must be, how much of them must be in the old outline and off the others, and how wide the place must be (pixels,
# and fraction of the colony's radius)
PIECE_ALIVE = 0.5
MAX_PIECES = 6
PIECE_SCORE = 0.80
PIECE_INSIDE = 0.70
PIECE_SHARED = 0.20
PIECE_MIN_RADIUS = 8.0
PIECE_MIN_FRACTION = 0.12


class SeedPoint(IsolatePoint):
    """
    A colony to outline again: a line along its old outline, which comes with it.
    """

    def __init__(self, blob_id, class_name, contour, holes=()):
        """
        :param contour: the old outline, as points (x, y) of the map to outline
        """

        self.blob_id = blob_id
        self.class_name = class_name

        contour = np.asarray(contour, dtype=np.float64)
        self.left, self.top = [int(v) for v in np.floor(contour.min(axis=0))]
        right, bottom = [int(v) for v in np.ceil(contour.max(axis=0))]

        self.mask = np.zeros((bottom - self.top + 1, right - self.left + 1), np.uint8)
        offset = np.array([self.left, self.top])
        cv2.fillPoly(self.mask, [np.round(contour - offset).astype(np.int32)], 1)
        for hole in holes:
            if len(hole) > 2:
                cv2.fillPoly(self.mask, [np.round(np.asarray(hole) - offset).astype(np.int32)], 0)
        if not self.mask.any():
            self.mask[:] = 1

        self.area = int(self.mask.sum())
        self.pole, ends = poleAndAxis(self.mask, self.left, self.top)
        self.colony_length = max(12.0, float(np.hypot(ends[2] - ends[0], ends[3] - ends[1])))

        if self.colony_length >= MIN_LINE_PX and (ends[0], ends[1]) != (ends[2], ends[3]):
            super(SeedPoint, self).__init__(*ends)
        else:
            super(SeedPoint, self).__init__(*self.pole)

    def center(self):
        # a point that is certainly inside, rather than the middle of the line
        return self.pole


class SizedPoint(IsolatePoint):
    """
    A point in something whose size is known.
    """

    def __init__(self, x, y, size, multiples):
        super(SizedPoint, self).__init__(x, y)
        self.size = size
        self.multiples = multiples


class SeedResult(object):
    """
    What became of a colony.
    """

    def __init__(self, alive, isolate, pieces):

        self.alive = alive        # estimated probability that it is
        self.isolate = isolate    # its new outline, or None
        self.pieces = pieces      # outlines of further pieces of it

    @property
    def score(self):
        return self.isolate.score if self.isolate is not None else -1.0


class SeedSegmenter(IsolateSegmenter):

    def windows(self, point):

        if isinstance(point, SeedPoint):
            sides = [point.colony_length * k for k in WINDOWS_SEED]
        elif isinstance(point, SizedPoint):
            sides = [point.size * k for k in point.multiples]
        else:
            return super(SeedSegmenter, self).windows(point)

        return sorted(set(min(MAX_WINDOW_PX, max(MIN_WINDOW_PX, int(round(side)))) for side in sides))

    def segment(self, crop, box, point, negatives):

        if not isinstance(point, SeedPoint):
            return super(SeedSegmenter, self).segment(crop, box, point, negatives)

        # with points along the colony, and with one only, as it may have shrunk
        single = SizedPoint(point.pole[0], point.pole[1], point.colony_length, WINDOWS_SEED)
        tried = []
        for seed in (point, single):
            for candidate in self.candidates(crop, box, seed, negatives):
                candidate["score"] = 0.0
                isolate = self.isolate(candidate)
                if isolate is None:
                    continue
                measures = self.compare(candidate, isolate, point)
                isolate.score = measures["score"]
                tried.append((measures, isolate))

        if not tried:
            return SeedResult(0.0, None, [])

        measures, isolate = max(tried, key=lambda t: t[0]["score"])
        alive = aliveProbability(measures)

        pieces = self.pieces(crop, box, point, negatives, isolate) if alive >= PIECE_ALIVE else []

        return SeedResult(alive, isolate, pieces)

    def compare(self, candidate, isolate, seed):
        """
        How a candidate compares with the old outline, and how good it is expected to be (its overlap, IoU, with the
        outline drawn by hand).
        """

        area = float(isolate.mask.sum())
        shared = float(sharedPixels(isolate, seed.mask, seed.left, seed.top))
        ratio = np.log(max(area / seed.area, 1e-3))

        measures = {"confidence": candidate["confidence"], "agree": candidate["agree"],
                    "old": shared / (area + seed.area - shared), "inside": shared / area,
                    "big": max(0.0, ratio), "small": max(0.0, -ratio)}

        measures["score"] = SCORE["constant"] + SCORE["agree"] * candidate["agree"] \
            + SCORE["confidence"] * candidate["confidence"] + SCORE["border"] * candidate["border"] \
            + SCORE["old"] * measures["old"]

        return measures

    def pieces(self, crop, box, seed, negatives, isolate):
        """
        Further pieces of the colony, in what its new outline leaves of the old one.
        """

        taken = np.zeros_like(seed.mask)
        tried = np.zeros_like(seed.mask)
        paintInto(taken, seed.left, seed.top, isolate)

        radius = np.sqrt(seed.area / np.pi)
        smallest = max(PIECE_MIN_RADIUS, PIECE_MIN_FRACTION * radius)

        found = []
        known = [seed.pole]
        for _ in range(MAX_PIECES):

            # the widest place left
            rest = ((seed.mask > 0) & (taken == 0) & (tried == 0)).astype(np.uint8)
            inside = cv2.distanceTransform(np.pad(rest, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
            width = float(inside.max())
            if width < smallest:
                break
            row, column = np.unravel_index(inside.argmax(), inside.shape)
            cv2.circle(tried, (int(column), int(row)), int(max(6, width * 0.9)), 1, -1)

            x, y = float(column + seed.left), float(row + seed.top)
            point = SizedPoint(x, y, max(24.0, 2 * width), WINDOWS_PIECE)
            candidates = self.candidates(crop, box, point, known + negatives)
            if not candidates:
                continue
            for candidate in candidates:
                candidate["score"] = self.score(candidate, point)
            best = max(candidates, key=lambda candidate: candidate["score"])
            if best["score"] < PIECE_SCORE:
                continue

            piece = self.isolate(best)
            if piece is None:
                continue
            area = float(piece.mask.sum())
            if sharedPixels(piece, seed.mask, seed.left, seed.top) < PIECE_INSIDE * area:
                continue
            if sharedPixels(piece, taken, seed.left, seed.top) > PIECE_SHARED * area:
                continue

            paintInto(taken, seed.left, seed.top, piece)
            known.append((x, y))
            found.append(piece)

        return found


# The expected overlap (IoU) with the outline drawn by hand, and the log odds of the colony being alive, fitted on the
# colonies of two reefs outlined before and after a mass mortality.
SCORE = {"constant": -1.155, "agree": 0.264, "confidence": 1.686, "border": -0.379, "old": 0.347}
ALIVE = {"constant": -6.338, "score": 5.95, "old": 0.977, "confidence": 3.261, "agree": -0.615, "small": 0.187, "big": 0.086}


def aliveProbability(measures):

    odds = ALIVE["constant"] + sum(ALIVE[key] * measures[key]
                                   for key in ("score", "old", "confidence", "agree", "small", "big"))
    return float(1.0 / (1.0 + np.exp(-np.clip(odds, -30, 30))))


def poleAndAxis(mask, left, top):
    """
    The point of a mask that is farthest from its border, and the line through it along the mask:
    (x, y), (x, y, x2, y2).
    """

    inside = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    row, column = np.unravel_index(inside.argmax(), inside.shape)

    rows, columns = np.nonzero(mask)
    spread = np.stack((columns - columns.mean(), rows - rows.mean()))
    direction = np.linalg.eigh(spread @ spread.T)[1][:, -1]

    ends = []
    for sign in (1, -1):
        t = 0
        while True:
            x, y = int(column + sign * t * direction[0]), int(row + sign * t * direction[1])
            if not (0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x]):
                break
            t += 1
        t *= 0.9
        ends += [float(column + sign * t * direction[0] + left), float(row + sign * t * direction[1] + top)]

    return (float(column + left), float(row + top)), tuple(ends)


def overlapWindows(isolate, mask, left, top):
    """
    The slices of an outline and of a mask that are on the same place, or None.
    """

    x0, y0 = max(isolate.left, left), max(isolate.top, top)
    x1 = min(isolate.left + isolate.mask.shape[1], left + mask.shape[1])
    y1 = min(isolate.top + isolate.mask.shape[0], top + mask.shape[0])
    if x1 <= x0 or y1 <= y0:
        return None

    return (slice(y0 - isolate.top, y1 - isolate.top), slice(x0 - isolate.left, x1 - isolate.left)), \
           (slice(y0 - top, y1 - top), slice(x0 - left, x1 - left))


def sharedPixels(isolate, mask, left, top):

    windows = overlapWindows(isolate, mask, left, top)
    if windows is None:
        return 0
    return int(np.count_nonzero(isolate.mask[windows[0]] & (mask[windows[1]] > 0)))


def paintInto(mask, left, top, isolate):

    windows = overlapWindows(isolate, mask, left, top)
    if windows is not None:
        mask[windows[1]] |= isolate.mask[windows[0]].astype(mask.dtype)
