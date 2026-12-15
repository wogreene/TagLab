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
Outline one coral from one point, with the network of the positive/negative clicks tool.

Corals range from a couple of centimetres to metres, and what the network finds depends on how much of the map it is
shown: too little and a large coral is cut off, too much and a small one is lost in its surroundings. So the point is
tried in windows of several sizes. What is found in each is then segmented again, zoomed in on it and with a second
point inside it, as a second click does in the clicks tool. The result to keep is the one that the others agree with
and that the network is surest of; that score also tells how far it can be trusted.

Everything here was measured on 900 corals outlined by hand on six plots.
"""

import cv2
import numpy as np
import torch
from scipy import ndimage as ndi

# side of the image the network is shown
NETWORK_SIZE = 448

# sides of the windows tried around a point, in mm
WINDOWS_MM = (96.0, 144.0, 216.0, 324.0, 486.0, 729.0)

# sides of the windows tried around a dragged line, as a multiple of its length
WINDOWS_LINE = (1.4, 2.0, 3.0)

# side of the smallest window, and of the smallest zoomed one, in pixels of the map
MIN_WINDOW_PX = 96

# a zoomed window is this much larger than what was found
ZOOM_MARGIN = 1.4

# a piece of map larger than this is read at reduced resolution (it only happens with large dragged lines)
MAX_CROP_PX = 2400

# how many other points and regions are pointed out to the network as not being part of the coral
MAX_NEGATIVES = 10

# a candidate smaller than this (pixels of the network) is not one
MIN_CANDIDATE_PX = 12


class IsolatePoint(object):
    """
    A coral to outline: a point inside it, or a line dragged across it, which also tells its size.
    """

    def __init__(self, x, y, x2=None, y2=None):

        self.x = float(x)
        self.y = float(y)
        self.x2 = None if x2 is None else float(x2)
        self.y2 = None if y2 is None else float(y2)

    def isLine(self):
        return self.x2 is not None

    def isStroke(self):
        return False

    def polyline(self):
        """
        The points it is drawn through.
        """
        return [(self.x, self.y), (self.x2, self.y2)] if self.isLine() else [(self.x, self.y)]

    def middle(self):
        """
        The middle of the windows it is outlined in.
        """
        return self.center()

    def length(self):
        return float(np.hypot(self.x2 - self.x, self.y2 - self.y)) if self.isLine() else 0.0

    def center(self):
        if self.isLine():
            return (self.x + self.x2) / 2.0, (self.y + self.y2) / 2.0
        return self.x, self.y

    def along(self, fractions):
        """
        The points of the line at the given fractions of its length (the point itself, if it is not a line).
        """
        if not self.isLine():
            return [(self.x, self.y)]
        return [(self.x + f * (self.x2 - self.x), self.y + f * (self.y2 - self.y)) for f in fractions]

    def clicks(self):
        """
        The positive clicks it stands for. The ends of a line are drawn near the border, so they are not used.
        """
        return self.along((0.5, 0.25, 0.75))

    def toList(self):
        return [self.x, self.y, self.x2, self.y2] if self.isLine() else [self.x, self.y]


class StrokePoint(IsolatePoint):
    """
    A coral to outline: a stroke painted along it, for those a straight line does not fit, such as a crescent, whose
    middle is out of the coral. It is outlined from the point halfway along the stroke, which is on the coral, with
    clicks spread along it, in windows the size of its span around the middle of what it covers.
    """

    # the positive clicks, as fractions of its length; the ends are drawn near the border, so they are not used
    CLICKS = (0.5, 0.3, 0.7, 0.12, 0.88)

    def __init__(self, points):

        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        self.points = points
        steps = np.hypot(*np.diff(points, axis=0).T) if len(points) > 1 else np.zeros(0)
        self.distances = np.concatenate(([0.0], np.cumsum(steps)))
        super(StrokePoint, self).__init__(points[0, 0], points[0, 1], points[-1, 0], points[-1, 1])

        # the longest distance between two of its points
        sample = points[np.linspace(0, len(points) - 1, min(len(points), 96)).round().astype(int)]
        d = sample[:, None, :] - sample[None, :, :]
        self.span = float(np.sqrt((d ** 2).sum(axis=2)).max()) if len(sample) > 1 else 0.0

    def isStroke(self):
        return True

    def length(self):
        return self.span

    def at(self, fraction):
        total = self.distances[-1]
        if total <= 0.0:
            return float(self.points[0, 0]), float(self.points[0, 1])
        d = min(max(fraction, 0.0), 1.0) * total
        return float(np.interp(d, self.distances, self.points[:, 0])), \
            float(np.interp(d, self.distances, self.points[:, 1]))

    def along(self, fractions):
        return [self.at(f) for f in fractions]

    def center(self):
        return self.at(0.5)

    def middle(self):
        low, high = self.points.min(axis=0), self.points.max(axis=0)
        return float(low[0] + high[0]) / 2.0, float(low[1] + high[1]) / 2.0

    def clicks(self):
        return self.along(self.CLICKS)

    def polyline(self):
        return [(float(x), float(y)) for x, y in self.points]

    def toList(self):
        return [[float(x), float(y)] for x, y in self.points]


def pointFromList(values):
    """
    A point as written by toList: [x, y], [x, y, x2, y2], or the points of a stroke, [[x, y], ...].
    """
    if values and isinstance(values[0], (list, tuple)):
        return StrokePoint(values)
    return IsolatePoint(*values)


class Isolate(object):
    """
    An outline found: a mask in pixels of the map, whose top left corner is at (left, top).
    """

    def __init__(self, mask, left, top, score):

        self.mask = mask
        self.left = left
        self.top = top
        self.score = score


class IsolateSegmenter(object):

    def __init__(self, network, device, pixel_size):
        """
        :param network: the RITM network, already on the device
        :param pixel_size: mm per pixel of the map
        """

        self.network = network
        self.device = device
        self.pixel_size = pixel_size if pixel_size > 0 else 1.0

    # ------------------------------------------------------------------ the windows

    def windows(self, point):

        if point.isLine():
            sides = [point.length() * k for k in WINDOWS_LINE]
        else:
            sides = [mm / self.pixel_size for mm in WINDOWS_MM]

        return sorted(set(max(MIN_WINDOW_PX, int(round(side))) for side in sides))

    def cropBox(self, point):
        """
        The square of the map needed to outline the given coral, as (left, top, side) in pixels of the map.
        """

        cx, cy = point.middle()
        side = self.windows(point)[-1]
        return int(round(cx - side / 2.0)), int(round(cy - side / 2.0)), side

    # ------------------------------------------------------------------ the network

    @torch.no_grad()
    def predict(self, images, previous, clicks, mirror):
        """
        Probabilities for a list of images (NETWORK_SIZE x NETWORK_SIZE x 3), with the previous probabilities of each
        and its clicks, a list of (row, column, positive).
        """

        size = NETWORK_SIZE
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().to(self.device) / 255.0
        p = torch.from_numpy(np.stack(previous).astype(np.float32)).unsqueeze(1).to(self.device)
        x = torch.cat((x, p), dim=1)

        most = max(max(sum(1 for c in k if c[2]), sum(1 for c in k if not c[2])) for k in clicks)

        def tensor(mirrored):
            rows = []
            for k in clicks:
                points = [(r, (size - c - 1) if mirrored else c, i, pos) for i, (r, c, pos) in enumerate(k)]
                positive = [q[:3] for q in points if q[3]]
                negative = [q[:3] for q in points if not q[3]]
                rows.append(positive + [(-1, -1, -1)] * (most - len(positive)) +
                            negative + [(-1, -1, -1)] * (most - len(negative)))
            return torch.tensor(rows, dtype=torch.float32, device=self.device)

        logits = self.network(x, tensor(False))["instances"]
        if mirror:
            flipped = self.network(torch.flip(x, dims=[3]), tensor(True))["instances"]
            logits = 0.5 * (logits + torch.flip(flipped, dims=[3]))

        return list(torch.sigmoid(logits)[:, 0].cpu().numpy())

    # ------------------------------------------------------------------ one coral

    def segment(self, crop, box, point, negatives):
        """
        Outline a coral.

        :param crop: the piece of map of cropBox, as an RGB array (it may be at a reduced resolution)
        :param box: the (left, top, side) of the crop
        :param point: the IsolatePoint
        :param negatives: points (x, y) that are not part of it, nearest first
        :returns: an Isolate, or None if nothing was found
        """

        candidates = self.candidates(crop, box, point, negatives)
        if not candidates:
            return None

        for candidate in candidates:
            candidate["score"] = self.score(candidate, point)

        best = max(candidates, key=lambda candidate: candidate["score"])
        return self.isolate(best)

    def candidates(self, crop, box, point, negatives):
        """
        What is found in each window, with what is needed to choose among them.
        """

        size = NETWORK_SIZE
        left, top, side = box
        reduction = side / float(crop.shape[0])    # pixels of the map in a pixel of the crop
        # the windows are around the middle, and what is found is the part at the centre: they differ for a stroke
        mx, my = point.middle()
        cx, cy = point.center()
        empty = np.zeros((size, size), np.float32)

        def look(x0, y0, w):
            """ The window of the map at x0, y0 with side w, as the network sees it. """
            scale = size / float(w)
            s = reduction * scale
            m = np.float32([[s, 0, (left - x0) * scale], [0, s, (top - y0) * scale]])
            if s < 1.0:
                # average the pixels that fall together, as warpAffine would not
                a, b = int(round((x0 - left) / reduction)), int(round((y0 - top) / reduction))
                n = max(1, int(round(w / reduction)))
                cut = np.zeros((n, n, 3), np.uint8)
                xa, ya, xb, yb = max(0, a), max(0, b), min(crop.shape[1], a + n), min(crop.shape[0], b + n)
                if xb > xa and yb > ya:
                    cut[ya - b:yb - b, xa - a:xb - a] = crop[ya:yb, xa:xb]
                return cv2.resize(cut, (size, size), interpolation=cv2.INTER_AREA)
            return cv2.warpAffine(crop, m, (size, size), flags=cv2.INTER_LINEAR)

        def place(points, x0, y0, w, positive):
            k = size / float(w)
            placed = [((y - y0) * k, (x - x0) * k, positive) for x, y in points]
            return [c for c in placed if 0 <= c[0] < size and 0 <= c[1] < size]

        # --- first look, in every window

        images, clicks, frames = [], [], []
        for w in self.windows(point):
            x0, y0 = mx - w / 2.0, my - w / 2.0
            positive = place(point.clicks(), x0, y0, w, True)
            if not positive or not place([(cx, cy)], x0, y0, w, True):
                continue
            images.append(look(x0, y0, w))
            clicks.append(positive + place(negatives, x0, y0, w, False)[:MAX_NEGATIVES])
            frames.append((x0, y0, float(w)))

        if not images:
            return []

        first = self.predict(images, [empty] * len(images), clicks, mirror=False)

        # --- second look, zoomed in on what was found

        images, previous, clicks, zoomed = [], [], [], []
        for probability, (x0, y0, w) in zip(first, frames):

            row, column, _ = place([(cx, cy)], x0, y0, w, True)[0]
            mask = componentAt(probability > 0.5, row, column)
            rows, columns = np.nonzero(mask)
            if len(rows) < MIN_CANDIDATE_PX:
                continue

            k = w / size
            xa, xb = columns.min() * k + x0, (columns.max() + 1) * k + x0
            ya, yb = rows.min() * k + y0, (rows.max() + 1) * k + y0
            for x, y in point.polyline():
                xa, xb, ya, yb = min(xa, x), max(xb, x), min(ya, y), max(yb, y)

            zw = max(MIN_WINDOW_PX, max(xb - xa, yb - ya) * ZOOM_MARGIN)
            zx, zy = (xa + xb - zw) / 2.0, (ya + yb - zw) / 2.0

            row2, column2 = secondPoint(mask, row, column)
            inside = point.clicks() + [(column2 * k + x0, row2 * k + y0)]

            images.append(look(zx, zy, zw))
            m = np.float32([[w / zw, 0, (x0 - zx) * size / zw], [0, w / zw, (y0 - zy) * size / zw]])
            previous.append(cv2.warpAffine(probability, m, (size, size), flags=cv2.INTER_LINEAR))
            clicks.append(place(inside, zx, zy, zw, True) + place(negatives, zx, zy, zw, False)[:MAX_NEGATIVES])
            zoomed.append((zx, zy, zw, w, borderFraction(mask)))

        if not images:
            return []

        second = self.predict(images, previous, clicks, mirror=True)

        # --- the candidates

        candidates = []
        for probability, (zx, zy, zw, w, border) in zip(second, zoomed):

            k = size / zw
            row, column = (cy - zy) * k, (cx - zx) * k
            mask = ndi.binary_fill_holes(componentAt(probability > 0.5, row, column))
            pixels = int(mask.sum())
            if pixels < MIN_CANDIDATE_PX:
                continue

            others = 0
            for r, c, _ in place(negatives, zx, zy, zw, False):
                if mask[int(r), int(c)]:
                    others += 1

            line = place(point.along(np.linspace(0.0, 1.0, 21)), zx, zy, zw, True)
            covered = np.mean([mask[int(r), int(c)] for r, c, _ in line]) if line else 0.0

            candidates.append({"probability": probability, "mask": mask, "frame": (zx, zy, zw), "window": w,
                               "area": pixels / (k * k), "confidence": float(probability[mask].mean()),
                               "border": border, "border2": borderFraction(mask), "others": others,
                               "covered": float(covered), "pixel": (row, column)})

        agreement(candidates)
        return candidates

    def score(self, candidate, point):
        """
        How good a candidate is expected to be: an estimate of its overlap (IoU) with the outline drawn by hand,
        fitted on 900 corals.
        """

        if point.isLine():
            return -1.205 + 0.238 * candidate["agree"] + 0.989 * candidate["confidence"] \
                - 2.781 * candidate["border2"] - 0.627 * candidate["border"] + 0.997 * candidate["covered"]

        return -0.766 + 0.638 * candidate["agree"] + 1.269 * candidate["confidence"] \
            - 0.395 * candidate["border2"] - 0.436 * candidate["border"] - 0.036 * candidate["others"]

    def isolate(self, candidate):
        """
        The candidate as a mask in pixels of the map.
        """

        x0, y0, w = candidate["frame"]
        size = NETWORK_SIZE
        left, top = int(np.floor(x0)), int(np.floor(y0))
        n = int(np.ceil(w)) + 1
        k = w / size
        m = np.float32([[k, 0, x0 - left], [0, k, y0 - top]])

        # the probabilities are enlarged rather than the mask, for a smooth border
        big = cv2.warpAffine(candidate["probability"], m, (n, n), flags=cv2.INTER_LINEAR)
        row, column = candidate["pixel"]
        mask = ndi.binary_fill_holes(componentAt(big > 0.5, row * k, column * k))

        rows, columns = np.nonzero(mask)
        if len(rows) == 0:
            return None
        a, b, c, d = rows.min(), rows.max() + 1, columns.min(), columns.max() + 1

        return Isolate(mask[a:b, c:d], left + int(c), top + int(a), float(candidate["score"]))


def componentAt(mask, row, column):
    """
    The connected part of a mask at a given pixel, or the nearest one.
    """

    count, labels = cv2.connectedComponents(mask.astype(np.uint8))
    if count < 2:
        return np.zeros(mask.shape, dtype=bool)

    row = int(min(max(row, 0), mask.shape[0] - 1))
    column = int(min(max(column, 0), mask.shape[1] - 1))
    label = labels[row, column]
    if label == 0:
        rows, columns = np.nonzero(labels)
        nearest = ((rows - row) ** 2 + (columns - column) ** 2).argmin()
        label = labels[rows[nearest], columns[nearest]]

    return labels == label


def secondPoint(mask, row, column):
    """
    Where to click again: well inside the mask and away from the first point.
    """

    inside = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    rows, columns = np.ogrid[:mask.shape[0], :mask.shape[1]]
    away = np.hypot(rows - row, columns - column) / 2.0

    return np.unravel_index(np.minimum(inside, away).argmax(), mask.shape)


def borderFraction(mask):
    """
    How much of the border of the image a mask takes: it was probably cut off there.
    """

    return float(np.concatenate((mask[0], mask[-1], mask[:, 0], mask[:, -1])).mean())


def agreement(candidates):
    """
    Give each candidate its average overlap (IoU) with the others.
    """

    n = len(candidates)
    for candidate in candidates:
        candidate["agree"] = 0.0
    if n < 2:
        return

    # all on one grid that holds them, fine enough for the smallest
    x0 = min(c["frame"][0] for c in candidates)
    y0 = min(c["frame"][1] for c in candidates)
    x1 = max(c["frame"][0] + c["frame"][2] for c in candidates)
    y1 = max(c["frame"][1] + c["frame"][2] for c in candidates)
    smallest = min(c["frame"][2] for c in candidates)
    step = max(smallest / 128.0, max(x1 - x0, y1 - y0) / 2048.0)
    shape = (int(np.ceil((x1 - x0) / step)) + 1, int(np.ceil((y1 - y0) / step)) + 1)

    masks = []
    for c in candidates:
        x, y, w = c["frame"]
        k = w / NETWORK_SIZE / step
        m = np.float32([[k, 0, (x - x0) / step], [0, k, (y - y0) / step]])
        masks.append(cv2.warpAffine(c["mask"].astype(np.uint8), m, shape, flags=cv2.INTER_NEAREST) > 0)

    areas = [int(m.sum()) for m in masks]
    total = np.zeros(n)
    for a in range(n):
        for b in range(a + 1, n):
            shared = int((masks[a] & masks[b]).sum())
            overlap = shared / float(max(1, areas[a] + areas[b] - shared))
            total[a] += overlap
            total[b] += overlap

    for candidate, value in zip(candidates, total):
        candidate["agree"] = float(value / (n - 1))
