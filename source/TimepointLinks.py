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
Which regions of a map are the colonies outlined on an earlier one: those that are on them, and those that are near enough
to be what is left of them.

The maps are expected to be aligned, as after co-registration; what alignment is left is found from the regions
themselves. A region of the new map is linked with an old one that it lies mostly on, or that lies mostly on it (a colony
that has grown); several regions with one old one when a colony has broken up, and the other way when colonies have grown
together. A region on none is linked with the nearest one within a short distance: partial mortality leaves pieces of
living tissue next to where the outline of the colony was.
"""

import cv2
import numpy as np

# a region lies on another when this share of it does
SHARE = 0.30

# an old region and a new one apart by less than this (mm) can be the same colony, if the new one is not much larger,
# lies mostly by the old outline, and the old colony has lost some of its tissue: otherwise it is a colony next to it
NEAR_MM = 20.0
NEAR_LARGER = 1.5
NEAR_ALONG = 0.6
NEAR_LOST = 0.75

# the old regions looked at around a new one (mm)
SEARCH_MM = 60.0

# the global shift is looked for on images of the regions at this resolution (mm)
SHIFT_MM = 4.0
MAX_SHIFT_MM = 250.0


class OldRegion(object):
    """
    A region of the earlier map, where it is on the new one.
    """

    def __init__(self, blob, matrix):

        self.blob = blob
        self.id = blob.id
        self.class_name = blob.class_name

        def placed(points):
            points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
            return cv2.perspectiveTransform(points.reshape(1, -1, 2), matrix)[0]

        self.contour = placed(blob.contour)
        self.holes = [placed(hole) for hole in blob.inner_contours if len(hole) > 2]
        left, top = np.floor(self.contour.min(axis=0)).astype(int)
        right, bottom = np.ceil(self.contour.max(axis=0)).astype(int) + 1
        self.box = [int(top), int(left), int(right - left), int(bottom - top)]
        self.area = float(cv2.contourArea(self.contour.astype(np.float32)))

    def paint(self, image, left, top, value=1, scale=1.0):
        """
        Paint it on an image whose corner is at (left, top) of the map, at the given scale.
        """
        outer = [np.round((self.contour - [left, top]) * scale).astype(np.int32)]
        cv2.fillPoly(image, outer, value)
        if self.holes:
            cv2.fillPoly(image, [np.round((h - [left, top]) * scale).astype(np.int32) for h in self.holes], 0)


class Link(object):

    def __init__(self, old, new, kind, overlap, gap):
        self.old = old            # OldRegion
        self.new = new            # region of the new map
        self.kind = kind          # "on" or "near"
        self.overlap = overlap    # share of the new region on the old one
        self.gap = gap            # mm between them
        self.rival = None         # for one that is near: mm to the next nearest old region, if any is near too


def maskOf(blob):
    return blob.getMask().astype(np.uint8)


def globalShift(olds, news, area, pixel_size):
    """
    What is left of the misalignment of two maps, as (dx, dy) in pixels of the new one, from their regions within an area
    (top, left, width, height). Zero if there is no telling.
    """
    top, left, width, height = area
    scale = pixel_size / SHIFT_MM
    w, h = max(8, int(width * scale) + 1), max(8, int(height * scale) + 1)
    a, b = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for old in olds:
        old.paint(a, left, top, 1, scale)
    for blob in news:
        mask = cv2.resize(maskOf(blob), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        y, x = int((blob.bbox[0] - top) * scale), int((blob.bbox[1] - left) * scale)
        y0, x0, y1, x1 = max(0, y), max(0, x), min(h, y + mask.shape[0]), min(w, x + mask.shape[1])
        if y1 > y0 and x1 > x0:
            b[y0:y1, x0:x1] = np.maximum(b[y0:y1, x0:x1], mask[y0 - y:y1 - y, x0 - x:x1 - x])
    if a.sum() < 20 or b.sum() < 20:
        return 0.0, 0.0
    window = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(a, b, window)
    dx, dy = dx / scale, dy / scale
    if response < 0.05 or np.hypot(dx, dy) * pixel_size > MAX_SHIFT_MM:
        return 0.0, 0.0
    return float(dx), float(dy)


def findLinks(olds, news, pixel_size, share=SHARE, near_mm=NEAR_MM, larger=NEAR_LARGER):
    """
    The links between the old regions (OldRegion, already where they are on the new map) and the new ones.
    """
    search = int(round(max(SEARCH_MM, 2 * near_mm) / pixel_size))
    near = near_mm / pixel_size

    # the old regions, by cells of the map, to find those around a new one quickly
    cell = 512
    cells = {}
    for i, old in enumerate(olds):
        top, left, width, height = old.box
        for cx in range((left - search) // cell, (left + width + search) // cell + 1):
            for cy in range((top - search) // cell, (top + height + search) // cell + 1):
                cells.setdefault((cx, cy), []).append(i)

    links = []
    for new in news:
        top, left, width, height = [int(v) for v in new.bbox]
        candidates = set()
        for cx in range(left // cell, (left + width) // cell + 1):
            for cy in range(top // cell, (top + height) // cell + 1):
                candidates.update(cells.get((cx, cy), []))
        if not candidates:
            continue

        # a window around the new region, with room for those near it
        wl, wt = left - search, top - search
        ww, wh = width + 2 * search, height + 2 * search
        mine = np.zeros((wh, ww), np.uint8)
        mine[search:search + height, search:search + width] = maskOf(new)
        area_new = float(mine.sum())
        distance = cv2.distanceTransform(1 - mine, cv2.DIST_L2, 3)

        found, closest, gaps = [], None, []
        for i in candidates:
            old = olds[i]
            ot, ol, ow, oh = old.box
            if ol > wl + ww or ot > wt + wh or ol + ow < wl or ot + oh < wt:
                continue
            theirs = np.zeros((wh, ww), np.uint8)
            old.paint(theirs, wl, wt)
            painted = float(theirs.sum())
            if painted == 0:
                continue
            shared = float((theirs & mine).sum())
            if shared > 0:
                # the share of the old one is of all of it, not only of what is in the window
                on_new, on_old = shared / area_new, shared / max(old.area, painted)
                if on_new >= share or on_old >= share:
                    found.append(Link(old, new, "on", on_new, 0.0))
                    continue
            gap = float(distance[theirs > 0].min()) if shared == 0 else 0.0
            if gap <= near and area_new <= larger * max(old.area, painted):
                gaps.append(gap * pixel_size)
                if closest is None or gap < closest.gap / pixel_size:
                    closest = Link(old, new, "near", shared / area_new, gap * pixel_size)

        if found:
            links += found
        elif closest is not None:
            gaps.sort()
            closest.rival = gaps[1] if len(gaps) > 1 else None
            theirs = np.zeros((wh, ww), np.uint8)
            closest.old.paint(theirs, wl, wt)
            away = cv2.distanceTransform(1 - theirs, cv2.DIST_L2, 3)
            closest.along = float((away[mine > 0] <= near).mean())
            if closest.along >= NEAR_ALONG:
                links.append(closest)

    # what of each old colony is still there, on the regions that lie on it
    covered = {}
    for link in links:
        if link.kind == "on":
            covered[id(link.old)] = covered.get(id(link.old), 0.0) + link.overlap * float(link.new.area)
    return [link for link in links
            if link.kind == "on" or covered.get(id(link.old), 0.0) < NEAR_LOST * max(1.0, link.old.area)]


def classFromLinks(links):
    """
    The class the old regions linked with a new one say it is: that of the old one it is most on, or None if they have no
    class.
    """
    best = None
    for link in links:
        if link.old.class_name in ("Empty", "Unidentified_coral"):
            continue
        key = (link.kind == "on", link.overlap, -link.gap)
        if best is None or key > best[0]:
            best = (key, link.old.class_name)
    return best[1] if best is not None else None
