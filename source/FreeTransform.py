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
The geometry of a free transform: a rectangle whose corners can be moved, scaled, stretched, rotated and distorted, and
what that does to the points in it.
"""

import cv2
import numpy as np

# the rectangle may not become smaller than this fraction of what it was, on any side
MIN_SCALE = 0.05


class FreeTransform(object):

    def __init__(self, left, top, right, bottom):

        self.base = np.array([[left, top], [right, top], [right, bottom], [left, bottom]], dtype=np.float64)
        self.corners = self.base.copy()

        self.start = None        # the corners when the drag began
        self.history = []        # corners to go back to
        self.future = []

    # ------------------------------------------------------------------ what it does to the points

    def isIdentity(self):
        return bool(np.abs(self.corners - self.base).max() < 1e-6)

    def matrix(self):
        """
        The 3x3 matrix from where things were to where they are now.
        """
        return cv2.getPerspectiveTransform(self.base.astype(np.float32), self.corners.astype(np.float32))

    def apply(self, points):
        """
        Where points (an N x 2 array) go.
        """
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if len(points) == 0 or self.isIdentity():
            return points.copy()

        return cv2.perspectiveTransform(points[np.newaxis], self.matrix())[0]

    def edges(self):
        """
        The middle points of the four sides; side i goes from corner i to the next one.
        """
        return (self.corners + np.roll(self.corners, -1, axis=0)) / 2.0

    def contains(self, x, y):
        return cv2.pointPolygonTest(self.corners.astype(np.float32).reshape(-1, 1, 2), (float(x), float(y)), False) >= 0

    # ------------------------------------------------------------------ dragging

    def begin(self):
        self.start = self.corners.copy()

    def end(self):
        """
        The drag is over: it becomes a step to undo, if it changed anything.
        """
        if self.start is not None and np.abs(self.start - self.corners).max() > 1e-9:
            self.history.append(self.start)
            self.future = []
        self.start = None

    def cancel(self):
        if self.start is not None:
            self.corners = self.start
        self.start = None

    def moveBy(self, dx, dy):
        self.accept(self.start + np.array([dx, dy]))

    def distort(self, corner, x, y):
        """
        Move one corner, the others stay.
        """
        corners = self.start.copy()
        corners[corner] = (x, y)
        self.accept(corners)

    def scale(self, corner, x, y, proportional=True):
        """
        Drag a corner, the opposite one stays.
        """
        anchor = self.start[(corner + 2) % 4]
        pointer = np.array([x, y], dtype=np.float64)

        if proportional:
            arm = self.start[corner] - anchor
            s = float(np.dot(pointer - anchor, arm) / np.dot(arm, arm))
            self.accept(anchor + (self.start - anchor) * s)
            return

        frame = self.frame()
        a = np.linalg.solve(frame, self.start[corner] - anchor)
        b = np.linalg.solve(frame, pointer - anchor)
        if np.abs(a).min() < 1e-9:
            return
        self.stretchInFrame(anchor, frame, b / a)

    def stretch(self, edge, x, y):
        """
        Drag a side, the opposite one stays.
        """
        middles = (self.start + np.roll(self.start, -1, axis=0)) / 2.0
        anchor = middles[(edge + 2) % 4]
        frame = self.frame()
        a = np.linalg.solve(frame, middles[edge] - anchor)
        b = np.linalg.solve(frame, np.array([x, y], dtype=np.float64) - anchor)

        axis = 1 if edge in (0, 2) else 0    # the top and the bottom move vertically, the others horizontally
        if abs(a[axis]) < 1e-9:
            return
        factors = np.ones(2)
        factors[axis] = b[axis] / a[axis]
        self.stretchInFrame(anchor, frame, factors)

    def rotate(self, x0, y0, x, y):
        """
        Turn around the centre, as the pointer goes from (x0, y0) to (x, y).
        """
        center = self.start.mean(axis=0)
        angle = np.arctan2(y - center[1], x - center[0]) - np.arctan2(y0 - center[1], x0 - center[0])
        c, s = np.cos(angle), np.sin(angle)
        self.accept(center + (self.start - center) @ np.array([[c, s], [-s, c]]))

    def frame(self):
        """
        The directions of the sides, as the columns of a matrix (the average of the opposite ones).
        """
        c = self.start
        horizontal = (c[1] - c[0] + c[2] - c[3]) / 2.0
        vertical = (c[3] - c[0] + c[2] - c[1]) / 2.0
        return np.column_stack((horizontal, vertical))

    def stretchInFrame(self, anchor, frame, factors):
        inside = np.linalg.solve(frame, (self.start - anchor).T)
        self.accept(anchor + (frame @ (inside * factors[:, np.newaxis])).T)

    def accept(self, corners):
        """
        Take the new corners, unless they turn the rectangle inside out or squash it flat.
        """
        sides = np.roll(corners, -1, axis=0) - corners
        following = np.roll(sides, -1, axis=0)
        turns = sides[:, 0] * following[:, 1] - sides[:, 1] * following[:, 0]
        shortest = np.hypot(sides[:, 0], sides[:, 1]).min()
        base = np.roll(self.base, -1, axis=0) - self.base

        if np.all(np.isfinite(corners)) and np.all(turns > 0) and \
                shortest > MIN_SCALE * np.hypot(base[:, 0], base[:, 1]).min():
            self.corners = corners

    # ------------------------------------------------------------------ undo

    def undo(self):

        if not self.history:
            return False
        self.future.append(self.corners)
        self.corners = self.history.pop()
        return True

    def redo(self):

        if not self.future:
            return False
        self.history.append(self.corners)
        self.corners = self.future.pop()
        return True

    def place(self, corners):
        """
        Put it somewhere else (which can be undone).
        """
        before = self.corners
        self.accept(np.array(corners, dtype=np.float64))
        if self.corners is not before:
            self.history.append(before)
            self.future = []
            return True
        return False

    def reset(self):
        """
        Back to where it was at first (which can be undone).
        """
        if not self.isIdentity():
            self.history.append(self.corners)
            self.future = []
            self.corners = self.base.copy()
