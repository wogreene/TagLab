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
Going over an area of a map without leaving anything out: the cells it is divided into, which of them are done, and
what has been looked at, and how closely.
"""

import base64
import zlib

import cv2
import numpy as np

TODO, DONE, FLAGGED, BLANK = 0, 1, 2, 3

# no more cells than this
MAX_CELLS = 5000

# tiles along a side of a cell, for what has been looked at
TILES_PER_CELL = 5

# a cell is blank, and left out, if at least this much of it has no imagery
BLANK_SHARE = 0.98


class Frame(object):
    """
    A rectangle, possibly rotated, and the coordinates (u, v) inside it, from its first corner.
    """

    def __init__(self, corners):
        """
        :param corners: the four corners, in order: the first side is u, the second v
        """
        self.corners = np.array(corners, dtype=np.float64).reshape(4, 2)
        side_u = self.corners[1] - self.corners[0]
        side_v = self.corners[3] - self.corners[0]
        self.width = max(1e-6, float(np.hypot(*side_u)))
        self.height = max(1e-6, float(np.hypot(*side_v)))
        self.u = side_u / self.width
        self.v = side_v / self.height

    def toMap(self, u, v):
        """
        The points of the map at the given coordinates, as an N x 2 array.
        """
        u, v = np.asarray(u, dtype=np.float64).reshape(-1, 1), np.asarray(v, dtype=np.float64).reshape(-1, 1)
        return self.corners[0] + u * self.u + v * self.v

    def fromMap(self, points):
        d = np.asarray(points, dtype=np.float64).reshape(-1, 2) - self.corners[0]
        return d @ self.u, d @ self.v


class Sweep(object):
    """
    The cells an area is divided into, gone through one row after the other, back and forth.
    """

    def __init__(self, corners, cell):
        """
        :param corners: the corners of the area, in pixels of the map
        :param cell: the side of the cells, in pixels; they are adjusted to fill the area exactly
        """
        self.frame = Frame(corners)
        self.requested = float(cell)

        cell = max(1.0, float(cell))
        while np.ceil(self.frame.width / cell) * np.ceil(self.frame.height / cell) > MAX_CELLS:
            cell *= 1.1
        self.columns = max(1, int(round(self.frame.width / cell)))
        self.rows = max(1, int(round(self.frame.height / cell)))
        self.cell_width = self.frame.width / self.columns
        self.cell_height = self.frame.height / self.rows

        self.states = np.zeros((self.rows, self.columns), np.uint8)
        self.current = 0

    # ------------------------------------------------------------------ cells

    def __len__(self):
        return self.rows * self.columns

    def place(self, index):
        """
        Row and column of the cell that comes at the given point of the way.
        """
        row, column = divmod(index, self.columns)
        if row % 2:
            column = self.columns - 1 - column
        return row, column

    def indexOf(self, row, column):
        return row * self.columns + (self.columns - 1 - column if row % 2 else column)

    def state(self, index):
        return int(self.states[self.place(index)])

    def setState(self, index, state):
        self.states[self.place(index)] = state

    def polygon(self, index):
        row, column = self.place(index)
        u = np.array([column, column + 1, column + 1, column]) * self.cell_width
        v = np.array([row, row, row + 1, row + 1]) * self.cell_height
        return self.frame.toMap(u, v)

    def center(self, index):
        return self.polygon(index).mean(axis=0)

    def box(self, index):
        """
        The box around a cell: (top, left, width, height).
        """
        left, top = self.polygon(index).min(axis=0)
        right, bottom = self.polygon(index).max(axis=0)
        return top, left, right - left, bottom - top

    def cellAt(self, x, y):
        """
        The cell a point is in, or None.
        """
        u, v = self.frame.fromMap([(x, y)])
        column, row = int(np.floor(u[0] / self.cell_width)), int(np.floor(v[0] / self.cell_height))
        if 0 <= row < self.rows and 0 <= column < self.columns:
            return self.indexOf(row, column)
        return None

    def contains(self, index, points):
        """
        Which points are in a cell.
        """
        if len(points) == 0:
            return np.zeros(0, dtype=bool)
        row, column = self.place(index)
        u, v = self.frame.fromMap(points)
        return (np.floor(u / self.cell_width) == column) & (np.floor(v / self.cell_height) == row)

    def count(self, state):
        return int((self.states == state).sum())

    # ------------------------------------------------------------------ the way

    def following(self):
        """
        The cell after this one along the way, whatever its state, or None at the end.
        """
        for index in range(self.current + 1, len(self)):
            if self.state(index) != BLANK:
                return index
        return None

    def next(self):
        """
        The next cell that is not done: the next one to do, or else the next one flagged. None if there is none.
        """
        n = len(self)
        for state in (TODO, FLAGGED):
            for step in range(1, n + 1):
                index = (self.current + step) % n
                if index != self.current and self.state(index) == state:
                    return index
        return self.current if self.state(self.current) in (TODO, FLAGGED) else None

    def leave(self, state):
        """
        Mark the current cell and go to the one after it along the way, whatever its state, as Back goes to the one
        before. Returns False at the end of the way.
        """
        if self.state(self.current) != BLANK:
            self.setState(self.current, state)
        following = self.following()
        if following is None:
            return False
        self.go(following)
        return True

    def go(self, index):
        self.current = index

    def back(self):
        """
        Return to the cell before this one along the way, whatever its state: one cell, wherever the sweep was before
        (going back through the cells gone to would return to the first after a jump). Returns False if there is
        none.
        """
        for index in range(self.current - 1, -1, -1):
            if self.state(index) != BLANK:
                self.current = index
                return True
        return False

    def restart(self):
        self.states[self.states != BLANK] = TODO
        self.current = 0
        self.skipBlank()

    def skipBlank(self):
        """
        Stand on a cell that has something in it.
        """
        if self.state(self.current) == BLANK:
            for index in range(len(self)):
                if self.state(index) != BLANK:
                    self.current = index
                    return

    def setBlank(self, has_imagery):
        """
        Leave out the cells without imagery. has_imagery takes points of the map (N x 2) and tells where there is any.
        """
        side = 8
        for index in range(len(self)):
            row, column = self.place(index)
            a, b = np.meshgrid((np.arange(side) + 0.5) / side, (np.arange(side) + 0.5) / side)
            points = self.frame.toMap((column + a.ravel()) * self.cell_width, (row + b.ravel()) * self.cell_height)
            blank = 1.0 - float(np.mean(has_imagery(points))) >= BLANK_SHARE
            state = self.state(index)
            if blank and state == TODO:
                self.setState(index, BLANK)
            elif not blank and state == BLANK:
                self.setState(index, TODO)
        self.skipBlank()

    # ------------------------------------------------------------------ saving

    def toDict(self):
        return {"corners": self.frame.corners.tolist(), "cell": self.requested, "rows": self.rows,
                "columns": self.columns, "states": packed(self.states), "current": self.current}

    @staticmethod
    def fromDict(data):
        """
        A sweep that was saved, or None if it makes no sense.
        """
        try:
            sweep = Sweep(data["corners"], data["cell"])
            states = unpacked(data["states"], (int(data["rows"]), int(data["columns"])))
            if states is None or states.shape != sweep.states.shape or states.max() > BLANK:
                return None
            sweep.states = states
            sweep.current = min(max(0, int(data["current"])), len(sweep) - 1)
            return sweep
        except (KeyError, TypeError, ValueError):
            return None


class Coverage(object):
    """
    How closely each place of an area has been looked at: the largest zoom (in percent) at which it was in view.
    """

    def __init__(self, sweep):

        self.frame = sweep.frame
        self.seen = np.zeros((sweep.rows * TILES_PER_CELL, sweep.columns * TILES_PER_CELL), np.uint8)
        self.blank = np.zeros(self.seen.shape, dtype=bool)
        self.changed = False

        u = (np.arange(self.seen.shape[1]) + 0.5) * self.frame.width / self.seen.shape[1]
        v = (np.arange(self.seen.shape[0]) + 0.5) * self.frame.height / self.seen.shape[0]
        uu, vv = np.meshgrid(u, v)
        self.centers = self.frame.toMap(uu.ravel(), vv.ravel()).reshape(self.seen.shape + (2,))

    def look(self, left, top, right, bottom, zoom):
        """
        A part of the map was in view. Returns True if that is news.
        """
        x, y = self.centers[..., 0], self.centers[..., 1]
        inside = (x >= left) & (x <= right) & (y >= top) & (y <= bottom)
        percent = np.uint8(min(255, max(0, int(round(zoom * 100)))))
        news = inside & (self.seen < percent)
        if not news.any():
            return False
        self.seen[news] = percent
        self.changed = True
        return True

    def setBlank(self, has_imagery):
        self.blank = ~has_imagery(self.centers.reshape(-1, 2)).reshape(self.seen.shape)

    def unseen(self, percent):
        return (self.seen < percent) & ~self.blank

    def share(self, percent):
        """
        How much of the area was looked at that closely.
        """
        some = int((~self.blank).sum())
        return 1.0 - self.unseen(percent).sum() / float(some) if some else 1.0

    def gaps(self, percent):
        """
        The places not looked at that closely, the largest first: boxes (top, left, width, height) of the map, each
        with a point (x, y) of it, as (box, point).
        """
        count, labels, stats, _ = cv2.connectedComponentsWithStats(self.unseen(percent).astype(np.uint8), connectivity=4)
        tile_u, tile_v = self.frame.width / self.seen.shape[1], self.frame.height / self.seen.shape[0]

        boxes = []
        for i in range(1, count):
            c, r, w, h, area = stats[i]
            corners = self.frame.toMap(np.array([c, c + w, c + w, c]) * tile_u, np.array([r, r, r + h, r + h]) * tile_v)
            left, top = corners.min(axis=0)
            right, bottom = corners.max(axis=0)
            # the first tile of it: the box of an irregular place may be mostly outside of it
            first = int(np.argmax(labels.ravel() == i))
            x, y = self.centers.reshape(-1, 2)[first]
            boxes.append((int(area), ((top, left, right - left, bottom - top), (float(x), float(y)))))
        boxes.sort(key=lambda b: -b[0])

        return [gap for _, gap in boxes]

    def reset(self):
        self.seen[:] = 0
        self.changed = True

    def toDict(self):
        return {"corners": self.frame.corners.tolist(), "rows": int(self.seen.shape[0]),
                "columns": int(self.seen.shape[1]), "seen": packed(self.seen)}

    def load(self, data):
        """
        Take what was saved, if it is about the same area.
        """
        try:
            corners = np.array(data["corners"], dtype=np.float64)
            seen = unpacked(data["seen"], (int(data["rows"]), int(data["columns"])))
        except (KeyError, TypeError, ValueError):
            return
        if seen is None or corners.shape != (4, 2) or np.abs(corners - self.frame.corners).max() > 1.0:
            return
        if seen.shape != self.seen.shape:
            seen = cv2.resize(seen, self.seen.shape[::-1], interpolation=cv2.INTER_NEAREST)
        self.seen = seen


def packed(array):
    return base64.b64encode(zlib.compress(array.astype(np.uint8).tobytes())).decode("ascii")


def unpacked(text, shape):

    try:
        raw = zlib.decompress(base64.b64decode(text))
    except (ValueError, TypeError, zlib.error):
        return None
    if len(raw) != shape[0] * shape[1] or min(shape) < 1:
        return None
    return np.frombuffer(raw, np.uint8).reshape(shape).copy()
