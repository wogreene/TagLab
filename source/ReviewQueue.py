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
What is left to review of what a tool has made, and where the review has got to. It is kept in the metadata of the map,
so it is saved, and recovered, with the regions it is about.
"""

from PyQt5.QtCore import QRectF

METADATA_KEY = "taglab_review"

# what is reviewed
ALL, OUTLINES, CLASSES, DEAD = "all", "outlines", "classes", "dead"

# small corals are not shown larger than this
MOST_ZOOM = 1.0

# the view is off something when it is zoomed out more than this from where the review put it
LEAST_ZOOM_SHARE = 0.25


def stored(image, tool):
    """
    What a tool has kept with a map.
    """
    metadata = image.metadata if image is not None else None
    data = metadata.get(METADATA_KEY) if isinstance(metadata, dict) else None
    data = data.get(tool) if isinstance(data, dict) else None
    return data if isinstance(data, dict) else {}


def store(image, tool, values):

    # new dictionaries: images without metadata may be sharing one
    metadata = dict(image.metadata) if isinstance(image.metadata, dict) else {}
    data = metadata.get(METADATA_KEY)
    data = dict(data) if isinstance(data, dict) else {}
    if values:
        data[tool] = values
    else:
        data.pop(tool, None)
    if data:
        metadata[METADATA_KEY] = data
    else:
        metadata.pop(METADATA_KEY, None)
    image.metadata = metadata


def inSight(viewer, bbox):
    """
    Whether a box (top, left, width, height) is what the view is on.
    """
    view = viewer.mapToScene(viewer.viewport().rect()).boundingRect()
    box = QRectF(float(bbox[1]), float(bbox[0]), max(1.0, float(bbox[2])), max(1.0, float(bbox[3])))
    if view.isEmpty() or not view.intersects(box):
        return False
    return viewer.zoom_factor >= LEAST_ZOOM_SHARE * viewer.zoomForBox(bbox, most_zoom=MOST_ZOOM)


def placeOf(blob):
    """
    The centre of a region. The ids of deleted regions are given again: this tells the regions apart.
    """
    return [round(float(blob.bbox[1]) + float(blob.bbox[2]) / 2.0, 1),
            round(float(blob.bbox[0]) + float(blob.bbox[3]) / 2.0, 1)]


def isAt(blob, place):
    """
    Whether a region is the one that was at a place; its border may have been edited since.
    """
    x, y = place
    top, left, width, height = [float(v) for v in blob.bbox]
    return left - width / 2.0 <= x <= left + 1.5 * width and top - height / 2.0 <= y <= top + 1.5 * height


class Progress(object):
    """
    How far the review of a list of things that have an id has got.
    """

    def __init__(self):

        self.checked = set()
        self.current = None      # the id of the one being looked at: it is checked when the next one is asked for

    def left(self, items):
        return [item for item in items if item.id not in self.checked]

    def currentOf(self, items):
        return next((item for item in items if item.id == self.current and item.id not in self.checked), None)

    def advance(self, items, in_sight, again=False):
        """
        The next of the items, or None if all of them are checked. The one that was being looked at comes back first
        if the view has left it.

        :param in_sight: function that tells whether the view is on an item
        :param again: when all of them are checked, begin again
        """
        current = self.currentOf(items)
        if current is not None:
            if not in_sight(current):
                return current
            self.checked.add(current.id)

        if again and items and not self.left(items):
            self.checked.difference_update([item.id for item in items])

        left = self.left(items)
        if not left:
            # the last one stays the current one, to go back from
            return None

        # those that come after the current one first
        ids = [item.id for item in items]
        start = ids.index(self.current) if self.current in ids else -1
        after = [item for item in left if ids.index(item.id) > start] if start >= 0 else left
        found = after[0] if after else left[0]
        self.current = found.id
        return found

    def back(self, items):
        """
        The item before the one being looked at, or None. It is no longer checked.
        """
        ids = [item.id for item in items]
        if self.current not in ids:
            return None
        i = ids.index(self.current)
        if self.current not in self.checked:
            if i == 0:
                return None
            i -= 1
        found = items[i]
        self.checked.discard(found.id)
        self.current = found.id
        return found

    def restart(self):
        self.checked = set()
        self.current = None

    def toDict(self):
        return {"checked": sorted(int(i) for i in self.checked),
                "current": int(self.current) if self.current is not None else None}

    def readDict(self, data):
        try:
            self.checked = set(int(i) for i in data.get("checked", []))
            self.current = int(data["current"]) if data.get("current") is not None else None
        except (AttributeError, TypeError, ValueError):
            self.restart()


class PointProgress(Progress):
    """
    How far the review of points has got: their ids are strings, made from where they are.
    """

    def toDict(self):
        return {"checked": sorted(str(i) for i in self.checked),
                "current": str(self.current) if self.current is not None else None}

    def readDict(self, data):
        try:
            self.checked = set(str(i) for i in data.get("checked", []))
            self.current = str(data["current"]) if data.get("current") is not None else None
        except (AttributeError, TypeError, ValueError):
            self.restart()


class ReviewQueue(Progress):
    """
    The regions to review, in order.
    """

    def __init__(self):
        super(ReviewQueue, self).__init__()
        self.places = {}         # id of the region: where it is

    def add(self, blobs):
        """
        More regions to review, after those that are left.
        """
        for blob in blobs:
            self.places.pop(blob.id, None)
            self.places[blob.id] = placeOf(blob)
            self.checked.discard(blob.id)

    def remove(self, ids):
        for id in ids:
            self.places.pop(id, None)
            self.checked.discard(id)

    def dropChecked(self):
        """
        What was reviewed is done with.
        """
        current = self.current if self.current not in self.checked else None
        self.remove(list(self.checked))
        self.checked = set()
        self.current = current

    def present(self, blobs):
        """
        The regions of the queue that are still on the map, in order.
        """
        found = {blob.id: blob for blob in blobs if blob.id in self.places and isAt(blob, self.places[blob.id])}
        return [found[id] for id in self.places if id in found]

    def toDict(self):
        data = super(ReviewQueue, self).toDict()
        data["regions"] = [[int(id)] + place for id, place in self.places.items()]
        return data

    def readDict(self, data):
        super(ReviewQueue, self).readDict(data)
        try:
            self.places = {int(id): [float(x), float(y)] for id, x, y in data.get("regions", [])}
        except (AttributeError, TypeError, ValueError):
            self.places = {}
            self.restart()
