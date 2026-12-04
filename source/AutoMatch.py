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
The automatic matches between the regions of two timepoints, by where they are rather than by their class: a region is
matched with those it lies on, or that lie on it, and one on none with the nearest within a short gap (what partial
mortality leaves of a colony). What is matched against what it should not be, or not matched where it should be, is
flagged for review:

- the regions matched have different classes: a wrong match, or a wrong class (one in a minority among the fragments of
  a colony is the likely wrong one);
- a region on the later map is matched by nearness only, with another colony about as near;
- a region on the later map is not matched, and is large for a colony that was not there;
- a colony of the earlier map is not matched, where the later map is outlined.
"""

import numpy as np
import pandas as pd

from source import genutils
from source.RegionTransfer import pixel_matrix
from source.TimepointLinks import NEAR_MM, OldRegion, findLinks, globalShift

# what is flagged
CLASSES = "classes"
UNSURE = "unsure"
NEW = "new"
GONE = "gone"

FLAG_NAMES = {CLASSES: "Different classes", UNSURE: "Uncertain match", NEW: "Large new colony", GONE: "Colony not found"}

# a colony not there before is not expected to be larger than this (cm2)
NEW_CM2 = 100.0

# a colony not found is flagged from this size on (cm2): smaller ones die and disappear often
GONE_CM2 = 25.0

# a match by nearness is uncertain when another colony is no more than this much further (mm)
RIVAL_MM = 10.0

# classes that say nothing about the species
NO_CLASS = ("Empty", "Unidentified_coral")


class Flag(object):

    def __init__(self, kind, sources, targets, text, suspect=None):
        self.kind = kind
        self.sources = sorted(sources)   # ids on the source map of the table
        self.targets = sorted(targets)   # ids on the target map
        self.text = text
        self.suspect = suspect           # (is source, id) of the region likely to have the wrong class, if one is

    def toDict(self):
        return {"kind": self.kind, "sources": [int(i) for i in self.sources], "targets": [int(i) for i in self.targets],
                "text": self.text, "suspect": list(self.suspect) if self.suspect else None}

    @staticmethod
    def fromDict(data):
        suspect = data.get("suspect")
        return Flag(data["kind"], data.get("sources", []), data.get("targets", []), data.get("text", ""),
                    tuple(suspect) if suspect else None)


def isEarlier(a, b):
    """Whether the map a is of before b, or is taken as so when there is no telling."""
    da, db = str(a.acquisition_date or ""), str(b.acquisition_date or "")
    return not (da and db and da > db)


def pairsOf(table):
    data = table.data
    both = data[(data['Blob1'] >= 0) & (data['Blob2'] >= 0)]
    return set((int(i), int(j)) for i, j in zip(both['Blob1'], both['Blob2']))


def findPairs(table, near_mm=NEAR_MM):
    """
    The matches of the regions of the two maps of a table by where they are, as {(source id, target id): Link}.
    """
    source, target = table.source, table.target
    forward = isEarlier(source, target)
    old_image, new_image = (source, target) if forward else (target, source)

    matrix = pixel_matrix(old_image, new_image)
    if matrix is None:
        raise ValueError("The two maps do not line up: they have different sizes, and no georeferencing to put "
                         "one on the other.")

    news = list(new_image.annotations.seg_blobs)
    olds = [OldRegion(blob, matrix) for blob in old_image.annotations.seg_blobs]
    if not news or not olds:
        return {}

    boxes = np.array([blob.bbox for blob in news], dtype=np.float64)
    area = [int(boxes[:, 0].min()), int(boxes[:, 1].min()), int((boxes[:, 1] + boxes[:, 2]).max() - boxes[:, 1].min()),
            int((boxes[:, 0] + boxes[:, 3]).max() - boxes[:, 0].min())]
    dx, dy = globalShift(olds, news, area, new_image.pixelSize())
    if dx or dy:
        matrix = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]]) @ matrix
        olds = [OldRegion(blob, matrix) for blob in old_image.annotations.seg_blobs]

    pairs = {}
    for link in findLinks(olds, news, new_image.pixelSize(), near_mm=near_mm):
        key = (link.old.id, link.new.id) if forward else (link.new.id, link.old.id)
        pairs[key] = link
    return pairs


def components(pairs):
    """The groups of regions matched together, as [(source ids, target ids)]."""
    parent = {}

    def root(node):
        while parent.setdefault(node, node) != node:
            parent[node] = parent.get(parent[node], parent[node])
            node = parent[node]
        return node

    for i, j in pairs:
        parent[root(("s", i))] = root(("t", j))

    groups = {}
    for node in list(parent):
        groups.setdefault(root(node), []).append(node)
    return [(set(i for k, i in members if k == "s"), set(i for k, i in members if k == "t"))
            for members in groups.values()]


def rowsOf(table, sources, targets):
    """The rows of the table for a group of regions matched together."""
    get1, get2 = table.source.annotations.blobById, table.target.annotations.blobById
    olds = [b for b in (get1(i) for i in sorted(sources)) if b is not None]
    news = [b for b in (get2(i) for i in sorted(targets)) if b is not None]
    if len(olds) > 1:
        kind = "fuse"
    elif len(news) > 1:
        kind = "split"
    else:
        kind = "none"

    rows = []
    for old in olds:
        for new in news:
            if kind != "none":
                action = "n/s"
            elif old.area > new.area * table.threshold:
                action = "shrink"
            elif old.area < new.area / table.threshold:
                action = "grow"
            else:
                action = "same"
            rows.append([-1, old.id, new.id, table.area_in_sq_cm(old.area, True), table.area_in_sq_cm(new.area, False),
                         old.class_name, action, kind])
    return rows


def matchTable(table, keep=True, near_mm=NEAR_MM):
    """
    Match the regions of the two maps of the table automatically. Keeping the matches there are, only the regions not
    matched yet are matched: with each other, or with the groups of matched ones. Returns the number of matches made.
    """
    found = findPairs(table, near_mm)

    if keep:
        before = pairsOf(table)
        matched1 = set(i for i, _ in before)
        matched2 = set(j for _, j in before)
        added = {pair: link for pair, link in found.items()
                 if pair not in before and not (pair[0] in matched1 and pair[1] in matched2)}
        pairs = before | set(added)
    else:
        before, added = set(), found
        pairs = set(found)

    old_rows = table.data
    rows = []
    paired1, paired2 = set(), set()
    for sources, targets in components(pairs):
        paired1 |= sources
        paired2 |= targets
        if keep and not any(pair in added for pair in ((i, j) for i in sources for j in targets)):
            # matched as it was: the rows are left as they are
            kept = old_rows[old_rows['Blob1'].isin(sources) & old_rows['Blob2'].isin(targets)]
            rows += kept.values.tolist()
        else:
            rows += rowsOf(table, sources, targets)

    for blob in table.source.annotations.seg_blobs:
        if blob.id not in paired1:
            rows.append([-1, blob.id, -1, table.area_in_sq_cm(blob.area, True), 0.0, blob.class_name, "dead", "none"])
    for blob in table.target.annotations.seg_blobs:
        if blob.id not in paired2:
            rows.append([-1, -1, blob.id, 0.0, table.area_in_sq_cm(blob.area, False), blob.class_name, "born", "none"])

    table.data = pd.DataFrame(rows, columns=table.data.columns)
    table.sort_data()
    return added


def outlinedArea(project, image):
    """
    Whether a box of a map lies where the regions are outlined: in the working area, or else among the regions.
    """
    if project.working_area is not None and len(project.working_area) >= 4:
        area, angle = project.working_area, getattr(project, "working_area_angle", 0.0) or 0.0

        def inside(box):
            top, left, width, height = box[:4]
            return bool(genutils.workingAreaContains(area, angle, left + width / 2.0, top + height / 2.0))
        return inside

    boxes = np.array([blob.bbox for blob in image.annotations.seg_blobs], dtype=np.float64)
    if len(boxes) == 0:
        return lambda box: False
    top, left = boxes[:, 0].min(), boxes[:, 1].min()
    bottom, right = (boxes[:, 0] + boxes[:, 3]).max(), (boxes[:, 1] + boxes[:, 2]).max()

    def among(box):
        y, x = box[0] + box[3] / 2.0, box[1] + box[2] / 2.0
        return top <= y <= bottom and left <= x <= right
    return among


def flagsOf(project, table, links=None, only=None):
    """
    What of the matches of the table is worth a look, as a list of Flag. links: {(source id, target id): Link} of the
    matches by nearness that were just made. only: the kinds of flags wanted, if not all.
    """
    links = links or {}
    only = only or (CLASSES, UNSURE, NEW, GONE)
    get1, get2 = table.source.annotations.blobById, table.target.annotations.blobById
    forward = isEarlier(table.source, table.target)
    name1, name2 = table.source.name, table.target.name
    flags = []

    for sources, targets in (components(pairsOf(table)) if CLASSES in only else []):
        members = [(True, get1(i)) for i in sorted(sources)] + [(False, get2(j)) for j in sorted(targets)]
        members = [(is_source, blob) for is_source, blob in members if blob is not None]
        named = [(is_source, blob) for is_source, blob in members if blob.class_name not in NO_CLASS]
        classes = set(blob.class_name for _, blob in named)
        if len(classes) > 1:
            counts = {}
            for _, blob in named:
                counts[blob.class_name] = counts.get(blob.class_name, 0) + 1
            ranked = sorted(counts.items(), key=lambda item: -item[1])
            suspect = None
            def classesOn(side):
                names = sorted(set(b.class_name for s, b in named if s == side))
                return ", ".join(names) if names else "no class"
            text = "{:s}: {:s} \u2192 {:s}: {:s}".format(name1, classesOn(True), name2, classesOn(False))
            if len(ranked) > 1 and ranked[0][1] > ranked[1][1] and ranked[1][1] == 1 and len(named) > 2:
                odd = next((s, b) for s, b in named if counts[b.class_name] == 1 and b.class_name != ranked[0][0])
                suspect = (odd[0], int(odd[1].id))
                text += ": region {:d} is likely the one with the wrong class".format(odd[1].id)
            flags.append(Flag(CLASSES, sources, targets, text, suspect))

    for (i, j), link in (links.items() if UNSURE in only else []):
        if link.kind == "near" and link.rival is not None and link.rival - link.gap <= RIVAL_MM:
            text = "matched by nearness, {:.0f} mm away, with another colony {:.0f} mm away".format(link.gap, link.rival)
            flags.append(Flag(UNSURE, [i], [j], text))

    # those that are not matched, in the part of the other map that is outlined
    new_table, new_get, old_get = (table.target, get2, get1) if forward else (table.source, get1, get2)
    old_image = table.source if forward else table.target
    data = table.data
    unmatched1 = data[(data['Blob1'] >= 0) & (data['Blob2'] < 0)]['Blob1']
    unmatched2 = data[(data['Blob2'] >= 0) & (data['Blob1'] < 0)]['Blob2']
    unmatched_new, unmatched_old = (unmatched2, unmatched1) if forward else (unmatched1, unmatched2)
    # with nothing outlined on one of the maps, there is nothing to tell
    if not old_image.annotations.seg_blobs or not new_table.annotations.seg_blobs or \
            (NEW not in only and GONE not in only):
        return flags
    in_new, in_old = outlinedArea(project, new_table), outlinedArea(project, old_image)


    for i in sorted(set(int(i) for i in unmatched_new)):
        blob = new_get(i)
        if blob is None:
            continue
        cm2 = table.area_in_sq_cm(blob.area, not forward)
        if NEW in only and cm2 >= NEW_CM2 and in_old(blob.bbox):
            text = "{:.0f} cm², large for a colony that was not on {:s}: a missed match, or not outlined there".format(
                cm2, old_image.name)
            flags.append(Flag(NEW, [] if forward else [i], [i] if forward else [], text))

    for i in sorted(set(int(i) for i in unmatched_old)):
        blob = old_get(i)
        if blob is None:
            continue
        cm2 = table.area_in_sq_cm(blob.area, forward)
        if GONE in only and cm2 >= GONE_CM2 and in_new(blob.bbox):
            text = "{:.0f} cm², not on {:s}: dead, gone, or not outlined there".format(cm2, new_table.name)
            flags.append(Flag(GONE, [i] if forward else [], [] if forward else [i], text))

    return flags
