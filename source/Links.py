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
What ties a region to others, so that they are one colony and share a class: the group, and the matches with the regions
of other maps. Two regions of a map that are matched with the same region of another one are tied through it.
"""

import pandas as pd


class Link(object):
    """
    Something that ties some regions to others, and can be broken.
    """

    def __init__(self, kind, image, others, suggested=True):

        self.kind = kind              # "group" or "match"
        self.image = image            # the map of the others
        self.others = others          # the regions at the other end
        self.suggested = suggested    # whether it is likely to be the one to break

    def text(self):

        ids = ", ".join(str(blob.id) for blob in sorted(self.others, key=lambda b: b.id)[:8])
        if len(self.others) > 8:
            ids += "..."
        if self.kind == "group":
            return "Group with {:s} (this map)".format(ids)
        return "Match with {:s} on {:s}".format(ids, self.image.name)


def neighbours(project, image, blob):
    """
    The regions directly tied to one, as a list of (image, region, kind).
    """
    found = []
    if blob.group is not None:
        found += [(image, other, "group") for other in image.annotations.blobsByGroup(blob.group) if other is not blob]

    for table in project.findCorrespTables(image):
        forward = table.source == image
        own, partner = ("Blob1", "Blob2") if forward else ("Blob2", "Blob1")
        other_image = table.target if forward else table.source
        for i in table.data[(table.data[own] == blob.id) & (table.data[partner] >= 0)][partner]:
            other = other_image.annotations.blobById(int(i))
            if other is not None:
                found.append((other_image, other, "match"))
    return found


def family(project, image, blobs, without=()):
    """
    All the regions tied to some, directly or through others, as a list of (image, region). The search does not go
    through the regions of without.
    """
    excluded = set(id(b) for b in without)
    seen = set(id(b) for b in blobs)
    todo = [(image, blob) for blob in blobs]
    found = []
    while todo:
        img, blob = todo.pop()
        for other_image, other, _ in neighbours(project, img, blob):
            if id(other) in seen or id(other) in excluded:
                continue
            seen.add(id(other))
            found.append((other_image, other))
            todo.append((other_image, other))
    return found


def linksOf(project, image, blobs):
    """
    The links between some regions of a map, taken together, and the others.
    """
    inside = set(id(b) for b in blobs)
    grouped, matched = {}, {}
    for blob in blobs:
        for other_image, other, kind in neighbours(project, image, blob):
            if id(other) in inside:
                continue
            if kind == "group":
                grouped.setdefault(blob.group, {})[id(other)] = other
            else:
                matched[id(other)] = (other_image, other)

    links = [Link("group", image, list(others.values())) for others in grouped.values()]
    through = []
    for other_image, other in matched.values():
        # does it lead to other regions of this map? Those are likely to be the ones that do not belong together
        rest = family(project, other_image, [other], without=blobs)
        link = Link("match", other_image, [other], any(img is image for img, _ in rest))
        through.append(link)
    links += through

    if links and not any(link.suggested for link in links):
        for link in links:
            link.suggested = True
    return links


def refresh(table, old_ids, new_ids):
    """
    Put right the rows of a table about some regions, some of whose matches have gone.
    """
    for column, other_column, ids, annotations, is_source in (
            ("Blob1", "Blob2", old_ids, table.source.annotations, True),
            ("Blob2", "Blob1", new_ids, table.target.annotations, False)):
        for i in ids:
            blob = annotations.blobById(int(i))
            if blob is None or (table.data[column] == i).any():
                continue
            # nothing is left of its matches
            area = table.area_in_sq_cm(blob.area, is_source)
            row = [-1, blob.id, -1, area, 0.0, blob.class_name, "dead", "none"] if is_source else \
                  [-1, -1, blob.id, 0.0, area, blob.class_name, "born", "none"]
            table.data = pd.concat([table.data, pd.DataFrame([row], columns=table.data.columns)])
    table.data = table.data.reset_index(drop=True)

    data = table.data
    kind = data.columns[7]
    pairs = (data["Blob1"] >= 0) & (data["Blob2"] >= 0)
    for index in data[pairs & (data["Blob1"].isin(old_ids) | data["Blob2"].isin(new_ids))].index:
        row = data.loc[index]
        news = (pairs & (data["Blob1"] == row["Blob1"])).sum()
        olds = (pairs & (data["Blob2"] == row["Blob2"])).sum()
        if olds > 1 or news > 1:
            continue
        # one to one now
        if row["Area2"] > row["Area1"] * table.threshold:
            action = "grow"
        elif row["Area2"] < row["Area1"] / table.threshold:
            action = "shrink"
        else:
            action = "same"
        data.loc[index, "Action"] = action
        data.loc[index, kind] = "none"
    table.sort_data()


def breakLinks(viewer, blobs, links):
    """
    Break some links of some regions of the map of a viewer, in one step to undo. The regions stay tied to each other.
    """
    project, image = viewer.project, viewer.image
    annotations = image.annotations
    matches = project.matchSnapshot(image)
    groups_before = [(blob, blob.group) for blob in annotations.seg_blobs]
    ids = set(blob.id for blob in blobs)

    for link in links:
        if link.kind == "group":
            group = link.others[0].group
            leaving = [blob for blob in blobs if blob.group == group]
            annotations.ungroupBlobs(leaving)
            if len(leaving) > 1:
                annotations.groupBlobs(leaving)
            continue

        other = link.others[0]
        for table in project.findCorrespTables(image):
            forward = table.source == image
            if (table.target if forward else table.source) is not link.image:
                continue
            own, partner = ("Blob1", "Blob2") if forward else ("Blob2", "Blob1")
            gone = table.data[own].isin(ids) & (table.data[partner] == other.id)
            if not gone.any():
                continue
            mine = set(int(i) for i in table.data[gone][own])
            old_ids, new_ids = (mine, {other.id}) if forward else ({other.id}, mine)
            # the others that were matched with the same region are no longer part of a split
            table.data = table.data[~gone]
            refresh(table, old_ids, new_ids)

    viewer.recordGroupChanges(groups_before)
    for change in project.matchChanges(matches):
        viewer.undo_data.setMatches(*change)
    viewer.saveUndo()
    project.updateGenets()
    project.correspTableChanged.emit()
