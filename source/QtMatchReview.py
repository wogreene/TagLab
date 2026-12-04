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
Going over the matches of two timepoints, in the order of the comparison table as it is filtered and sorted. Both maps
are put on each match, and the table on its rows; the matches are fixed as anywhere else (the regions selected on both
maps are matched with SPACEBAR). Where the review has got to is kept by region, so the table may be sorted again, or
change as matches are fixed, and the review goes on from where it was.
"""

import numpy as np
from PyQt5.QtCore import QObject, QPointF, QRect, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QPainterPath, QPen, QPolygonF

import source.AutoMatch as AutoMatch
from source.ClassCodes import class_code
from source.QtReview import QtReviewPanel
from source.RegionTransfer import pixel_matrix
from source.ReviewQueue import MOST_ZOOM, store, stored

TAG = "MATCHES"

# the review of the matches is filtered by this text in the comparison table
TO_CHECK = "To check"


def tableKey(table):
    return table.source.id + "-" + table.target.id


class MatchReview(QObject):
    """
    The review of the matches of the comparison table shown with split screen.
    """

    switched = pyqtSignal()

    def __init__(self, taglab):
        super(MatchReview, self).__init__(taglab)

        self.taglab = taglab
        self.active = False
        self.table = None
        self.order = []          # the regions the matches are gone through by: ("s", id) or ("t", id)
        self.current = None      # the one of them being looked at
        self.checked = set()     # the regions of the matches looked at
        self.unsure = []         # the uncertain matches made by the last automatic matching (Flag)
        self.flags_cache = None
        self.marks = []

        self.panel = QtReviewPanel(taglab.viewerplus2)
        self.panel.hide()

        self.refresh = QTimer(self)
        self.refresh.setSingleShot(True)
        self.refresh.setInterval(50)
        self.refresh.timeout.connect(self.updatePanel)

    # ------------------------------------------------------------------ the table and what is kept of it

    def shownTable(self):
        taglab = self.taglab
        if not taglab.split_screen_flag or taglab.project is None:
            return None
        return taglab.project.getImagePairCorrespondences(taglab.comboboxSourceImage.currentIndex(),
                                                          taglab.comboboxTargetImage.currentIndex())

    def load(self, table):
        """
        What was kept of the review of a table.
        """
        self.table = table
        self.flags_cache = None
        data = stored(table.source, TAG).get(tableKey(table), {}) if table is not None else {}
        try:
            self.checked = set((kind, int(i)) for kind, i in data.get("checked", []))
            current = data.get("current")
            self.current = (current[0], int(current[1])) if current else None
            self.unsure = [AutoMatch.Flag.fromDict(f) for f in data.get("unsure", [])]
        except (AttributeError, TypeError, ValueError, KeyError, IndexError):
            self.checked, self.current, self.unsure = set(), None, []

    def keep(self):
        table = self.table
        if table is None:
            return
        values = dict(stored(table.source, TAG))
        entry = {"checked": sorted([kind, int(i)] for kind, i in self.checked)}
        if self.current is not None:
            entry["current"] = [self.current[0], int(self.current[1])]
        if self.unsure:
            entry["unsure"] = [flag.toDict() for flag in self.unsure]
        values[tableKey(table)] = entry
        store(table.source, TAG, values)

    def matched(self, table, links):
        """
        The matches of the table were made again: what was looked at is looked at again, and the uncertain ones are
        those just made.
        """
        if self.table is not table:
            self.load(table)
        self.unsure = [flag for flag in AutoMatch.flagsOf(None, table, links, only=(AutoMatch.UNSURE,))]
        self.checked = set()
        self.current = None
        self.flags_cache = None
        self.keep()
        if self.active:
            self.rebuild()
            self.refresh.start()
        self.taglab.compare_panel.refilter()

    # ------------------------------------------------------------------ what is flagged

    def flags(self):
        if self.table is None:
            return []
        if self.flags_cache is None:
            pairs = AutoMatch.pairsOf(self.table)
            unsure = [flag for flag in self.unsure if (flag.sources[0], flag.targets[0]) in pairs]
            self.flags_cache = AutoMatch.flagsOf(self.taglab.project, self.table) + unsure
        return self.flags_cache

    def toCheck(self, table):
        """
        The regions of the flagged matches not looked at yet, as (source ids, target ids).
        """
        if table is not self.table:
            self.load(table)
        sources, targets = set(), set()
        for flag in self.flags():
            keys = [("s", i) for i in flag.sources] + [("t", j) for j in flag.targets]
            if any(key in self.checked for key in keys):
                continue
            sources.update(flag.sources)
            targets.update(flag.targets)
        return sources, targets

    def flagsOfGroup(self, sources, targets):
        return [flag for flag in self.flags() if set(flag.sources) & sources or set(flag.targets) & targets]

    def changed(self):
        """
        The matches or the regions have changed.
        """
        self.flags_cache = None
        if self.active:
            self.refresh.start()

    # ------------------------------------------------------------------ on and off

    def start(self):
        table = self.shownTable()
        if table is None:
            return False
        if table is not self.table:
            self.load(table)
        self.active = True
        self.switched.emit()
        self.rebuild()
        if self.current is not None and self.exists(self.current) and self.current not in self.checked:
            self.show(self.current)
        else:
            self.next()
        return True

    def stop(self):
        if not self.active:
            return
        self.active = False
        self.refresh.stop()
        self.unmark()
        self.panel.clear()
        self.keep()
        self.switched.emit()

    def tableChanged(self):
        """
        Other maps were chosen for the comparison.
        """
        if self.active:
            self.stop()
        self.table = None

    def rebuild(self):
        """
        The order of the matches, from the table as it is shown.
        """
        panel = self.taglab.compare_panel
        self.order = []
        if panel.sortfilter is None or self.table is None or panel.correspondences is not self.table:
            return
        data = self.table.data
        seen = set()
        proxy = panel.sortfilter
        for row in range(proxy.rowCount()):
            index = proxy.mapToSource(proxy.index(row, 0)).row()
            if index < 0 or index >= len(data):
                continue
            blob1, blob2 = int(data.iloc[index]['Blob1']), int(data.iloc[index]['Blob2'])
            anchor = ("s", blob1) if blob1 >= 0 else ("t", blob2)
            if anchor not in seen:
                seen.add(anchor)
                self.order.append(anchor)

    # ------------------------------------------------------------------ going over them

    def exists(self, anchor):
        kind, i = anchor
        image = self.table.source if kind == "s" else self.table.target
        return image.annotations.blobById(i) is not None

    def group(self, anchor):
        """
        The regions matched together with one, as (source ids, target ids, rows of the table).
        """
        kind, i = anchor
        sources, targets, rows = self.table.findCluster(i, kind == "s")
        sources, targets = set(int(s) for s in sources), set(int(t) for t in targets)
        if kind == "s":
            sources.add(i)
        else:
            targets.add(i)
        return sources, targets, rows

    def keysOf(self, anchor):
        sources, targets, _ = self.group(anchor)
        return set([("s", i) for i in sources] + [("t", j) for j in targets])

    def next(self):
        if not self.active:
            return
        if self.taglab.activeviewer is not None and self.taglab.activeviewer.review.refuse():
            return
        if self.current is not None and self.exists(self.current):
            self.checked |= self.keysOf(self.current)

        start = self.order.index(self.current) + 1 if self.current in self.order else 0
        for anchor in self.order[start:] + self.order[:start]:
            if anchor not in self.checked and self.exists(anchor):
                self.show(anchor)
                self.keep()
                self.taglab.compare_panel.refilter()
                return

        self.keep()
        self.unmark()
        self.taglab.compare_panel.refilter()
        self.updatePanel(done=True)

    def back(self):
        if not self.active:
            return
        if self.current not in self.order:
            return
        i = self.order.index(self.current)
        for anchor in reversed(self.order[:i]):
            if self.exists(anchor):
                self.checked -= self.keysOf(anchor)
                self.show(anchor)
                self.keep()
                self.taglab.compare_panel.refilter()
                return
        self.taglab.viewerplus2.showWarning("There is none before")

    def jumpTo(self, anchor):
        """
        Go on from a match chosen in the table.
        """
        if not self.exists(anchor):
            return
        keys = self.keysOf(anchor)
        if anchor not in self.order:
            # by one of the regions of the match it is listed by
            anchor = next((a for a in self.order if a in keys), anchor)
        self.checked -= keys
        self.show(anchor)
        self.keep()
        self.taglab.compare_panel.refilter()

    def again(self):
        self.checked -= set(self.order)
        for anchor in self.order:
            if self.exists(anchor):
                self.checked -= self.keysOf(anchor)
        self.current = None
        self.next()

    def filterChanged(self):
        """
        The table was filtered or sorted otherwise: the matches are gone through in its new order.
        """
        if self.active:
            self.rebuild()
            self.refresh.start()

    # ------------------------------------------------------------------ showing one

    def show(self, anchor):
        self.current = anchor
        taglab, table = self.taglab, self.table
        sources, targets, rows = self.group(anchor)
        left, right = taglab.viewerplus, taglab.viewerplus2

        left.resetSelection()
        right.resetSelection()
        olds = [b for b in (table.source.annotations.blobById(i) for i in sorted(sources)) if b is not None]
        news = [b for b in (table.target.annotations.blobById(j) for j in sorted(targets)) if b is not None]
        for blob in olds:
            left.addToSelectedList(blob)
        for blob in news:
            right.addToSelectedList(blob)

        # the same place on both maps, whatever is on each
        matrix = pixel_matrix(table.source, table.target)
        if matrix is None:
            matrix = np.eye(3)
        inverse = np.linalg.inv(matrix)
        corners = [corner for blob in olds for corner in boxCorners(blob.bbox, matrix)]
        corners += [corner for blob in news for corner in boxCorners(blob.bbox, np.eye(3))]
        if corners:
            box_target = cornersBox(corners)
            box_source = cornersBox(boxCorners(box_target, inverse))
            left.showBox(box_source, most_zoom=MOST_ZOOM)
            right.showBox(box_target, most_zoom=MOST_ZOOM)

        self.markMissing(olds, news, matrix, inverse)
        taglab.compare_panel.selectRows(rows)
        self.updatePanel()

    def markMissing(self, olds, news, matrix, inverse):
        """
        A region matched with nothing is outlined, dashed, on the other map: where to look for it.
        """
        self.unmark()
        if olds and not news:
            self.marks += [drawOutline(self.taglab.viewerplus2, blob, matrix) for blob in olds]
        elif news and not olds:
            self.marks += [drawOutline(self.taglab.viewerplus, blob, inverse) for blob in news]

    def unmark(self):
        for viewer, item in self.marks:
            if item.scene() is not None:
                viewer.scene.removeItem(item)
        self.marks = []

    # ------------------------------------------------------------------ fixing

    def unlink(self):
        """
        The match being looked at is not one: its regions are matched with nothing.
        """
        if self.current is None:
            return
        _, _, rows = self.group(self.current)
        rows = [row for row in rows if self.table.data.iloc[row]['Blob1'] >= 0 and self.table.data.iloc[row]['Blob2'] >= 0]
        if not rows:
            return
        self.taglab.deleteMatchRows(self.table, rows)
        self.changed()
        self.show(self.current)

    def useClass(self, class_name):
        """
        Give one class to all the regions of the match.
        """
        if self.current is None:
            return
        sources, targets, _ = self.group(self.current)
        taglab, table = self.taglab, self.table
        viewer = taglab.viewerplus2
        for image, ids, owner in ((table.source, sources, taglab.viewerplus), (table.target, targets, taglab.viewerplus2)):
            for i in sorted(ids):
                blob = image.annotations.blobById(i)
                if blob is not None and blob.class_name != class_name:
                    owner.setBlobClass(blob, class_name, history=viewer.undo_data)
        viewer.saveUndo()
        for v in (taglab.viewerplus, taglab.viewerplus2):
            v.scene.invalidate()
        self.changed()

    # ------------------------------------------------------------------ the panel

    def updatePanel(self, done=False):
        if not self.active or self.table is None:
            return
        table = self.table
        left = sum(1 for anchor in self.order if anchor not in self.checked and self.exists(anchor))
        filter_name = self.taglab.compare_panel.comboboxFilter.currentText()

        actions = []
        if done or self.current is None or not self.exists(self.current):
            text = "<b>Matches ({:s})</b><br/>Nothing left to review".format(filter_name)
            if self.order:
                actions.append(("Review again", self.again))
        else:
            sources, targets, rows = self.group(self.current)
            position = self.order.index(self.current) + 1 if self.current in self.order else 0
            text = "<b>Match {:d} of {:d}</b> ({:s}), {:d} left<br/>".format(position, len(self.order), filter_name,
                                                                              left)
            text += describeSide(table.source, sources) + "<br/>" + describeSide(table.target, targets)
            actions_of_rows = sorted(set(str(table.data.iloc[row]['Action']) for row in rows))
            if actions_of_rows:
                text += "<br/>" + ", ".join(actions_of_rows)
            for flag in self.flagsOfGroup(sources, targets):
                text += '<br/><span style="color: rgb(255, 180, 60);">{:s}: {:s}</span>'.format(
                    AutoMatch.FLAG_NAMES[flag.kind], flag.text)
                if flag.kind == AutoMatch.CLASSES:
                    for name in self.classesOf(sources, targets):
                        actions.append(("All {:s}".format(class_code(name)), lambda n=name: self.useClass(n)))
            text += "<br/><i>Select the regions on both maps and press SPACEBAR to match them</i>"
            actions.insert(0, ("Next (V)", self.next))
            if sources and targets:
                actions.append(("Unmatch", self.unlink))

        actions.append(("Back (Shift+V)", self.back))
        actions.append(("Close", self.taglab.stopMatchReview))
        self.panel.showMessage('<div style="text-align: left;">' + text + '</div>', actions=actions)
        self.placePanel()

    def classesOf(self, sources, targets):
        names = []
        for image, ids in ((self.table.source, sources), (self.table.target, targets)):
            for i in sorted(ids):
                blob = image.annotations.blobById(i)
                if blob is not None and blob.class_name not in AutoMatch.NO_CLASS and blob.class_name not in names:
                    names.append(blob.class_name)
        return names

    def placePanel(self):
        viewer = self.taglab.viewerplus2
        panels = [p.geometry() for p in (viewer.sweep.panel, viewer.toolsMessagePanel, viewer.review.panel)
                  if p.isVisible()]
        region = QRect()
        if viewer.selected_blobs:
            boxes = [b.bbox for b in viewer.selected_blobs]
            top = min(b[0] for b in boxes)
            left = min(b[1] for b in boxes)
            bottom = max(b[0] + b[3] for b in boxes)
            right = max(b[1] + b[2] for b in boxes)
            region = QRect(viewer.mapFromScene(QPointF(left, top)), viewer.mapFromScene(QPointF(right, bottom)))
        self.panel.updatePosition()
        self.panel.keepOff(region, panels)


def describeSide(image, ids):
    if not ids:
        return "{:s}: nothing".format(image.name)
    parts = []
    for i in sorted(ids)[:4]:
        blob = image.annotations.blobById(i)
        if blob is not None:
            parts.append("{:d} {:s}".format(i, blob.class_name))
    more = "..." if len(ids) > 4 else ""
    return "{:s}: {:s}{:s}".format(image.name, ", ".join(parts), more)


def boxCorners(box, matrix):
    top, left, width, height = [float(v) for v in box[:4]]
    points = np.array([[left, top, 1.0], [left + width, top, 1.0], [left, top + height, 1.0],
                       [left + width, top + height, 1.0]])
    placed = points @ np.asarray(matrix, dtype=np.float64).T
    return [(x / w, y / w) for x, y, w in placed]


def cornersBox(corners):
    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
    return [min(ys), min(xs), max(xs) - min(xs), max(ys) - min(ys)]


def drawOutline(viewer, blob, matrix):
    """
    The outline of a region of the other map, dashed, where it would be on the map of the viewer.
    """
    path = QPainterPath()
    for points in [blob.contour] + [hole for hole in blob.inner_contours if len(hole) > 2]:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        placed = np.c_[points, np.ones(len(points))] @ np.asarray(matrix, dtype=np.float64).T
        path.addPolygon(QPolygonF([QPointF(x / w, y / w) for x, y, w in placed]))
        path.closeSubpath()
    pen = QPen(QColor(255, 180, 60), 2, Qt.DashLine)
    pen.setCosmetic(True)
    item = viewer.scene.addPath(path, pen, QBrush(Qt.NoBrush))
    item.setZValue(6)
    return viewer, item
