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
Point-count mode: the points of a map one after the other, along a path across it, each given a point-count code with
a key or a button, after which the next comes.
"""

import math

from PyQt5.QtCore import Qt, QObject, QPointF, QRectF
from PyQt5.QtGui import QColor, QPainterPath, QPen
from PyQt5.QtWidgets import QGraphicsItem, QGraphicsPathItem, QGridLayout, QHBoxLayout, QMessageBox, QPushButton, \
    QWidget

from source.PointCodes import PointCodes
from source.QtReview import QtReviewPanel
from source.ReviewQueue import store, stored

# where the count has got to is kept with the map, under this name
STORE_KEY = "POINTS"

# a count that starts with the map seen from much further, or much closer, starts with a view this wide (mm)
START_VIEW_MM = 400.0

# the code buttons, in this many columns
COLUMNS = 3

# the mark of the point shown, in screen pixels: a ring, and the arms of a cross that leave its middle clear
MARK_RADIUS = 16
MARK_GAP = 5
MARK_ARM = 30


def markPath():
    path = QPainterPath()
    path.addEllipse(QRectF(-MARK_RADIUS, -MARK_RADIUS, 2 * MARK_RADIUS, 2 * MARK_RADIUS))
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        path.moveTo(QPointF(dx * MARK_GAP, dy * MARK_GAP))
        path.lineTo(QPointF(dx * MARK_ARM, dy * MARK_ARM))
    return path


def pathOrder(points):
    """
    The points along a path across the map: in rows about as high as the points are apart, one way, then the other.
    """
    if not points:
        return []
    xs = [float(p.coordx) for p in points]
    ys = [float(p.coordy) for p in points]
    width = max(max(xs) - min(xs), 1.0)
    height = max(max(ys) - min(ys), 1.0)
    band = max(math.sqrt(width * height / len(points)), 1.0)
    top = min(ys)

    def place(point):
        row = int((float(point.coordy) - top) / band)
        x = float(point.coordx)
        return row, (x if row % 2 == 0 else -x), float(point.coordy)

    return [point.id for point in sorted(points, key=place)]


class QtPointCountPanel(QtReviewPanel):
    """
    The panel of the count: where it has got to, a button for each code, and the way on.
    """

    MINIMUM_WIDTH = 330

    def __init__(self, parent=None):
        super(QtPointCountPanel, self).__init__(parent)
        self.codes_widget = QWidget()
        self.codes_widget.setStyleSheet("background: transparent;")
        self.codes_layout = QGridLayout()
        self.codes_layout.setContentsMargins(10, 0, 10, 8)
        self.codes_layout.setSpacing(4)
        self.codes_widget.setLayout(self.codes_layout)
        self.layout().insertWidget(2, self.codes_widget)
        self.code_buttons = {}

    def createButtonsLayout(self):
        layout = QHBoxLayout()
        layout.setSpacing(4)
        return layout

    def setCodes(self, codes, counts, chosen, assign):
        """
        A button for each code, showing its key and how many points have it; that of the point is outlined.
        """
        if list(self.code_buttons) != [code.code for code in codes]:
            for button in self.code_buttons.values():
                self.codes_layout.removeWidget(button)
                button.deleteLater()
            self.code_buttons = {}
            for i, code in enumerate(codes):
                button = QPushButton()
                button.setFocusPolicy(Qt.NoFocus)
                button.setCursor(Qt.PointingHandCursor)
                button.setToolTip("{:s}: {:s} ({:s})".format(code.code, code.name, code.group))
                button.clicked.connect(lambda checked=False, c=code: assign(c))
                self.codes_layout.addWidget(button, i // COLUMNS, i % COLUMNS)
                self.code_buttons[code.code] = button

        for code in codes:
            button = self.code_buttons[code.code]
            r, g, b = code.color
            ink = "black" if 0.299 * r + 0.587 * g + 0.114 * b > 140 else "white"
            border = "3px solid white" if code.code == chosen else "3px solid transparent"
            button.setText("{:s}   {:s}   {:d}".format(code.key or " ", code.code, counts.get(code.code, 0)))
            button.setStyleSheet("QPushButton {{ background-color: rgb({:d}, {:d}, {:d}); color: {:s}; border: {:s}; "
                                 "border-radius: 4px; padding: 4px 6px; text-align: left; font-weight: bold; }}"
                                 "QPushButton:hover {{ border: 3px solid rgb(200, 200, 200); }}"
                                 .format(r, g, b, ink, border))
        self.codes_widget.setVisible(bool(codes))


class PointCount(QObject):
    """
    Point-count mode, on the map of a viewer.
    """

    def __init__(self, taglab):
        super(PointCount, self).__init__()
        self.taglab = taglab
        self.active = False
        self.viewer = None
        self.image = None
        self.panels = {}
        self.current = None      # the id of the point shown
        self.history = []        # the ids of the points shown before it, to go back to
        self.everything = False  # going through the points that have a code too
        self.done = False
        self.marks = []
        self.regions_hidden = False

    # what there is

    def points(self):
        return self.viewer.annotations.annpoints if self.viewer is not None else []

    def point(self, id):
        return self.viewer.annotations.pointById(id) if self.viewer is not None and id is not None else None

    @staticmethod
    def hasCode(point):
        return PointCodes.get(point.class_name) is not None

    def panel(self):
        panel = self.panels.get(self.viewer)
        if panel is None:
            panel = self.panels[self.viewer] = QtPointCountPanel(self.viewer)
        return panel

    def stillOn(self):
        """
        Whether the map counted is still the one shown; the count ends when it is not.
        """
        if self.active and (self.viewer is None or self.viewer.image is not self.image):
            self.stop()
        return self.active

    # starting and ending

    def start(self, viewer=None):
        taglab = self.taglab
        viewer = viewer or taglab.activeviewer or taglab.viewerplus
        if viewer is None or viewer.image is None:
            return False

        if not PointCodes.codes and not PointCodes.load(taglab.taglab_dir):
            QMessageBox.warning(taglab, taglab.TAGLAB_VERSION, "No point-count codes were found in " +
                                str(PointCodes.path) + ".\n\n" + "\n".join(PointCodes.problems[:5]))
            return False
        if not viewer.annotations.annpoints:
            QMessageBox.information(taglab, taglab.TAGLAB_VERSION, "This map has no points to count. Sample them with "
                                    "Points > Sample Points On This Map, or import them.")
            return False

        # one review at a time: the keys are those of the count
        for other in (taglab.viewerplus, taglab.viewerplus2):
            if other.review.active:
                other.review.stop()
        if taglab.matchReview.active:
            taglab.matchReview.stop()

        self.stop()
        self.viewer = viewer
        self.image = viewer.image
        self.active = True
        # what is under a point is to be seen, not the fill of a region
        self.setRegionsHidden(True)
        self.everything = False
        self.done = False
        self.history = []

        point = self.point(stored(self.image, STORE_KEY).get("current"))
        if point is None or self.hasCode(point):
            self.current = point.id if point is not None else None
            point = self.following()
        self.startZoom(point)
        if point is None:
            self.finish()
        else:
            self.go(point, remember=False)
        return True

    def stop(self):
        if not self.active:
            return
        self.active = False
        for panel in self.panels.values():
            panel.clear()
        self.unmark()
        if self.viewer is not None:
            if self.regions_hidden and self.viewer.image is self.image:
                self.viewer.updateVisibility()
            self.viewer.resetSelection()
        self.regions_hidden = False

    def setRegionsHidden(self, hidden):
        viewer = self.viewer
        if hidden:
            for blob in viewer.annotations.seg_blobs:
                viewer.setBlobVisible(blob, False)
        else:
            viewer.updateVisibility()
        self.regions_hidden = hidden

    def toggleRegions(self):
        if not self.stillOn():
            return
        self.setRegionsHidden(not self.regions_hidden)
        self.updatePanel()

    def mark(self, point):
        """
        A ring and a cross, the same on the screen at any zoom, around the point shown.
        """
        self.unmark()
        for color, width in ((QColor(0, 0, 0, 200), 4), (QColor(255, 235, 0), 2)):
            pen = QPen(color, width)
            pen.setCosmetic(True)
            item = QGraphicsPathItem(markPath())
            item.setPen(pen)
            item.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
            item.setPos(float(point.coordx), float(point.coordy))
            item.setZValue(10)
            self.viewer.scene.addItem(item)
            self.marks.append(item)

    def unmark(self):
        for item in self.marks:
            if item.scene() is not None:
                item.scene().removeItem(item)
        self.marks = []

    def startZoom(self, point):
        """
        A view to tell what is under a point: the zoom is the user's from then on.
        """
        viewer = self.viewer
        if point is None or not viewer.px_to_mm or viewer.zoom_factor <= 0:
            return
        shown = viewer.viewport().width() / viewer.zoom_factor * viewer.px_to_mm
        if START_VIEW_MM / 8.0 <= shown <= 2.5 * START_VIEW_MM:
            return
        side = START_VIEW_MM / viewer.px_to_mm
        viewer.showBox([point.coordy - side / 2.0, point.coordx - side / 2.0, side, side], share=1.0)

    # going on

    def following(self):
        """
        The next point to show: the next of the path without a code, coming round to the start; going through all of
        them, the next of the path, up to its end.
        """
        order = pathOrder(self.points())
        if not order:
            return None
        start = order.index(self.current) + 1 if self.current in order else 0
        if self.everything:
            rest = order[start:]
        else:
            rest = order[start:] + order[:start]
        for id in rest:
            if id == self.current:
                continue
            point = self.point(id)
            if point is not None and (self.everything or not self.hasCode(point)):
                return point
        return None

    def next(self):
        if not self.stillOn():
            return
        point = self.following()
        if point is None:
            self.finish()
        else:
            self.go(point)

    def back(self):
        if not self.stillOn():
            return
        while self.history:
            point = self.point(self.history.pop())
            if point is not None:
                self.done = False
                self.go(point, remember=False)
                return

    def again(self):
        """
        Go through all the points, those with a code too, from the start of the path.
        """
        if not self.stillOn():
            return
        self.everything = True
        self.done = False
        order = pathOrder(self.points())
        if order:
            if self.current is not None:
                self.history.append(self.current)
            self.current = None
            self.go(self.point(order[0]), remember=False)

    def toggleEverything(self):
        if not self.stillOn():
            return
        self.everything = not self.everything
        self.updatePanel()

    def finish(self):
        self.done = True
        self.unmark()
        if self.viewer is not None:
            self.viewer.resetSelection()
        self.updatePanel()

    def go(self, point, remember=True):
        if remember and self.current is not None and self.current != point.id:
            self.history.append(self.current)
        self.current = point.id
        self.done = False
        store(self.image, STORE_KEY, {"current": int(point.id)})

        viewer = self.viewer
        viewer.resetSelection()
        viewer.addToSelectedPointList(point)
        viewer.centerOn(float(point.coordx), float(point.coordy))
        self.mark(point)
        self.taglab.updatePanelInfo(point)
        self.updatePanel()

    def assign(self, code):
        """
        Give the point shown the code, and go on to the next.
        """
        if not self.stillOn() or self.done:
            return
        point = self.point(self.current)
        if point is None:
            self.next()
            return
        self.viewer.setAnnPointClass(point, code.code)
        self.viewer.saveUndo()
        self.next()

    def keyPressed(self, event):
        """
        The keys of the count: [ and ] go back and on, the keys of the codes give them, Esc ends it. Returns whether
        the key was one of them.
        """
        if not self.stillOn():
            return False
        if event.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier):
            return False
        if event.key() == Qt.Key_BracketRight:
            self.next()
            return True
        if event.key() == Qt.Key_BracketLeft:
            self.back()
            return True
        if event.key() == Qt.Key_Escape:
            self.stop()
            return True
        text = event.text().upper()
        code = PointCodes.byKey(text) if len(text) == 1 else None
        if code is None:
            return False
        if not event.isAutoRepeat():
            self.assign(code)
        return True

    def classChanged(self, *args):
        """
        A point has a new class, by undo perhaps: the counts change.
        """
        if self.active:
            self.updatePanel()

    def codesChanged(self):
        if self.active:
            self.panel().setCodes([], {}, None, self.assign)
            self.updatePanel()

    # the panel

    def updatePanel(self):
        if not self.active:
            return
        points = self.points()
        counts = {}
        for point in points:
            counts[point.class_name] = counts.get(point.class_name, 0) + 1
        coded = sum(n for name, n in counts.items() if PointCodes.get(name) is not None)
        total = len(points)

        point = self.point(self.current)
        if self.done or point is None:
            text = "<b>Point count</b><br/>{:d} of {:d} points have a code.".format(coded, total)
            if self.everything:
                text += "<br/>That was the last point of the path."
            elif coded == total:
                text += "<br/>Nothing is left to count."
            actions = [("Go through all", self.again), ("Back [", self.back), ("Close", self.stop)]
            chosen = None
        else:
            code = PointCodes.get(point.class_name)
            what = "{:s}, {:s}".format(code.code, code.name) if code is not None else (
                "no code yet" if point.class_name == "Empty" else point.class_name + ", not a code")
            text = "<b>Point count</b>, point {:d}: <b>{:s}</b><br/>{:d} of {:d} have a code, {:d} left".format(
                point.id, what, coded, total, total - coded)
            if self.everything:
                text += "<br/><i>Going through all of them</i>"
            actions = [("Next ]", self.next), ("Back [", self.back),
                       ("Only those left" if self.everything else "All of them", self.toggleEverything),
                       ("Show regions" if self.regions_hidden else "Hide regions", self.toggleRegions),
                       ("Close", self.stop)]
            chosen = point.class_name

        panel = self.panel()
        panel.setCodes(PointCodes.codes, counts, chosen, self.assign)
        panel.showMessage('<div style="text-align: left;">' + text + '</div>', actions=actions)
        panel.position = "bottom-right"
        panel.updatePosition()
