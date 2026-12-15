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
Going over what the tools have put up for review, with any tool in use.
"""

from PyQt5.QtCore import QObject, QPointF, QRect, Qt, QTimer, pyqtSignal, pyqtSlot
from PyQt5.QtCore import QRectF
from PyQt5.QtGui import QBrush, QColor, QCursor, QPainterPath, QPen, QPolygonF
from PyQt5.QtWidgets import QGraphicsItem, QGraphicsPathItem, QMenu

from source.Blob import Blob
from source.ClassCodes import class_code
from source.Image import Image
from source.Links import family
from source.QtSweep import QtSweepPanel
from source.ReviewQueue import ALL, CLASSES, DEAD, MOST_ZOOM, OUTLINES, inSight, isAt, placeOf


SHOWN = ((ALL, "Everything"), (OUTLINES, "Uncertain outlines"), (CLASSES, "Uncertain classes"), (DEAD, "Likely dead"))

# an operation that replaces a region with more than this is not an edit of it
MAX_PIECES = 20


class Source(object):
    """
    A list of things to review.
    """

    def __init__(self, viewer, key, kind, what):
        self.viewer = viewer
        self.key = key
        self.kind = kind
        self.what = what

    def tool(self):
        return self.viewer.tools.tools[self.key]

    def progress(self):
        return self.tool().session().review

    def items(self):
        return self.tool().regionsOfReview()

    def all(self):
        """
        What can be gone back to.
        """
        return self.items()

    def left(self):
        return self.progress().left(self.items())

    def keep(self):
        self.tool().keepReview()

    def box(self, item):
        return item.bbox


class ClassSource(Source):

    def progress(self):
        return self.tool().queue()

    def items(self):
        return self.tool().regionsToReview()

    def all(self):
        return self.progress().present(self.viewer.annotations.seg_blobs)

    def keep(self):
        self.tool().keep()


class DeadSource(Source):

    def progress(self):
        return self.tool().session().dead

    def items(self):
        return self.tool().session().deadOutlines() if self.tool().hasOutlines() else []

    def box(self, item):
        return self.tool().deadBox(item)


class MissingSource(Source):
    """
    The points of the Isolate Clicker that gave no outline: corals to outline with another tool.
    """

    def progress(self):
        return self.tool().session().missing

    def items(self):
        return self.tool().missingToReview()

    def all(self):
        return self.tool().missingCorals()

    def box(self, item):
        return self.tool().missingBox(item)


def pointMarkPath(radius=14, gap=5, arm=28):
    """
    A ring and a cross, in pixels of the screen.
    """
    path = QPainterPath()
    path.addEllipse(QRectF(-radius, -radius, 2 * radius, 2 * radius))
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        path.moveTo(QPointF(dx * gap, dy * gap))
        path.lineTo(QPointF(dx * arm, dy * arm))
    return path


class QtReviewPanel(QtSweepPanel):
    """
    A narrow panel that keeps off the region being reviewed and off the other panels.
    """

    MINIMUM_WIDTH = 190

    def __init__(self, parent=None):
        super(QtReviewPanel, self).__init__(parent)
        self.position = "bottom-right"

    def keepOff(self, region, panels):

        def hidden(corner):
            own = self.place(corner)
            a = own.intersected(region)
            area = a.width() * a.height() * (not a.isEmpty())
            for panel in panels:
                b = own.intersected(panel)
                area += 2 * b.width() * b.height() * (not b.isEmpty())
            return area

        # it stays where it is unless that is worth it: the buttons had better not move
        best = min(self.CORNERS, key=hidden)
        if hidden(best) < 0.6 * hidden(self.position):
            self.position = best
        self.updatePosition()


class ReviewController(QObject):
    """
    The review of the map shown by a viewer. It draws from the lists of the tools, and any tool may be in use meanwhile.
    """

    # it was switched on or off
    switched = pyqtSignal()
    # the links of the region are to be broken
    breakRequested = pyqtSignal()

    def __init__(self, viewer):
        super(ReviewController, self).__init__(viewer)

        self.viewer = viewer
        self.active = False
        self.shown = ALL
        self.source = None       # what is being reviewed is from here
        self.last = None         # or was, before there was nothing left
        self.marks = []

        # the corals left without an outline come first: they are the most work
        self.sources = [MissingSource(viewer, "ISOLATE", OUTLINES, "corals without an outline"),
                        Source(viewer, "ISOLATE", OUTLINES, "uncertain outlines"),
                        Source(viewer, "SEED", OUTLINES, "uncertain outlines"),
                        ClassSource(viewer, "IDENTIFY", CLASSES, "uncertain classes"),
                        DeadSource(viewer, "SEED", DEAD, "likely dead")]

        self.panel = QtReviewPanel(viewer)
        self.panel.hide()

        # many things may change at once
        self.refresh = QTimer(self)
        self.refresh.setSingleShot(True)
        self.refresh.setInterval(50)
        self.refresh.timeout.connect(self.updatePanel)

        viewer.activeImageChanged.connect(self.imageChanged)
        viewer.selectionChanged.connect(self.changed)

    # ------------------------------------------------------------------ on and off

    def start(self, shown=None):
        """
        Switch the review on, and go on from where it was left.
        """
        if self.viewer.image is None:
            return False
        if shown is not None:
            self.shown = shown
        self.active = True
        # the other viewer lets go of its review first: only one map is reviewed at a time
        self.switched.emit()
        self.next()
        return True

    def stop(self):

        self.active = False
        self.source = None
        self.hide()
        self.switched.emit()

    def hide(self):

        self.refresh.stop()
        self.unmark()
        self.panel.clear()

    def imageClosing(self):

        self.source = self.last = None
        self.hide()

    def imageChanged(self, image=None):

        self.source = None
        if self.active:
            self.updatePanel()

    @pyqtSlot()
    def changed(self):

        if self.active:
            self.refresh.start()

    @pyqtSlot(Image, str, Blob)
    def classChanged(self, image, class_name, blob):
        self.changed()

    @pyqtSlot(Image, Blob, Blob)
    def regionChanged(self, image, before, after):
        self.changed()

    # ------------------------------------------------------------------ what there is

    def chosen(self):
        """
        The lists that are gone through.
        """
        if self.viewer.image is None:
            return []
        return [s for s in self.sources if self.shown in (ALL, s.kind)]

    def hasLeft(self):
        return any(source.left() or (source.kind == CLASSES and source.items()) for source in self.chosen())

    def current(self):
        """
        What is being reviewed, or None.
        """
        if self.source is None or self.viewer.image is None:
            return None
        wanted = self.source.progress().current
        return next((item for item in self.source.all() if item.id == wanted), None)

    def region(self):
        """
        The region being reviewed; None if there is none, or if it is a dead colony.
        """
        item = self.current()
        return item if isinstance(item, Blob) else None

    def inSight(self, item):
        return inSight(self.viewer, self.source.box(item))

    def pending(self):
        """
        Whether a tool has an edit that was neither confirmed nor called off.
        """
        tools = self.viewer.tools
        if tools.tool in ("RITM", "SAMINTERACTIVE", "WATERSHED"):
            return tools.tools[tools.tool].hasPoints()
        if tools.tool == "FOURCLICKS":
            return len(tools.pick_points.points) > 0
        if tools.tool in ("FREEHAND", "CUT", "EDITBORDER"):
            return len(tools.edit_points.points) > 0
        return False

    def refuse(self):

        if not self.pending():
            return False
        self.viewer.showWarning("Confirm the edit first (SPACEBAR), or call it off (ESC)")
        return True

    # ------------------------------------------------------------------ going over it

    def next(self):
        """
        The next one. The one being reviewed comes back if the view has left it.
        """
        if self.viewer.image is None or self.refuse():
            return

        sources = self.chosen()
        if self.source is None:
            # go on with what had been begun
            begun = [s for s in sources if s.progress().currentOf(s.items()) is not None]
            sources = begun[:1] + [s for s in sources if s not in begun[:1]]
        elif self.source in sources:
            sources = [self.source] + [s for s in sources if s is not self.source]

        before = self.region()
        for again in (False, True):
            for source in sources:
                items = source.items()
                # classes that were passed over come again, when there is nothing else
                if not items or (again and source.kind != CLASSES):
                    continue
                self.source = self.last = source
                item = source.progress().advance(items, self.inSight, again)
                source.keep()
                if item is not None:
                    if before is not None and before is not item:
                        self.checkElsewhere(before)
                    self.show(item)
                    return

        self.source = None
        self.unmark()
        self.viewer.showWarning("There is nothing left to review")
        self.updatePanel()

    def back(self):

        if self.viewer.image is None or self.refuse():
            return
        last = [self.last] if self.last is not None and self.last in self.chosen() else []
        sources = last + [s for s in self.chosen() if s not in last] if self.source is None else [self.source]
        for source in sources:
            item = source.progress().back(source.all())
            if item is not None:
                self.source = self.last = source
                source.keep()
                self.show(item)
                return
        self.viewer.showWarning("There is none before")

    def again(self):
        """
        Review again what was reviewed.
        """
        for source in self.chosen():
            if source.kind != CLASSES:
                source.progress().restart()
                source.keep()
        self.source = None
        self.next()

    def checkElsewhere(self, blob):
        """
        An outline that was looked at is not shown again because another tool also put it up for review.
        """
        for source in self.sources:
            if source.kind == OUTLINES and source is not self.source and not isinstance(source, MissingSource):
                progress = source.progress()
                if blob.id in progress.places and isAt(blob, progress.places[blob.id]):
                    progress.checked.add(blob.id)
                    source.keep()

    def show(self, item):

        viewer = self.viewer
        # what is done to the region from the keyboard is done here, wherever the last click was
        viewer.activated.emit()
        viewer.resetSelection()
        if isinstance(item, Blob):
            viewer.addToSelectedList(item)
        viewer.showBox(self.source.box(item), most_zoom=MOST_ZOOM)
        self.updatePanel()

    def choose(self, name):
        """
        Give a class to the region, and go on.
        """
        blob = self.region()
        if blob is None or self.refuse():
            return
        self.viewer.activated.emit()
        self.viewer.setBlobClass(blob, name)
        self.viewer.saveUndo()
        self.viewer.tools.tools["IDENTIFY"].forgetGiven(blob)
        self.next()

    def breakLinks(self):
        """
        Break the links of the region, whatever is selected.
        """
        blob = self.region()
        if blob is None:
            return
        self.viewer.activated.emit()
        self.viewer.resetSelection()
        self.viewer.addToSelectedList(blob)
        self.breakRequested.emit()

    def chooseShown(self):

        menu = QMenu(self.viewer)
        for key, text in SHOWN:
            action = menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(key == self.shown)
            action.setData(key)
        action = menu.exec_(QCursor.pos())
        if action is not None:
            self.setShown(action.data())

    def setShown(self, shown):

        self.shown = shown
        self.source = None
        self.next()

    # ------------------------------------------------------------------ edits

    def regionsReplaced(self, operation):
        """
        An operation was made: the pieces a region was broken into are put up for review in its place.
        """
        if operation is None or self.viewer.image is None:
            return
        removed, added = operation['add'], operation['remove']
        if not removed or not added or len(added) > MAX_PIECES:
            return

        for source in self.sources:
            if source.kind == DEAD or isinstance(source, MissingSource):
                continue
            progress = source.progress()
            pieces = []
            for old in removed:
                if old.id in progress.places and isAt(old, progress.places[old.id]):
                    pieces += [(old, new) for new in added if new.id not in progress.places and boxesMeet(old, new)]
            if not pieces:
                continue
            places = {}
            for id, place in progress.places.items():
                places[id] = place
                for old, new in pieces:
                    if old.id == id:
                        places[new.id] = placeOf(new)
            progress.places = places
            progress.checked.difference_update([new.id for _, new in pieces])
            if source.kind == CLASSES:
                self.viewer.tools.tools["IDENTIFY"].passGuesses(pieces)
            source.keep()
        self.changed()

    # ------------------------------------------------------------------ drawing

    def unmark(self):

        for item in self.marks:
            if item.scene() is not None:
                item.scene().removeItem(item)
        self.marks = []

    def drawMark(self, item):
        """
        A dead colony, or a coral without an outline, has no region to be selected.
        """
        self.unmark()
        if isinstance(self.source, MissingSource):
            self.drawPointMark(item.point)
            return
        contour, holes, _ = self.source.tool().placedOutlines()[item.id]
        path = QPainterPath()
        for points in [contour] + holes:
            path.addPolygon(QPolygonF([QPointF(x, y) for x, y in points]))
            path.closeSubpath()
        pen = QPen(QColor(255, 60, 60), 3, Qt.DashLine)
        pen.setCosmetic(True)
        mark = self.viewer.scene.addPath(path, pen, QBrush(Qt.NoBrush))
        mark.setZValue(6)
        self.marks.append(mark)

    def drawPointMark(self, point):
        """
        An orange ring and cross on the point, the same on the screen at any zoom, and its line if it was dragged.
        """
        x, y = point.center()
        for color, width in ((QColor(0, 0, 0, 200), 4), (QColor(255, 140, 0), 2)):
            pen = QPen(color, width)
            pen.setCosmetic(True)
            if point.isLine():
                points = point.polyline()
                path = QPainterPath(QPointF(*points[0]))
                for px, py in points[1:]:
                    path.lineTo(QPointF(px, py))
                line = self.viewer.scene.addPath(path, pen, QBrush(Qt.NoBrush))
                line.setZValue(6)
                self.marks.append(line)
            mark = QGraphicsPathItem(pointMarkPath())
            mark.setPen(pen)
            mark.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
            mark.setPos(QPointF(x, y))
            mark.setZValue(6)
            self.viewer.scene.addItem(mark)
            self.marks.append(mark)

    def notCoral(self):
        """
        The point in orange is not on a coral: it goes.
        """
        item = self.current()
        if item is None or not isinstance(self.source, MissingSource) or self.refuse():
            return
        self.source.tool().removeMissing(item)
        self.next()

    # ------------------------------------------------------------------ the panel

    def updatePanel(self):

        if not self.active or self.viewer.image is None:
            return

        item = self.current()
        blob = item if isinstance(item, Blob) else None
        if item is not None and blob is None:
            self.drawMark(item)
        else:
            self.unmark()

        if item is None:
            text = self.summary()
            actions = []
            if self.hasLeft():
                actions.append(("Continue (V)", self.next))
            elif any(source.all() for source in self.chosen() if source.kind != CLASSES):
                actions.append(("Review again", self.again))
        else:
            # those passed over are still left, as they have no class yet
            left = self.source.items() if self.source.kind == CLASSES else self.source.left()
            text = "<b>{:d} {:s}</b><br/>".format(len(left), self.source.what)
            actions = []
            if blob is not None:
                text += self.describe(blob)
                for name, chance in self.choices(blob):
                    actions.append(("{:s}  {:.0f}%".format(class_code(name), 100 * chance),
                                    lambda n=name: self.choose(n)))
            elif isinstance(self.source, MissingSource):
                if self.source.tool().isOutlined(item.point):
                    text += "Outlined."
                else:
                    text += "The Isolate Clicker found no outline here.<br/>Outline it with any tool, then Next."
            else:
                text += "Colony {:d} of {:s}.<br/>Next if it is dead.".format(item.id, self.source.tool().sourceImage().name)
            actions.append(("Next (V)", self.next))
            if isinstance(self.source, MissingSource) and not self.source.tool().isOutlined(item.point):
                actions.append(("Not a coral", self.notCoral))

        actions.append(("Back (Shift+V)", self.back))
        if blob is not None and self.linked(blob):
            actions.append(("Break links (L)", self.breakLinks))
        actions.append(("Show...", self.chooseShown))
        actions.append(("Close", self.stop))

        self.panel.showMessage('<div style="text-align: left;">' + text + '</div>', actions=actions)
        self.placePanel(item)

    def placePanel(self, item):

        panels = [p.geometry() for p in (self.viewer.sweep.panel, self.viewer.toolsMessagePanel) if p.isVisible()]
        region = QRect()
        if item is not None:
            top, left, width, height = [float(v) for v in self.source.box(item)]
            a = self.viewer.mapFromScene(QPointF(left, top))
            b = self.viewer.mapFromScene(QPointF(left + width, top + height))
            region = QRect(a, b)
        self.panel.updatePosition()
        self.panel.keepOff(region, panels)

    def summary(self):

        lines = []
        for source in self.chosen():
            left = source.items() if source.kind == CLASSES else source.left()
            if left:
                lines.append("{:d} {:s}".format(len(left), source.what))
        return "<b>Review</b><br/>" + ("<br/>".join(lines) if lines else "Nothing left")

    def describe(self, blob):

        text = "Region {:d}: {:s}".format(blob.id, blob.class_name)
        tied = self.linked(blob)
        if tied:
            here = [str(b.id) for image, b in tied if image is self.viewer.image]
            there = {}
            for image, b in tied:
                if image is not self.viewer.image:
                    known = b.class_name not in ("Empty", "Unidentified_coral")
                    there.setdefault(image.name, []).append(str(b.id) + (" " + class_code(b.class_name) if known else ""))
            parts = ["{:s} here".format(", ".join(here[:6]) + ("..." if len(here) > 6 else ""))] if here else []
            parts += ["{:s} on {:s}".format(", ".join(ids[:3]) + ("..." if len(ids) > 3 else ""), name)
                      for name, ids in there.items()]
            text += "<br/>Linked with " + "; ".join(parts)
        return text

    def linked(self, blob):
        return family(self.viewer.project, self.viewer.image, [blob])

    def choices(self, blob):
        return self.viewer.tools.tools["IDENTIFY"].choices(blob)


def boxesMeet(a, b):

    return a.bbox[1] <= b.bbox[1] + b.bbox[2] and b.bbox[1] <= a.bbox[1] + a.bbox[2] and \
        a.bbox[0] <= b.bbox[0] + b.bbox[3] and b.bbox[0] <= a.bbox[0] + a.bbox[3]
