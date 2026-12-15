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

import json
import os
import queue
import sys
import time
import weakref

import cv2
import numpy as np

from PyQt5.QtCore import Qt, QPointF, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QImage, QPainterPath, QPen
from PyQt5.QtWidgets import QApplication, QGraphicsEllipseItem, QMessageBox

from models.isegm.inference import utils as ritmutils

from source import Device
from source.IsolateSegmenter import IsolatePoint, IsolateSegmenter, MAX_CROP_PX, StrokePoint, componentAt, \
    pointFromList
from source.genutils import qimageToNumpyArray
from source.Mask import checkIntersection, paintMask
from source.ReviewQueue import OUTLINES, PointProgress, ReviewQueue, store, stored
from source.tools.Tool import Tool

# The score of an outline is an estimate of its overlap (IoU) with the one that would be drawn by hand. On 900 corals,
# the outlines below the first value were useless half of the time, and below the second one good half of the time.
SKIP_SCORE = 0.40
REVIEW_SCORE = 0.65

# An outline that loses more than this to the regions around it is worth a look; one that is nearly all somebody
# else's is not made (two points on the same coral).
REVIEW_LOST = 0.35
SKIP_LOST = 0.80

# smaller outlines, in pixels of the map, are not made
MIN_AREA_PX = 30

# distances on the screen, in pixels
DRAG_DISTANCE = 12
# a stroke takes a point every this many (screen pixels), and is simplified to within this
STROKE_STEP = 3
STROKE_TOLERANCE = 1.0
MAX_STROKE_POINTS = 300
PICK_DISTANCE = 18
MARKER_RADIUS = 4

# other points considered around a coral
NEIGHBOURS = 60

# the points are written to disk this long after the last change (ms)
SAVE_DELAY = 1500

# a point that gave no outline is reviewed in a view this wide (mm), or around its line
MISSING_VIEW_MM = 200.0


class IsolateSession(object):
    """
    The points placed on a map, which stay there until they are run or deleted, whatever tool is used meanwhile.
    """

    def __init__(self):

        self.points = []     # list of IsolatePoint
        self.skipped = []    # those of them that gave nothing the last time
        self.undone = []     # what undo took back, for redo: ("add" or "remove", list of points)
        self.done = []       # what can be undone, in order
        self.runs = []       # (undo operation, points it consumed, regions to review, what else it did)
        self.review = ReviewQueue()      # the regions to review, the worst of each run first
        self.missing = PointProgress()   # the review of the points that gave no outline

    def add(self, point):
        self.points.append(point)

    def remove(self, point):
        self.points = [p for p in self.points if p is not point]
        self.skipped = [p for p in self.skipped if p is not point]

    def replayExtra(self, extra, undone):
        """
        Undo or redo what else a run did.
        """

    def isSkipped(self, point):
        return any(p is point for p in self.skipped)


class MissingCoral(object):
    """
    A point that gave no outline, as something to review: a coral to outline with another tool.
    """

    def __init__(self, point):
        self.point = point
        self.id = ",".join("{:.1f}".format(v) for v in np.ravel(point.toList()))


class Proposal(object):
    """
    An outline that may become a region.
    """

    def __init__(self, point, isolate, score, least=SKIP_SCORE, always_review=False, anchor=None):

        self.point = point                    # what it was asked for with
        self.isolate = isolate                # None if nothing was found
        self.score = score                    # how good it is expected to be: the best ones go first
        self.least = least                    # it is not made below this score
        self.always_review = always_review
        # a point (x, y) inside it: what is cut off from there is lost
        self.anchor = anchor if anchor is not None else point.center()


class IsolateWorker(QThread):
    """
    Runs the network on the corals it is handed, so that the window goes on responding.
    It is given copies of the pieces of map it needs, and never touches the map or the project.
    """

    loaded = pyqtSignal()
    outlined = pyqtSignal(int, object)
    failed = pyqtSignal(str)

    def __init__(self, segmenter_class, model_path, device, pixel_size):
        super(IsolateWorker, self).__init__()

        self.segmenter_class = segmenter_class
        self.model_path = model_path
        self.device = device
        self.pixel_size = pixel_size
        self.jobs = queue.Queue()
        self.cancelled = False

    def submit(self, index, crop, box, point, negatives):
        self.jobs.put((index, crop, box, point, negatives))

    def stop(self):
        self.cancelled = True
        self.jobs.put(None)

    def run(self):

        network = None
        try:
            network = ritmutils.load_is_model(self.model_path, self.device, cpu_dist_maps=False)
            segmenter = self.segmenter_class(network, self.device, self.pixel_size)
            self.loaded.emit()

            while not self.cancelled:
                job = self.jobs.get()
                if job is None:
                    break
                index, crop, box, point, negatives = job
                isolate = segmenter.segment(crop, box, point, negatives)
                if not self.cancelled:
                    self.outlined.emit(index, isolate)

        except Exception as e:
            if not self.cancelled:
                self.failed.emit(Device.failureMessage(e, self.device))
        finally:
            segmenter = None
            network = None
            Device.releaseMemory()


class IsolateClicker(Tool):
    """
    Place a point on each coral of the map, then outline them all at once.
    """

    # the sessions belong to the maps, and are shared by the two viewers
    sessions = weakref.WeakKeyDictionary()

    # what the tools derived from this one do in their own way
    TAG = "ISOLATE"
    TITLE = "Isolate Clicker"
    POINTS_FILE = "isolate_points.json"
    session_class = IsolateSession
    segmenter_class = IsolateSegmenter

    def __init__(self, viewerplus):
        super(IsolateClicker, self).__init__(viewerplus)

        self.active = False
        self.markers = []
        self.press = None        # where the left button went down
        self.drag_line = None    # the line being dragged
        self.drag_dot = None     # the middle of it, which is the point the coral is outlined from
        self.stroke = None       # the points of a stroke being painted (SHIFT + ALT), or None
        self.drag_path = None    # the stroke being painted
        self.show_help = False   # with points on the map the usage is shown on request, to leave the map in sight

        self.worker = None
        self.resetRun()

        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(SAVE_DELAY)
        self.save_timer.timeout.connect(self.savePoints)
        self.unsaved = None      # (key, session) waiting to be written

        self.viewerplus.activeImageChanged.connect(self.imageChanged)
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.quitting)

        message = "<p><i>Outline many corals at once: one point on each</i></p>"
        message += "<p>- SHIFT + LMB to place a point on a coral<br/>\
                    - SHIFT + LMB + drag across a coral to also tell its size<br/>\
                    &nbsp;&nbsp;(for the small, the large and the uncertain ones)<br/>"
        message += "- SHIFT + " + ("OPTION" if sys.platform == "darwin" else "ALT") + \
                   " + LMB + drag to paint along a coral<br/>\
                    &nbsp;&nbsp;(for crescents and other shapes a line does not fit)<br/>\
                    - SHIFT + RMB to remove a point<br/>\
                    - CTRL + Z to undo, CTRL + SHIFT + Z to redo</p>"
        message += "<p>Place one on every coral without an outline, then <b>Run</b> (or SPACEBAR).<br/>\
                    Each point also tells the others where they end.</p>"
        self.tool_message = message

    # ------------------------------------------------------------------ the points of a map

    def session(self):

        image = self.viewerplus.image
        if image is None:
            return None

        session = self.sessions.get(image)
        if session is None:
            session = self.session_class()
            self.sessions[image] = session
            self.loadSession(session)

        return session

    def loadSession(self, session):
        """
        What was written of the session of a map, if anything.
        """
        session.points = self.loadPoints()
        data = stored(self.viewerplus.image, self.TAG)
        session.review.readDict(data)
        self.loadSkipped(session, data)
        session.missing.readDict(data.get("missing", {}))

    def keepReview(self):
        """
        Keep what is left to review with the map.
        """
        session = self.session()
        if session is not None:
            store(self.viewerplus.image, self.TAG, self.reviewData(session))

    def reviewData(self, session):
        """
        What to keep of the review of a map; nothing, if there is nothing to review.
        """
        if not session.review.places and not session.skipped:
            return None
        data = session.review.toDict()
        # the points in orange
        data["skipped"] = [point.toList() for point in session.skipped]
        ids = set(MissingCoral(point).id for point in session.skipped)
        session.missing.checked &= ids
        data["missing"] = session.missing.toDict()
        return data

    def loadSkipped(self, session, data):

        skipped = data.get("skipped", [])
        session.skipped = [point for point in session.points if point.toList() in skipped]

    def sessionData(self, session):
        """
        What to write of a session; nothing, if there is nothing to keep.
        """
        return [point.toList() for point in session.points]

    def pointsFile(self):
        return os.path.join(self.viewerplus.taglab_dir, "autosave", self.POINTS_FILE)

    def pointsKey(self):
        """
        What identifies a map in the file of the points, or None if the project was never saved.
        """
        project, image = self.viewerplus.project, self.viewerplus.image
        if project is None or image is None or not project.filename:
            return None
        return os.path.abspath(os.path.join(self.viewerplus.taglab_dir, project.filename)) + "|" + str(image.id)

    def readPointsFile(self):
        try:
            with open(self.pointsFile(), "r") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def loadPoints(self):

        key = self.pointsKey()
        if key is None:
            return []
        try:
            return [pointFromList(values) for values in self.readPointsFile().get(key, [])]
        except (TypeError, ValueError):
            return []

    def pointsChanged(self):
        """
        Show the points as they are now, and write them shortly, so that they outlive a crash.
        """
        self.unsaved = (self.pointsKey(), self.session())
        self.save_timer.start()
        self.drawMarkers()
        self.updatePanel()

    def savePoints(self):

        self.save_timer.stop()
        if self.unsaved is None:
            return
        key, session = self.unsaved
        self.unsaved = None
        if key is None or session is None:
            return

        try:
            data = self.readPointsFile()
            data.pop(key, None)
            values = self.sessionData(session)
            if values:
                data[key] = values

            filename = self.pointsFile()
            os.makedirs(os.path.dirname(filename), exist_ok=True)
            with open(filename + ".tmp", "w") as f:
                json.dump(data, f)
            os.replace(filename + ".tmp", filename)
        except OSError as e:
            self.log.emit("[TOOL][" + self.TAG + "] The points could not be written: " + str(e))

    # ------------------------------------------------------------------ being switched on and off

    def activate(self):

        self.active = True
        self.dropOutlined()
        self.drawMarkers()
        self.updatePanel()

    def deactivate(self):

        self.stopRun(keep=True)
        self.cancelDrag()
        self.savePoints()
        self.active = False
        self.undrawMarkers()
        self.viewerplus.clearMessage()

    def reset(self):
        """
        Called when ESCAPE is pressed, and in several other cases, such as a click on the other viewer: the points
        placed are not thrown away, and a run goes on.
        """
        self.cancelDrag()

    def imageClosing(self):
        """
        The viewer is about to let its map go.
        """
        self.stopRun(keep=False)
        self.cancelDrag()
        self.savePoints()
        self.undrawMarkers()

    def imageChanged(self, image=None):

        if self.active:
            self.drawMarkers()
            self.updatePanel()

    def quitting(self):

        self.stopRun(keep=False)
        self.savePoints()

    # ------------------------------------------------------------------ drawing

    def undrawMarkers(self):

        for item in self.markers:
            self.viewerplus.scene.removeItem(item)
        self.markers = []

    def drawMarkers(self):

        self.undrawMarkers()
        session = self.session()
        if not self.active or session is None:
            return

        for point in session.points:
            color = QColor(255, 140, 0) if session.isSkipped(point) else QColor(0, 220, 0)
            if point.isStroke():
                self.markers.append(self.addStroke(point.polyline(), color))
            elif point.isLine():
                self.markers.append(self.addLine(point.x, point.y, point.x2, point.y2, color))
            x, y = point.center()
            self.markers.append(self.addDot(x, y, color))

    def addDot(self, x, y, color):

        r = MARKER_RADIUS
        # the same size on the screen at any zoom, or hundreds of points would not be seen from afar
        item = QGraphicsEllipseItem(-r, -r, 2 * r, 2 * r)
        item.setFlag(QGraphicsEllipseItem.ItemIgnoresTransformations)
        item.setPos(QPointF(x, y))
        item.setPen(QPen(Qt.white, 1))
        item.setBrush(QBrush(color))
        item.setZValue(6)
        self.viewerplus.scene.addItem(item)
        return item

    def addStroke(self, points, color):

        path = QPainterPath(QPointF(*points[0]))
        for x, y in points[1:]:
            path.lineTo(QPointF(x, y))
        pen = QPen(color, 3)
        pen.setCosmetic(True)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        item = self.viewerplus.scene.addPath(path, pen, QBrush(Qt.NoBrush))
        item.setZValue(6)
        return item

    def addLine(self, x, y, x2, y2, color):

        pen = QPen(color, 2)
        pen.setCosmetic(True)
        item = self.viewerplus.scene.addLine(x, y, x2, y2, pen)
        item.setZValue(6)
        return item

    def updatePanel(self):

        if not self.active:
            return

        session = self.session()
        if session is None:
            self.viewerplus.showMessage(self.panelText(""))
            return

        if self.isRunning():
            done, total = len(self.results), len(self.run_points)
            text = "<p><b>Outlining {:d} of {:d}...</b>{:s}</p>".format(min(done + 1, total), total, self.timeLeft())
            text += "<p>You can pan and zoom meanwhile. Stop keeps the outlines made so far.</p>"
            self.viewerplus.showMessage(self.panelText(text, usage=False),
                                        actions=[("Stop", self.stopAndKeep), ("Move", self.movePanel)])
            return

        n = len(session.points)
        text = "<p><b>{:d} {:s}</b>".format(n, "point" if n == 1 else "points")
        if session.skipped:
            text += "<br/>{:d} in orange gave no outline: outline them with any tool, going through them with " \
                    "the review (V), or drag across them".format(len(session.skipped))
        text += "</p>"

        actions = []
        if n > 0:
            actions.append(("Run", self.apply))
            actions.append(("Clear points", self.clearPoints))
        review = self.reviewText(actions)
        if review:
            text += "<p>{:s}</p>".format(review)

        started = n > 0 or len(review) > 0
        if started:
            actions.append(("Hide help" if self.show_help else "Help", self.toggleHelp))
            actions.append(("Move", self.movePanel))

        self.viewerplus.showMessage(self.panelText(text, usage=self.show_help or not started), actions=actions)

    def toggleHelp(self):

        self.show_help = not self.show_help
        self.updatePanel()

    def movePanel(self):
        self.viewerplus.toolsMessagePanel.switchPosition()

    def panelText(self, text, usage=True):
        return '<div style="text-align: left;">' + (self.tool_message if usage else "") + text + '</div>'

    def timeLeft(self):

        done = len(self.results)
        if done < 3 or self.first_result is None:
            return ""
        seconds = (time.time() - self.first_result) / (done - 1) * (len(self.run_points) - done)
        if seconds < 60:
            return " less than a minute left"
        return " about {:d} min left".format(int(round(seconds / 60.0)))

    # ------------------------------------------------------------------ placing points

    def leftPressed(self, x, y, mods=None):

        if mods is None or not (mods & Qt.ShiftModifier) or self.isRunning() or self.session() is None:
            return
        self.press = (x, y)
        # with ALT (OPTION on a Mac) too, a stroke is painted along the coral
        self.stroke = [(x, y)] if mods & Qt.AltModifier else None

    def mouseMove(self, x, y, mods=None):

        if self.press is None:
            return

        if self.stroke is not None:
            self.paint(x, y)
            return

        x0, y0 = self.press
        far = np.hypot(x - x0, y - y0) * self.viewerplus.zoom_factor >= DRAG_DISTANCE
        if self.drag_line is None and far:
            self.drag_line = self.addLine(x0, y0, x, y, QColor(0, 220, 0))
            # the middle of the line, where the coral is outlined from: it must land on the coral
            self.drag_dot = self.addDot((x0 + x) / 2.0, (y0 + y) / 2.0, QColor(0, 220, 0))
        elif self.drag_line is not None:
            self.drag_line.setLine(x0, y0, x, y)
            self.drag_dot.setPos(QPointF((x0 + x) / 2.0, (y0 + y) / 2.0))

    def leftReleased(self, x, y):

        if self.press is None:
            return

        x0, y0 = self.press
        if self.stroke is not None:
            self.paint(x, y)
            point = self.strokePoint()
            self.cancelDrag()
        else:
            dragged = self.drag_line is not None and \
                np.hypot(x - x0, y - y0) * self.viewerplus.zoom_factor >= DRAG_DISTANCE
            self.cancelDrag()
            point = IsolatePoint(x0, y0, x, y) if dragged else IsolatePoint(x0, y0)

        cx, cy = point.center()
        if self.viewerplus.annotations.clickedBlob(cx, cy) is not None:
            self.viewerplus.showWarning("There is already an outline here")
            return

        session = self.session()
        session.add(point)
        session.done.append(("add", [point]))
        session.undone = []
        self.pointsChanged()

    def paint(self, x, y):
        """
        The stroke goes on to (x, y).
        """
        zoom = self.viewerplus.zoom_factor
        lx, ly = self.stroke[-1]
        if np.hypot(x - lx, y - ly) * zoom < STROKE_STEP:
            return
        self.stroke.append((x, y))

        if self.drag_path is None:
            x0, y0 = self.stroke[0]
            if max(np.hypot(px - x0, py - y0) for px, py in self.stroke) * zoom < DRAG_DISTANCE:
                return
            self.drag_path = self.addStroke(self.stroke, QColor(0, 220, 0))
            self.drag_dot = self.addDot(0.0, 0.0, QColor(0, 220, 0))
        else:
            path = self.drag_path.path()
            path.lineTo(QPointF(x, y))
            self.drag_path.setPath(path)
        # the point halfway along it, where the coral is outlined from: it must be on the coral
        self.drag_dot.setPos(QPointF(*StrokePoint(self.stroke).center()))

    def strokePoint(self):
        """
        What the stroke painted is: a point, if it is too short to be a stroke.
        """
        x0, y0 = self.stroke[0]
        zoom = self.viewerplus.zoom_factor
        if self.drag_path is None or len(self.stroke) < 2:
            return IsolatePoint(x0, y0)

        # simplified to within a pixel of the screen, which keeps its shape and not the tremor of the hand
        points = np.array(self.stroke, dtype=np.float32).reshape(-1, 1, 2)
        tolerance = STROKE_TOLERANCE / max(zoom, 1e-6)
        while True:
            simple = cv2.approxPolyDP(points, tolerance, False).reshape(-1, 2)
            if len(simple) <= MAX_STROKE_POINTS:
                break
            tolerance *= 1.5
        return StrokePoint(np.round(simple.astype(np.float64), 1))

    def cancelDrag(self):

        self.press = None
        self.stroke = None
        if self.drag_path is not None:
            self.viewerplus.scene.removeItem(self.drag_path)
            self.drag_path = None
        if self.drag_line is not None:
            self.viewerplus.scene.removeItem(self.drag_line)
            self.drag_line = None
        if self.drag_dot is not None:
            self.viewerplus.scene.removeItem(self.drag_dot)
            self.drag_dot = None

    def rightPressed(self, x, y, mods=None):

        session = self.session()
        if mods is None or not (mods & Qt.ShiftModifier) or self.isRunning() or session is None or not session.points:
            return

        def distance(point):
            return min(np.hypot(px - x, py - y) for px, py in point.along(np.linspace(0.0, 1.0, 41)))

        nearest = min(session.points, key=distance)
        if distance(nearest) * self.viewerplus.zoom_factor > PICK_DISTANCE:
            return

        session.remove(nearest)
        session.done.append(("remove", [nearest]))
        session.undone = []
        self.pointsChanged()

    def clearPoints(self):

        session = self.session()
        if session is None or not session.points or self.isRunning():
            return

        answer = QMessageBox.question(self.viewerplus, self.TITLE,
                                      "Remove the {:d} points from this map?".format(len(session.points)),
                                      QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return

        session.done.append(("remove", list(session.points)))
        session.undone = []
        session.points = []
        session.skipped = []
        self.pointsChanged()

    def undo_click(self):
        """
        Take back the last point placed or removed. Returns False if there is none, for the undo to go on to the
        regions.
        """
        session = self.session()
        if self.isRunning():
            return True
        if session is None or not session.done:
            return False

        what, points = session.done.pop()
        session.undone.append((what, points))
        self.applyClicks("remove" if what == "add" else "add", points)
        return True

    def redo_click(self):

        session = self.session()
        if self.isRunning():
            return True
        if session is None or not session.undone:
            return False

        what, points = session.undone.pop()
        session.done.append((what, points))
        self.applyClicks(what, points)
        return True

    def applyClicks(self, what, points):

        session = self.session()
        for point in points:
            if what == "add":
                session.add(point)
            else:
                session.remove(point)
        self.pointsChanged()

    # ------------------------------------------------------------------ running

    def resetRun(self):

        self.run_points = []
        self.run_negatives = []
        self.results = {}        # index of the point: Isolate or None
        self.next_job = 0
        self.first_result = None

    def isRunning(self):
        return self.worker is not None

    def apply(self):
        """
        Outline all the points (the Run button, or SPACEBAR).
        """
        session = self.session()
        if self.isRunning() or session is None:
            return
        self.dropOutlined()
        points = self.pointsToRun()
        if not points:
            self.viewerplus.showWarning(self.nothingToRun())
            return

        model_path = os.path.join(self.viewerplus.taglab_dir, "models", "ritm_corals.pth")
        if not os.path.exists(model_path):
            box = QMessageBox()
            box.setText("The network of the positive/negative clicks tool was not found. You might need to run update.py.")
            box.exec()
            return

        self.cancelDrag()
        self.log.emit("[TOOL][{:s}] Run begins on {:d} points.".format(self.TAG, len(points)))

        self.resetRun()
        self.run_points = points
        self.run_negatives = np.array([point.center() for point in self.run_points] + self.regionCenters())

        self.worker = IsolateWorker(self.segmenter_class, model_path, Device.bestDevice(), self.viewerplus.image.pixelSize())
        self.worker.loaded.connect(self.workerLoaded)
        self.worker.outlined.connect(self.workerOutlined)
        self.worker.failed.connect(self.workerFailed)
        self.worker.start()
        self.updatePanel()

    def pointsToRun(self):
        return list(self.session().points)

    def nothingToRun(self):
        return "Place a point on each coral first"

    def regionCenters(self):
        """
        A point inside each region of the map.
        """
        centers = []
        for blob in self.viewerplus.annotations.seg_blobs:
            x, y = float(blob.centroid[0]), float(blob.centroid[1])
            contour = np.round(blob.contour).astype(np.int32).reshape(-1, 1, 2)
            if len(contour) < 3:
                continue
            if cv2.pointPolygonTest(contour, (x, y), False) <= 0:
                mask = np.pad(blob.getMask().astype(np.uint8), 1)
                inside = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
                row, column = np.unravel_index(inside.argmax(), inside.shape)
                x, y = float(column - 1 + blob.bbox[1]), float(row - 1 + blob.bbox[0])
            centers.append((x, y))
        return centers

    def workerLoaded(self):

        if self.worker is not None and self.sender() is self.worker:
            # one to work on and one waiting
            self.feed()
            self.feed()

    def feed(self):
        """
        Hand the worker the next coral, with the piece of map around it.
        """
        if self.next_job >= len(self.run_points):
            return

        index = self.next_job
        self.next_job += 1
        point = self.run_points[index]

        segmenter = self.segmenter_class(None, None, self.viewerplus.image.pixelSize())
        left, top, side = segmenter.cropBox(point)
        piece = self.viewerplus.img_map.copy(left, top, side, side)
        if side > MAX_CROP_PX:
            piece = piece.scaled(MAX_CROP_PX, MAX_CROP_PX, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        crop = qimageToNumpyArray(piece.convertToFormat(QImage.Format_RGB32))

        x, y = point.center()
        distances = np.hypot(self.run_negatives[:, 0] - x, self.run_negatives[:, 1] - y)
        order = [i for i in np.argsort(distances)[:NEIGHBOURS + 1] if i != index][:NEIGHBOURS]
        negatives = [tuple(self.run_negatives[i]) for i in order]

        self.worker.submit(index, crop, (left, top, side), point, negatives)

    def workerOutlined(self, index, isolate):

        # what a stopped worker had still to say is not for this run
        if self.worker is None or self.sender() is not self.worker:
            return

        if self.first_result is None:
            self.first_result = time.time()
        self.results[index] = isolate

        if len(self.results) >= len(self.run_points):
            self.stopRun(keep=True)
        else:
            self.feed()
            self.updatePanel()

    def workerFailed(self, message):

        if self.worker is None or self.sender() is not self.worker:
            return

        self.stopRun(keep=True)
        box = QMessageBox()
        box.setText(message)
        box.exec()

    def stopAndKeep(self):
        self.stopRun(keep=True)

    def stopRun(self, keep):
        """
        End the run, if there is one. If keep is True the outlines made so far become regions.
        """
        if self.worker is None:
            return

        worker = self.worker
        self.worker = None
        worker.stop()
        worker.wait()

        results, points = self.results, self.run_points
        self.resetRun()

        if keep and results:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self.createRegions([(points[i], isolate) for i, isolate in results.items()])
            finally:
                QApplication.restoreOverrideCursor()

        self.updatePanel()

    # ------------------------------------------------------------------ from outlines to regions

    def proposals(self, outlines):
        """
        The outlines that may become regions, from the results of a run.
        """
        return [Proposal(point, isolate, isolate.score if isolate is not None else -1.0) for point, isolate in outlines]

    def runBegun(self):
        """
        Called before the regions are made.
        """

    def prepareRegion(self, blob, proposal):
        """
        Called before a region is added to the map.
        """

    def regionsMade(self, made, outlines):
        """
        Called when the regions have been added, before the step to undo is closed. made is a list of
        (proposal, region). Returns what else the run did, for the session to undo and redo.
        """
        return None

    def createRegions(self, outlines):
        """
        Make regions of the outlines, a list of (point, result), in one step to undo. The surest come first: the
        others keep off them, and all of them keep off the regions that were already there.
        """

        viewer, session = self.viewerplus, self.session()
        existing = list(viewer.annotations.seg_blobs)
        width, height = viewer.img_map.width(), viewer.img_map.height()

        self.runBegun()
        matches = viewer.project.matchSnapshot(viewer.image)
        last_operation = viewer.undo_data.lastOperation()

        made, review = [], []
        taken = []    # (mask, bbox) of the regions made so far

        for proposal in sorted(self.proposals(outlines), key=lambda p: p.score, reverse=True):

            if proposal.isolate is None or proposal.score < proposal.least:
                continue
            clipped = self.clip(proposal.isolate, proposal.anchor, existing, taken, width, height)
            if clipped is None:
                continue

            mask, left, top, lost = clipped
            blobs = viewer.annotations.blobsFromMask(mask.astype(np.uint8), left, top, 0)
            if not blobs:
                continue

            blob = max(blobs, key=lambda b: b.area)
            taken.append((mask, [top, left, mask.shape[1], mask.shape[0]]))
            self.prepareRegion(blob, proposal)
            viewer.addBlob(blob, selected=False, redraw=False)
            self.blobInfo.emit(blob, "[TOOL][" + self.TAG + "][BLOB-CREATED]")
            made.append((proposal, blob))

            score = proposal.score - max(0.0, lost - REVIEW_LOST)
            if proposal.always_review or score < REVIEW_SCORE:
                review.append((score, blob))

        consumed = []
        for point, _ in outlines:
            if any(proposal.point is point for proposal, _ in made):
                consumed.append(point)
                session.remove(point)
        session.skipped = [point for point, _ in outlines if any(point is p for p in session.points)]
        # those that failed again are to be reviewed again
        session.missing.restart()
        session.done = []
        session.undone = []

        created = [blob for _, blob in made]
        if created:
            viewer.project.updateCorrespondences("ADD", viewer.image, created, None, "")
        extra = self.regionsMade(made, outlines)
        for change in viewer.project.matchChanges(matches):
            viewer.undo_data.setMatches(*change)
        viewer.saveUndo()

        review.sort(key=lambda r: r[0])
        # what is left of the runs before comes first
        session.review.dropChecked()
        session.review.add([blob for _, blob in review])
        operation = viewer.undo_data.lastOperation()
        if operation is not last_operation:
            session.runs.append((operation, consumed, [blob for _, blob in review], extra))
        self.keepReview()

        viewer.resetSelection()
        for _, blob in review:
            viewer.addToSelectedList(blob, redraw=False)
        viewer.scene.invalidate()

        self.pointsChanged()

        text = self.runSummary(len(created), len(review), len(session.skipped), extra)
        viewer.showWarning(text, 8000)
        self.log.emit("[TOOL][" + self.TAG + "] Run ends: " + text)

    def runSummary(self, created, review, skipped, extra):

        text = "{:d} outlined".format(created)
        if review:
            text += ", {:d} to review (selected)".format(review)
        if skipped:
            text += ", {:d} without an outline (in orange, and in the review)".format(skipped)
        return text

    # ------------------------------------------------------------------ the points that gave no outline

    def missingCorals(self):
        """
        The points in orange, as things to review.
        """
        session = self.session()
        return [MissingCoral(point) for point in session.skipped] if session is not None else []

    def isOutlined(self, point):
        x, y = point.center()
        return self.viewerplus.annotations.clickedBlob(x, y) is not None

    def missingToReview(self):
        """
        Those that have not been outlined since, with another tool.
        """
        return [item for item in self.missingCorals() if not self.isOutlined(item.point)]

    def missingBox(self, item):

        point = item.point
        if point.isLine():
            side = max(point.length() * 1.6, 96.0)
        else:
            side = max(MISSING_VIEW_MM / max(self.viewerplus.image.pixelSize(), 1e-6), 96.0)
        x, y = point.center()
        return [y - side / 2.0, x - side / 2.0, side, side]

    def dropOutlined(self):
        """
        The points in orange that have been outlined since, with another tool, are done with: they are not run again.
        """
        session = self.session()
        if session is None or self.isRunning():
            return
        outlined = [point for point in session.skipped if self.isOutlined(point)]
        if not outlined:
            return
        for point in outlined:
            session.remove(point)
        session.done = []
        session.undone = []
        self.keepReview()
        self.pointsChanged()

    def removeMissing(self, item):
        """
        A point in orange that is not on a coral.
        """
        session = self.session()
        if session is None or self.isRunning():
            return
        session.remove(item.point)
        session.done.append(("remove", [item.point]))
        session.undone = []
        self.keepReview()
        self.pointsChanged()

    def clip(self, isolate, anchor, existing, taken, width, height):
        """
        The part of an outline that is on the map and on no other region, as (mask, left, top, fraction lost), or
        None if too little remains.
        """

        mask, left, top = isolate.mask, isolate.left, isolate.top
        x, y = anchor

        # to the map
        a, b = max(0, -top), min(mask.shape[0], height - top)
        c, d = max(0, -left), min(mask.shape[1], width - left)
        if b <= a or d <= c:
            return None
        before = int(mask.sum())
        mask = mask[a:b, c:d].astype(np.uint8).copy()
        left, top = left + c, top + a

        # off the others
        box = [top, left, mask.shape[1], mask.shape[0]]
        on_map = int(mask.sum())
        for blob in existing:
            if checkIntersection(box, blob.bbox):
                paintMask(mask, box, blob.getMask().astype(np.uint8), blob.bbox, 0)
        for other, other_box in taken:
            if checkIntersection(box, other_box):
                paintMask(mask, box, other.astype(np.uint8), other_box, 0)

        if int(mask.sum()) < on_map:
            # what is left may hang on by slivers
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        if not mask.any():
            return None

        mask = componentAt(mask > 0, y - top, x - left)
        area = int(mask.sum())
        lost = 1.0 - area / float(before)
        if area < MIN_AREA_PX or lost > SKIP_LOST:
            return None

        return mask, left, top, lost

    # ------------------------------------------------------------------ undo of a run

    def operationUndone(self, operation):
        """
        The viewer has undone an operation: if it was a run, its points come back.
        """
        self.replayRun(operation, undone=True)

    def operationRedone(self, operation):
        self.replayRun(operation, undone=False)

    def replayRun(self, operation, undone):

        session = self.session()
        if session is None:
            return

        for run_operation, consumed, review, extra in session.runs:
            if run_operation is operation:
                for point in consumed:
                    session.remove(point)
                    if undone:
                        session.add(point)
                session.replayExtra(extra, undone)
                if undone:
                    session.review.remove([blob.id for blob in review])
                else:
                    session.review.add(review)
                session.done = []
                session.undone = []
                self.keepReview()
                self.pointsChanged()
                return

    # ------------------------------------------------------------------ review

    def regionsToReview(self):

        """
        The regions that have not been reviewed.
        """
        session = self.session()
        return session.review.left(self.regionsOfReview()) if session is not None else []

    def regionsOfReview(self):
        """
        All of them, reviewed or not.
        """
        session = self.session()
        if session is None or not session.review.places:
            return []
        return session.review.present(self.viewerplus.annotations.seg_blobs)

    def review(self):
        """
        Go over what was put up for review, with any tool.
        """
        self.viewerplus.review.start(OUTLINES)

    def reviewText(self, actions):
        """
        What the panel says of the review. Its button is added to the others.
        """
        left = self.regionsToReview()
        if not left:
            return ""
        begun = len(left) < len(self.regionsOfReview()) or self.session().review.current is not None
        actions.append(("Continue review" if begun else "Review", self.review))
        return "<b>{:d} to review</b>, with any tool (V)".format(len(left))
