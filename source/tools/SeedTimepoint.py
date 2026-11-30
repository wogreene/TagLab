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

import os
import weakref

import cv2
import numpy as np
import pandas as pd

from PyQt5.QtCore import Qt, QPointF, QSettings, QThread, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QPainterPath, QPen, QPolygonF
from PyQt5.QtWidgets import QDialog, QGraphicsRectItem, QMessageBox

from source import AutoFit
from source.FreeTransform import FreeTransform
from source.IsolateSegmenter import IsolatePoint
from source.QtImportTimepointDialog import QtImportTimepointDialog
from source.ReviewQueue import Progress, inSight, stored
from source.RegionTransfer import find_table, link_orientation, pixel_matrix
from source.SeedSegmenter import SeedPoint, SeedResult, SeedSegmenter, poleAndAxis
from source.tools.IsolateClicker import IsolateClicker, IsolateSession, Proposal, SKIP_SCORE

# below the first probability of being alive a colony is taken for dead, below the second its outline is to be reviewed
DEAD_BELOW = 0.35
REVIEW_BELOW = 0.65

# what became of the old outlines
PENDING, DONE, DEAD, EXCLUDED, COVERED = "pending", "done", "dead", "excluded", "covered"

# the dead ones that have been looked at are shown darker
CHECKED = "checked"

COLORS = {PENDING: QColor(0, 230, 255), DEAD: QColor(255, 60, 60), CHECKED: QColor(140, 30, 30),
          COVERED: QColor(170, 170, 170)}

# the outlines shown are simplified to this (pixels of the map)
SIMPLIFY = 1.0

# on the screen, in pixels
HANDLE_SIZE = 12
HANDLE_DISTANCE = 12

# how much of the map around the outlines the automatic fit looks at (pixels of the map)
FIT_BORDER = 500


class OldOutline(object):
    """
    A region of the other timepoint.
    """

    def __init__(self, blob):
        self.id = blob.id
        self.class_name = blob.class_name
        self.group = blob.group
        self.contour = simplified(blob.contour)
        self.holes = [simplified(hole) for hole in blob.inner_contours if len(hole) > 2]
        mask = blob.getMask().astype(np.uint8)
        # a point that is certainly inside
        self.pole, _ = poleAndAxis(mask, int(blob.bbox[1]), int(blob.bbox[0]))


def simplified(contour):

    points = np.asarray(contour, dtype=np.float32).reshape(-1, 1, 2)
    if len(points) < 8:
        return points.reshape(-1, 2).astype(np.float64)
    return cv2.approxPolyDP(points, SIMPLIFY, True).reshape(-1, 2).astype(np.float64)


class SeedSession(IsolateSession):
    """
    The outlines of another timepoint over a map, and where they have been put.
    """

    def __init__(self):
        super(SeedSession, self).__init__()

        self.source_id = None      # the other map
        self.outlines = []         # list of OldOutline
        self.status = {}           # id of the outline: what became of it (pending if it is not here)
        self.start = np.eye(3)     # from the pixels of the other map to those of this one, before any fitting
        self.transform = None      # FreeTransform
        self.fitting = True        # the handles are shown
        self.link = True
        self.dead = Progress()     # the review of the dead colonies
        self.others = {}           # what was made of the outlines of other timepoints, as it is kept: {id: data}

    def deadOutlines(self):
        return [outline for outline in self.outlines if self.statusOf(outline) == DEAD]

    def matrix(self):
        return self.transform.matrix() @ self.start

    def statusOf(self, outline):
        return self.status.get(outline.id, PENDING)

    def replayExtra(self, extra, undone):
        for blob_id, (before, after) in (extra or {}).items():
            self.status[blob_id] = before if undone else after

    def add(self, point):
        # the seeds are not points of the map: they are made when needed
        if not isinstance(point, SeedPoint):
            super(SeedSession, self).add(point)


class FitWorker(QThread):

    fitted = pyqtSignal(object, float, float)
    failed = pyqtSignal(str)

    def __init__(self, *arguments):
        super(FitWorker, self).__init__()
        self.arguments = arguments

    def run(self):
        try:
            self.fitted.emit(*AutoFit.fit(*self.arguments))
        except AutoFit.AutoFitError as e:
            self.failed.emit(str(e))
        except Exception as e:
            self.failed.emit("The DEMs could not be compared: " + str(e))


class SeedTimepoint(IsolateClicker):
    """
    Outline again the corals that were outlined at another timepoint.
    """

    sessions = weakref.WeakKeyDictionary()

    # the groups of some regions changed: the table of the regions does not follow them by itself
    regionsGrouped = pyqtSignal()

    TAG = "SEED"
    TITLE = "Seed from Timepoint"
    POINTS_FILE = "seed_timepoint.json"
    session_class = SeedSession
    segmenter_class = SeedSegmenter

    def __init__(self, viewerplus):
        super(SeedTimepoint, self).__init__(viewerplus)

        self.paths = []          # the outlines drawn: (item, status)
        self.handles = []        # (kind, index, item)
        self.frame_item = None
        self.grabbed = None      # what is being dragged: (kind, index, x, y)
        self.fit_worker = None
        self.places = None       # outlines as placed now: {id: (contour, holes, pole)}

        message = "<p><i>Outline again the corals of another timepoint</i></p>"
        message += "<p><b>Fit</b> its outlines to this map, as with a free transform:<br/>\
                    - drag a corner to scale (SHIFT: freely), a side to stretch<br/>\
                    - CTRL (Cmd) + drag a corner to distort<br/>\
                    - SHIFT + drag inside to move, outside to rotate<br/>\
                    - CTRL + Z to undo, CTRL + SHIFT + Z to redo</p>"
        message += "<p><b>Lock</b> the fit to place further points, as in the Isolate Clicker:<br/>\
                    - SHIFT + LMB, or SHIFT + LMB + drag across a coral<br/>\
                    - SHIFT + RMB to leave out an outline or a point</p>"
        message += "<p>Then <b>Run</b> (or SPACEBAR). Colonies that seem dead stay in red, without a new outline.</p>"
        self.tool_message = message

    # ------------------------------------------------------------------ the other timepoint

    def sourceImage(self):

        session = self.session()
        project = self.viewerplus.project
        if session is None or project is None or session.source_id is None:
            return None
        return project.getImageFromId(session.source_id)

    def hasOutlines(self):
        session = self.session()
        return session is not None and session.transform is not None and self.sourceImage() is not None

    def chooseTimepoint(self):

        viewer = self.viewerplus
        target, project = viewer.image, viewer.project
        if target is None or self.isBusy():
            return

        sources = [image for image in project.images
                   if image is not target and len(image.annotations.seg_blobs) > 0]
        if not sources:
            viewer.showWarning("No other timepoint of this project has regions")
            return

        # suggest the latest timepoint that is not after this one
        default = 0
        for i, image in enumerate(sources):
            if image.acquisition_date and target.acquisition_date and image.acquisition_date <= target.acquisition_date:
                default = i

        items = ["%s  (%s) - %d regions" % (image.name, image.acquisition_date, len(image.annotations.seg_blobs))
                 for image in sources]
        settings = QSettings("VCLAB", "TagLab")
        dialog = QtImportTimepointDialog(
            viewer, items, default, settings.value("link-copied-regions", defaultValue=True, type=bool),
            title=self.TITLE, text="Outline again, on this map, the regions of this timepoint:",
            link_text="Link the new regions to the old ones",
            link_tooltip="Each new region is matched to the old one it was made from, and so belongs to the same genet; "
                         "colonies that seem dead are recorded as dead,\nand those that have broken up as split.")
        if dialog.exec_() != QDialog.Accepted:
            return

        settings.setValue("link-copied-regions", dialog.linkRegions())
        self.useTimepoint(sources[dialog.selectedIndex()], dialog.linkRegions())

    def useTimepoint(self, source, link):

        session = self.session()
        self.keepReview()
        kept = stored(self.viewerplus.image, self.TAG).get("sources", {}).get(source.id)
        if kept is not None and not self.wantsToContinue(source, kept):
            kept = None

        session.link = link
        session.source_id = source.id
        session.status = {}
        session.dead = Progress()
        session.points = []
        session.skipped = []
        session.done = []
        session.undone = []
        session.runs = []
        session.fitting = True
        related = self.loadOutlines(session, source)
        if kept is not None:
            self.readKept(session, kept)

        self.keepReview()
        self.pointsChanged()
        if not related and kept is None:
            self.viewerplus.showWarning("The two maps share no coordinate system: fit the outlines by hand", 6000)

    def wantsToContinue(self, source, kept):
        """
        The outlines of this timepoint were used on this map before: go on from there, or begin again?
        """
        dead = sum(1 for status in kept.get("status", {}).values() if status == DEAD)
        box = QMessageBox(self.viewerplus)
        box.setWindowTitle(self.TITLE)
        box.setText("The outlines of {:s} have been run on this map before.".format(source.name))
        box.setInformativeText("{:d} seemed dead. Beginning again forgets which, and outlines them as if for the first "
                               "time.".format(dead))
        go_on = box.addButton("Continue", QMessageBox.AcceptRole)
        box.addButton("Begin again", QMessageBox.DestructiveRole)
        box.setDefaultButton(go_on)
        box.exec_()
        return box.clickedButton() is go_on

    def loadOutlines(self, session, source):
        """
        Take the outlines of the other map. Returns False if where they go is anybody's guess.
        """
        session.outlines = [OldOutline(blob) for blob in source.annotations.seg_blobs]

        matrix = pixel_matrix(source, self.viewerplus.image)
        session.start = matrix if matrix is not None else np.eye(3)

        points = np.concatenate([outline.contour for outline in session.outlines])
        placed = cv2.perspectiveTransform(points[np.newaxis], session.start)[0]
        left, top = placed.min(axis=0)
        right, bottom = placed.max(axis=0)
        session.transform = FreeTransform(left, top, max(right, left + 1), max(bottom, top + 1))
        self.places = None

        return matrix is not None

    # ------------------------------------------------------------------ writing and reading the session

    def sessionData(self, session):

        if session.source_id is None or session.transform is None:
            return None
        return {"source": session.source_id, "corners": session.transform.corners.tolist(),
                "status": {str(i): status for i, status in session.status.items() if status != PENDING},
                "points": [point.toList() for point in session.points],
                "fitting": session.fitting, "link": session.link}

    def loadSession(self, session):

        kept = stored(self.viewerplus.image, self.TAG)
        session.review.readDict(kept)
        session.others = {k: v for k, v in kept.get("sources", {}).items() if isinstance(v, dict)}

        key = self.pointsKey()
        data = self.readPointsFile().get(key) if key is not None else None
        if not isinstance(data, dict):
            # what is kept with the map: on another computer it is all there is
            data = session.others.get(kept.get("source"))
            if data is None:
                return
            data = dict(data, source=kept["source"])

        try:
            source = self.viewerplus.project.getImageFromId(data["source"])
            if source is None or source is self.viewerplus.image or not source.annotations.seg_blobs:
                return
            session.source_id = source.id
            self.loadOutlines(session, source)
            corners = np.array(data["corners"], dtype=np.float64)
            if corners.shape == (4, 2):
                session.transform.accept(corners)
            session.points = [IsolatePoint(*values) for values in data.get("points", [])]
            session.fitting = bool(data.get("fitting", True))
            session.link = bool(data.get("link", True))
            # what was made of them is kept, and saved, with the regions that were made
            left_out = {int(i): status for i, status in data.get("status", {}).items() if status == EXCLUDED}
            if source.id in session.others:
                self.readStatus(session, session.others[source.id])
            else:
                self.readOldStatus(session, data)
            session.status.update(left_out)
            self.loadSkipped(session, kept)
        except (KeyError, TypeError, ValueError):
            session.source_id = None
            session.transform = None
            session.outlines = []

    def reviewData(self, session):

        sources = dict(session.others)
        if session.source_id is not None and session.transform is not None:
            status = {str(i): s for i, s in session.status.items() if s not in (PENDING, COVERED)}
            if status:
                sources[session.source_id] = {"status": status, "dead": session.dead.toDict(), "link": session.link,
                                              "corners": session.transform.corners.tolist(),
                                              "fitting": session.fitting}
            else:
                sources.pop(session.source_id, None)
        session.others = sources

        data = super(SeedTimepoint, self).reviewData(session)
        if data is None and not sources:
            return None
        data = data if data is not None else {}
        data["source"] = session.source_id
        data["sources"] = sources
        return data

    def readStatus(self, session, kept):

        session.status = {int(i): status for i, status in kept.get("status", {}).items()}
        session.dead.readDict(kept.get("dead", {}))

    def readKept(self, session, kept):
        """
        Go on from what is kept of the outlines of a timepoint.
        """
        try:
            self.readStatus(session, kept)
            corners = np.array(kept["corners"], dtype=np.float64)
            if corners.shape == (4, 2):
                session.transform.accept(corners)
            session.fitting = bool(kept.get("fitting", False))
        except (KeyError, TypeError, ValueError):
            pass

    def readOldStatus(self, session, data):
        """
        What was made of the outlines by versions that did not keep it with the map. It was written even if the
        project was not saved: it is believed where the matches say the same.
        """
        ended = self.endedIds()
        for i, status in data.get("status", {}).items():
            if status in (DEAD, DONE) and int(i) in ended:
                # those outlined, whose region is gone, were removed by the user
                session.status[int(i)] = status

    def endedIds(self):
        """
        The ids of the old regions that are recorded as having no region on this map.
        """
        source = self.sourceImage()
        table = find_table(self.viewerplus.project, source, self.viewerplus.image)
        if table is None or table.data.empty:
            return set()
        old, new = ("Blob1", "Blob2") if table.source is source else ("Blob2", "Blob1")
        data = table.data
        rows = data[(data[old] >= 0) & (data[new] < 0) & data["Action"].isin(["dead", "born"])]
        return set(int(i) for i in rows[old])

    # ------------------------------------------------------------------ where the outlines are

    def placedOutlines(self):
        """
        The outlines where they have been put: {id: (contour, holes, pole)}.
        """
        session = self.session()
        if self.places is None:
            matrix = session.matrix()
            self.places = {}
            for outline in session.outlines:
                def move(points):
                    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float64).reshape(1, -1, 2), matrix)[0]
                self.places[outline.id] = (move(outline.contour), [move(hole) for hole in outline.holes],
                                           tuple(move([outline.pole])[0]))
        return self.places

    def updateCovered(self):
        """
        Find which outlines need no outlining: there is a region there, or they are already matched with one.
        """
        session = self.session()
        blobs = self.viewerplus.annotations.seg_blobs
        boxes = np.array([blob.bbox for blob in blobs], dtype=np.float64).reshape(-1, 4)
        contours = {}
        matched = self.matchedIds()

        for outline in session.outlines:
            status = session.statusOf(outline)
            if status not in (PENDING, COVERED):
                continue

            x, y = self.placedOutlines()[outline.id][2]
            covered = outline.id in matched
            if not covered:
                near = np.nonzero((boxes[:, 1] <= x) & (x <= boxes[:, 1] + boxes[:, 2]) &
                                  (boxes[:, 0] <= y) & (y <= boxes[:, 0] + boxes[:, 3]))[0]
                for i in near:
                    if i not in contours:
                        contours[i] = np.round(blobs[i].contour).astype(np.int32).reshape(-1, 1, 2)
                    if len(contours[i]) > 2 and cv2.pointPolygonTest(contours[i], (float(x), float(y)), False) >= 0:
                        covered = True
                        break
            session.status[outline.id] = COVERED if covered else PENDING

    def matchedIds(self):
        """
        The ids of the old regions that are already matched with a region of this map.
        """
        source, target = self.sourceImage(), self.viewerplus.image
        table = find_table(self.viewerplus.project, source, target)
        if table is None or table.data.empty:
            return set()
        old, new = ("Blob1", "Blob2") if table.source is source else ("Blob2", "Blob1")
        data = table.data[(table.data[old] >= 0) & (table.data[new] >= 0)]
        return set(int(i) for i in data[old])

    def onMap(self, x, y):
        img = self.viewerplus.img_map
        return 0 <= x < img.width() and 0 <= y < img.height()

    # ------------------------------------------------------------------ drawing

    def undrawMarkers(self):

        super(SeedTimepoint, self).undrawMarkers()
        scene = self.viewerplus.scene
        for item, _ in self.paths:
            scene.removeItem(item)
        self.paths = []
        for _, _, item in self.handles:
            scene.removeItem(item)
        self.handles = []
        if self.frame_item is not None:
            scene.removeItem(self.frame_item)
            self.frame_item = None

    def drawMarkers(self):

        super(SeedTimepoint, self).drawMarkers()
        if not self.active or not self.hasOutlines():
            return

        session = self.session()
        self.places = None
        self.updateCovered()

        scene = self.viewerplus.scene
        for status, color in COLORS.items():
            path = QPainterPath()
            for outline in session.outlines:
                shown = session.statusOf(outline)
                if shown == DEAD and outline.id in session.dead.checked:
                    shown = CHECKED
                if shown != status:
                    continue
                contour, holes, _ = self.placedOutlines()[outline.id]
                for points in [contour] + holes:
                    polygon = QPolygonF([QPointF(x, y) for x, y in points])
                    path.addPolygon(polygon)
                    path.closeSubpath()
            pen = QPen(color, 1 if status in (COVERED, CHECKED) else 2)
            pen.setCosmetic(True)
            if status in (DEAD, CHECKED):
                pen.setStyle(Qt.DashLine)
            item = scene.addPath(path, pen, QBrush(Qt.NoBrush))
            item.setZValue(4)
            self.paths.append((item, status))

        if session.fitting and not self.isRunning():
            pen = QPen(QColor(255, 255, 255), 1, Qt.DashLine)
            pen.setCosmetic(True)
            self.frame_item = scene.addPath(self.framePath(), pen)
            self.frame_item.setZValue(5)
            for kind, points in (("corner", session.transform.corners), ("edge", session.transform.edges())):
                for i, (x, y) in enumerate(points):
                    s = HANDLE_SIZE if kind == "corner" else HANDLE_SIZE * 0.75
                    item = QGraphicsRectItem(-s / 2, -s / 2, s, s)
                    item.setFlag(QGraphicsRectItem.ItemIgnoresTransformations)
                    item.setPen(QPen(Qt.black, 1))
                    item.setBrush(QBrush(Qt.white))
                    item.setPos(QPointF(x, y))
                    item.setZValue(7)
                    scene.addItem(item)
                    self.handles.append((kind, i, item))

    def framePath(self):

        path = QPainterPath()
        path.addPolygon(QPolygonF([QPointF(x, y) for x, y in self.session().transform.corners]))
        path.closeSubpath()
        return path

    def drawDrag(self):
        """
        While a handle is dragged: the outlines drawn are moved, rather than drawn again.
        """
        from PyQt5.QtGui import QTransform

        session = self.session()
        # from where they were drawn to where they are
        m = session.transform.matrix() @ np.linalg.inv(self.drawn_matrix)
        shift = QTransform(m[0, 0], m[1, 0], m[2, 0], m[0, 1], m[1, 1], m[2, 1], m[0, 2], m[1, 2], m[2, 2])
        for item, _ in self.paths:
            item.setTransform(shift)

        self.frame_item.setPath(self.framePath())
        places = {"corner": session.transform.corners, "edge": session.transform.edges()}
        for kind, i, item in self.handles:
            item.setPos(QPointF(*places[kind][i]))

    # ------------------------------------------------------------------ dragging the handles

    def canFit(self):
        return self.active and self.hasOutlines() and self.session().fitting and not self.isBusy()

    def grab(self, x, y, mods):
        """
        The left button was pressed. Returns True if that takes hold of the outlines.
        """
        if not self.canFit():
            return False

        transform = self.session().transform
        reach = HANDLE_DISTANCE / max(self.viewerplus.zoom_factor, 1e-9)

        best = None
        for kind, points in (("corner", transform.corners), ("edge", transform.edges())):
            for i, point in enumerate(points):
                distance = np.hypot(point[0] - x, point[1] - y)
                if distance <= reach and (best is None or distance < best[0]):
                    best = (distance, kind, i)

        if best is not None:
            self.grabbed = (best[1], best[2], x, y)
        elif mods & Qt.ShiftModifier and not (mods & Qt.AltModifier):
            self.grabbed = ("move" if transform.contains(x, y) else "rotate", 0, x, y)
        else:
            return False

        self.drawn_matrix = transform.matrix()
        transform.begin()
        return True

    def pull(self, x, y, mods):

        if self.grabbed is None:
            return False

        kind, i, x0, y0 = self.grabbed
        transform = self.session().transform
        if kind == "corner":
            if mods & Qt.ControlModifier:
                transform.distort(i, x, y)
            else:
                transform.scale(i, x, y, proportional=not (mods & Qt.ShiftModifier))
        elif kind == "edge":
            transform.stretch(i, x, y)
        elif kind == "move":
            transform.moveBy(x - x0, y - y0)
        else:
            transform.rotate(x0, y0, x, y)

        self.drawDrag()
        return True

    def release(self):

        if self.grabbed is None:
            return False

        self.grabbed = None
        self.session().transform.end()
        self.pointsChanged()
        return True

    def cancelDrag(self):

        super(SeedTimepoint, self).cancelDrag()
        if self.grabbed is not None:
            self.grabbed = None
            self.session().transform.cancel()
            self.pointsChanged()

    # ------------------------------------------------------------------ automatic fit

    def isBusy(self):
        return self.isRunning() or self.fit_worker is not None

    def demFile(self, image):

        channel = image.getChannel("DEM")
        if channel is None or not channel.filename:
            return None
        filename = os.path.join(self.viewerplus.taglab_dir, channel.filename)
        return filename if os.path.exists(filename) else None

    def autoFit(self):
        """
        Fit the outlines by the relief of the two maps.
        """
        if self.isBusy() or not self.hasOutlines():
            return

        viewer, session = self.viewerplus, self.session()
        source, target = self.sourceImage(), viewer.image
        dem1, dem2 = self.demFile(source), self.demFile(target)
        if dem1 is None or dem2 is None:
            viewer.showWarning("The automatic fit needs the DEMs of both timepoints", 6000)
            return

        points = np.concatenate([outline.contour for outline in session.outlines])
        left, top = points.min(axis=0) - FIT_BORDER
        right, bottom = points.max(axis=0) + FIT_BORDER

        self.fit_worker = FitWorker(dem1, dem2, (source.width, source.height),
                                    (viewer.img_map.width(), viewer.img_map.height()),
                                    (int(left), int(top), int(right), int(bottom)), session.start,
                                    target.pixelSize())
        self.fit_worker.fitted.connect(self.autoFitted)
        self.fit_worker.failed.connect(self.autoFitFailed)
        self.fit_worker.start()
        self.updatePanel()

    def endFit(self):

        worker, self.fit_worker = self.fit_worker, None
        worker.wait()

    def autoFitted(self, matrix, agreement, error):

        # what a stopped worker had still to say (its sender may be gone)
        if self.fit_worker is None or self.sender() is not self.fit_worker:
            return
        self.endFit()

        session = self.session()
        # the corners, back on the other map and from there to where the fit puts them
        base = cv2.perspectiveTransform(session.transform.base[np.newaxis], np.linalg.inv(session.start))
        placed = cv2.perspectiveTransform(base, matrix)[0]
        session.transform.place(placed)
        session.fitting = True
        self.pointsChanged()

        size = self.viewerplus.image.pixelSize()
        self.viewerplus.showWarning("Fitted: {:.0f}% of the relief agrees, within about {:.0f} mm. Check it, and adjust "
                                    "it if needed".format(100 * agreement, error * size), 8000)

    def autoFitFailed(self, message):

        # what a stopped worker had still to say (its sender may be gone)
        if self.fit_worker is None or self.sender() is not self.fit_worker:
            return
        self.endFit()
        self.updatePanel()
        self.viewerplus.showWarning("No automatic fit: " + message + " Fit the outlines by hand", 8000)

    def stopFit(self):

        if self.fit_worker is not None:
            worker, self.fit_worker = self.fit_worker, None
            worker.wait()

    def resetFit(self):

        if not self.isBusy():
            self.session().transform.reset()
            self.pointsChanged()

    def toggleFitting(self):

        if not self.isBusy():
            session = self.session()
            session.fitting = not session.fitting
            self.pointsChanged()

    # ------------------------------------------------------------------ points and outlines left out

    def leftPressed(self, x, y, mods=None):

        if self.hasOutlines() and not self.session().fitting and not self.isBusy():
            super(SeedTimepoint, self).leftPressed(x, y, mods)

    def rightPressed(self, x, y, mods=None):

        if mods is None or not (mods & Qt.ShiftModifier) or self.isBusy() or not self.hasOutlines():
            return

        # a point that is nearer than the outline goes first
        session = self.session()
        count = len(session.points)
        super(SeedTimepoint, self).rightPressed(x, y, mods)
        if len(session.points) != count:
            return

        best = None
        for outline in session.outlines:
            if session.statusOf(outline) not in (PENDING, DEAD):
                continue
            contour = np.round(self.placedOutlines()[outline.id][0]).astype(np.int32).reshape(-1, 1, 2)
            if len(contour) > 2 and cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0:
                area = cv2.contourArea(contour)
                if best is None or area < best[0]:
                    best = (area, outline)
        if best is not None:
            outline = best[1]
            session.done.append(("exclude", [(outline.id, session.statusOf(outline))]))
            session.undone = []
            session.status[outline.id] = EXCLUDED
            self.keepReview()
            self.pointsChanged()

    def applyClicks(self, what, points):

        if what not in ("exclude", "include"):
            super(SeedTimepoint, self).applyClicks(what, points)
            return
        session = self.session()
        for blob_id, status in points:
            session.status[blob_id] = EXCLUDED if what == "exclude" else status
        self.keepReview()
        self.pointsChanged()

    def undo_click(self):

        session = self.session()
        if self.isBusy():
            return True
        if session is None or not self.hasOutlines():
            return False

        if session.fitting and session.transform.undo():
            self.pointsChanged()
            return True
        if session.done and session.done[-1][0] == "exclude":
            what, points = session.done.pop()
            session.undone.append((what, points))
            self.applyClicks("include", points)
            return True
        return super(SeedTimepoint, self).undo_click()

    def redo_click(self):

        session = self.session()
        if self.isBusy():
            return True
        if session is None or not self.hasOutlines():
            return False

        if session.fitting and session.transform.redo():
            self.pointsChanged()
            return True
        return super(SeedTimepoint, self).redo_click()

    # ------------------------------------------------------------------ the panel

    def updatePanel(self):

        if not self.active:
            return

        session = self.session()
        if session is None:
            self.viewerplus.showMessage(self.panelText(""))
            return

        if self.isRunning():
            super(SeedTimepoint, self).updatePanel()
            return

        if self.fit_worker is not None:
            self.viewerplus.showMessage(self.panelText("<p><b>Comparing the relief of the two maps...</b></p>", False),
                                        actions=[("Move", self.movePanel)])
            return

        if not self.hasOutlines():
            self.viewerplus.showMessage(self.panelText("", True), actions=[("Choose timepoint...", self.chooseTimepoint),
                                                                           ("Move", self.movePanel)])
            return

        counts = {}
        for outline in session.outlines:
            status = session.statusOf(outline)
            counts[status] = counts.get(status, 0) + 1

        text = "<p><b>{:d} outlines of {:s}</b> to outline here".format(counts.get(PENDING, 0), self.sourceImage().name)
        if session.points:
            text += ", and {:d} {:s}".format(len(session.points), "point" if len(session.points) == 1 else "points")
        if counts.get(COVERED, 0):
            text += "<br/>{:d} in gray already have a region here".format(counts[COVERED])
        if session.skipped:
            text += "<br/>{:d} in orange gave no outline: drag across them".format(len(session.skipped))
        text += "</p>"

        actions = [("Run", self.apply)]
        review = self.reviewText(actions)
        if review:
            text += "<p>{:s}</p>".format(review)
        dead = session.deadOutlines()
        if dead:
            left = len(session.dead.left(dead))
            text += "<p><b>{:d} likely dead</b>, in red".format(len(dead))
            if left < len(dead):
                text += ": {:d} to look at, the darker ones have been".format(left)
            text += "<br/>If one is alive, SHIFT + drag across it and Run</p>"
            begun = session.dead.current is not None
            actions.append(("Next dead" if begun and left else "Look at the dead" + ("" if left else " again"),
                            self.nextDead if left else self.deadAgain))
            if begun:
                actions.append(("Previous dead", self.lastDead))

        if session.fitting:
            text += "<p>Fit the outlines with the handles, or try the automatic fit.</p>"
            actions.append(("Auto-fit", self.autoFit))
            if not session.transform.isIdentity():
                actions.append(("Reset fit", self.resetFit))
            actions.append(("Lock fit", self.toggleFitting))
        else:
            actions.append(("Adjust fit", self.toggleFitting))

        actions.append(("Timepoint...", self.chooseTimepoint))
        actions.append(("Hide help" if self.show_help else "Help", self.toggleHelp))
        actions.append(("Move", self.movePanel))
        self.viewerplus.showMessage(self.panelText(text, usage=self.show_help), actions=actions)

    # ------------------------------------------------------------------ being switched off

    def deactivate(self):
        self.stopFit()
        super(SeedTimepoint, self).deactivate()

    def imageClosing(self):
        self.stopFit()
        super(SeedTimepoint, self).imageClosing()
        self.places = None

    def imageChanged(self, image=None):
        self.places = None
        super(SeedTimepoint, self).imageChanged(image)

    def quitting(self):
        self.stopFit()
        super(SeedTimepoint, self).quitting()

    # ------------------------------------------------------------------ running

    def apply(self):

        if self.isBusy():
            return
        if not self.hasOutlines():
            self.chooseTimepoint()
            return

        session = self.session()
        self.updateCovered()
        session.fitting = False
        self.drawMarkers()
        super(SeedTimepoint, self).apply()
        self.drawMarkers()

    def nothingToRun(self):
        return "There is nothing left to outline"

    def pointsToRun(self):

        session = self.session()
        places = self.placedOutlines()
        seeds = []
        for outline in session.outlines:
            if session.statusOf(outline) != PENDING:
                continue
            contour, holes, pole = places[outline.id]
            if self.onMap(*pole) and len(contour) > 2:
                seeds.append(SeedPoint(outline.id, outline.class_name, contour, holes))
        return seeds + list(session.points)

    def proposals(self, outlines):

        proposals = []
        for point, result in outlines:

            if not isinstance(result, SeedResult):
                proposal = Proposal(point, result, result.score if result is not None else -1.0)
                proposal.owner = self.ownerOf(point)
                proposals.append(proposal)
                continue

            main = result.isolate
            if main is not None and result.alive >= DEAD_BELOW:
                # the old place of the colony may no longer be in it
                anchor = point.center()
                if not insideIsolate(main, anchor):
                    anchor, _ = poleAndAxis(main.mask.astype(np.uint8), main.left, main.top)
                proposal = Proposal(point, main, main.score, SKIP_SCORE, result.alive < REVIEW_BELOW, anchor)
                proposal.owner = point.blob_id
                proposals.append(proposal)

            for piece in result.pieces:
                anchor, _ = poleAndAxis(piece.mask.astype(np.uint8), piece.left, piece.top)
                proposal = Proposal(point, piece, piece.score, SKIP_SCORE, True, anchor)
                # the pieces come after the outlines of all the colonies
                proposal.score = min(piece.score, SKIP_SCORE + 0.1 * max(0.0, piece.score))
                proposal.owner = point.blob_id
                proposals.append(proposal)

        return proposals

    def ownerOf(self, point):
        """
        The id of the dead colony that a point was placed in (it was not dead after all), or None.
        """
        session = self.session()
        x, y = point.center()
        for outline in session.outlines:
            if session.statusOf(outline) == DEAD:
                contour = np.round(self.placedOutlines()[outline.id][0]).astype(np.int32).reshape(-1, 1, 2)
                if len(contour) > 2 and cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0:
                    return outline.id
        return None

    def runBegun(self):
        """
        The table the links go to has to be there before, for undo to know what was in it.
        """
        session = self.session()
        if not session.link:
            return
        project, source, target = self.viewerplus.project, self.sourceImage(), self.viewerplus.image
        if find_table(project, source, target) is None:
            first, second = link_orientation(project, source, target)
            project.createCorrespondencesTable(project.images.index(first), project.images.index(second))

    def prepareRegion(self, blob, proposal):

        if proposal.owner is None:
            return

        session = self.session()
        outline = next((o for o in session.outlines if o.id == proposal.owner), None)
        if outline is None:
            return
        blob.class_name = outline.class_name

        # it keeps the id of the old region, if it can
        used = set(b.id for b in self.viewerplus.annotations.seg_blobs)
        if outline.id not in used:
            blob.setId(outline.id)

    def regionsMade(self, made, outlines):

        session = self.session()
        viewer = self.viewerplus

        pieces = {}
        for proposal, blob in made:
            if proposal.owner is not None:
                pieces.setdefault(proposal.owner, []).append(blob)

        # what became of the old outlines
        extra = {}
        for point, result in outlines:
            if isinstance(point, SeedPoint):
                extra[point.blob_id] = (PENDING, DONE if point.blob_id in pieces else DEAD)
        for owner in pieces:
            if owner not in extra:
                extra[owner] = (DEAD, DONE)
        for blob_id, (_, after) in extra.items():
            session.status[blob_id] = after

        # pieces of one colony are a group, as are those of colonies that were one
        groups_before = [(blob, blob.group) for blob in viewer.annotations.seg_blobs]
        families = {}
        groups = {outline.id: outline.group for outline in session.outlines}
        for owner, blobs in pieces.items():
            family = ("group", groups[owner]) if groups.get(owner) is not None else ("region", owner)
            families.setdefault(family, []).extend(blobs)
        several = [blobs for blobs in families.values() if len(blobs) > 1]
        for blobs in several:
            viewer.annotations.groupBlobs(blobs)
        viewer.recordGroupChanges(groups_before)
        if several:
            self.regionsGrouped.emit()

        if session.link:
            dead = [blob_id for blob_id, (_, after) in extra.items() if after == DEAD]
            self.linkRegions(pieces, dead)
        elif families:
            viewer.project.updateGenets()

        return extra

    def linkRegions(self, pieces, dead):
        """
        Record in the matches which regions come from which, and which colonies are dead.
        """
        project, source, target = self.viewerplus.project, self.sourceImage(), self.viewerplus.image
        table = find_table(project, source, target)
        if table is None:
            return

        forward = table.source is source
        old_column, new_column = ("Blob1", "Blob2") if forward else ("Blob2", "Blob1")
        old_regions = {blob.id: blob for blob in source.annotations.seg_blobs}

        rows = []
        new_ids = set()
        for owner, blobs in pieces.items():
            old = old_regions.get(owner)
            if old is None:
                continue
            for new in blobs:
                new_ids.add(new.id)
                first, second = (old, new) if forward else (new, old)
                area1, area2 = table.area_in_sq_cm(first.area, True), table.area_in_sq_cm(second.area, False)
                if area2 > area1 * table.threshold:
                    action = "grow"
                elif area2 < area1 / table.threshold:
                    action = "shrink"
                else:
                    action = "same"
                several = ("split" if forward else "fuse") if len(blobs) > 1 else "none"
                rows.append([-1, first.id, second.id, area1, area2, old.class_name, action, several])
                new.correspondence_to_check = False

        for blob_id in dead:
            old = old_regions.get(blob_id)
            if old is None:
                continue
            if forward:
                rows.append([-1, old.id, -1, table.area_in_sq_cm(old.area, True), 0.0, old.class_name, "dead", "none"])
            else:
                rows.append([-1, -1, old.id, 0.0, table.area_in_sq_cm(old.area, False), old.class_name, "born", "none"])

        handled = set(pieces) | set(dead)
        data = table.data
        keep = ~(data[old_column].isin(handled) & (data[new_column] < 0)) & ~data[new_column].isin(new_ids)
        # an old region that is linked to others keeps those links
        if rows:
            added = pd.DataFrame(rows, columns=data.columns)
            kept = data[keep]
            table.data = pd.concat([kept, added]) if len(kept) else added
            table.sort_data()

        project.updateGenets()
        project.correspTableChanged.emit()

    def runSummary(self, created, review, skipped, extra):

        dead = sum(1 for _, after in (extra or {}).values() if after == DEAD)
        text = "{:d} outlined".format(created)
        if review:
            text += ", {:d} to review (selected)".format(review)
        if dead:
            text += ", {:d} likely dead (in red)".format(dead)
        if skipped:
            text += ", {:d} points without an outline (in orange)".format(skipped)
        return text

    # ------------------------------------------------------------------ the dead

    def deadBox(self, outline):

        contour = self.placedOutlines()[outline.id][0]
        left, top = contour.min(axis=0)
        right, bottom = contour.max(axis=0)
        return (top, left, right - left, bottom - top)

    def deadInSight(self, outline):
        return inSight(self.viewerplus, self.deadBox(outline))

    def nextDead(self):
        """
        Show the next colony that seems dead. If the view has left the one being looked at, it comes back to it.
        """
        session = self.session()
        outline = session.dead.advance(session.deadOutlines(), self.deadInSight)
        self.keepReview()
        if outline is None:
            self.viewerplus.showWarning("All those that seem dead have been looked at")
        else:
            self.viewerplus.showBox(self.deadBox(outline))
        self.drawMarkers()
        self.updatePanel()

    def lastDead(self):
        """
        Back to the one looked at before. Returns False if there is none.
        """
        session = self.session()
        outline = session.dead.back(session.deadOutlines())
        if outline is None:
            return False
        self.keepReview()
        self.viewerplus.showBox(self.deadBox(outline))
        self.drawMarkers()
        self.updatePanel()
        return True

    def deadAgain(self):

        self.session().dead.restart()
        self.nextDead()

    def lookingAtDead(self):
        """
        Whether the view is on a dead colony being looked at.
        """
        session = self.session()
        if not self.active or not self.hasOutlines():
            return False
        current = next((o for o in session.deadOutlines() if o.id == session.dead.current), None)
        return current is not None and self.deadInSight(current)

    def deadLeft(self):
        session = self.session()
        return len(session.dead.left(session.deadOutlines())) if self.active and self.hasOutlines() else 0

    def canReview(self):
        return super(SeedTimepoint, self).canReview() or self.deadLeft() > 0

    def reviewing(self):
        return super(SeedTimepoint, self).reviewing() or self.lookingAtDead()

    def reviewNext(self):
        """
        The regions first, then the dead, unless one of these is being looked at.
        """
        if self.deadLeft() and (self.lookingAtDead() or not self.regionsToReview()):
            self.nextDead()
        else:
            super(SeedTimepoint, self).reviewNext()

    def reviewBack(self):
        if self.lookingAtDead():
            return self.lastDead()
        return super(SeedTimepoint, self).reviewBack()


def insideIsolate(isolate, point):

    x, y = int(point[0]) - isolate.left, int(point[1]) - isolate.top
    return 0 <= y < isolate.mask.shape[0] and 0 <= x < isolate.mask.shape[1] and bool(isolate.mask[y, x])
