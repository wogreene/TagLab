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

import numpy as np

from PyQt5.QtCore import Qt, QObject, QPointF, QRect, QRectF, QSettings, QTimer, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QImage, QPainterPath, QPen, QPixmap, QPolygonF, QTransform
from PyQt5.QtWidgets import QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, \
    QGraphicsPixmapItem, QGraphicsTextItem, QLabel, QMessageBox, QSpinBox, QVBoxLayout

from source import genutils
from source.QtToolMessagePanel import QtToolMessagePanel
from source.Sweep import BLANK, DONE, FLAGGED, TODO, Coverage, Sweep

CELL_SETTING, CELL_DEFAULT = "sweep-cell-size", 0.5          # metres
ZOOM_SETTING, ZOOM_DEFAULT = "sweep-coverage-zoom", 50       # percent

# how much of the view a cell takes
SHARE_OF_VIEW = 0.85

# what is in view counts as looked at when the view has been still for two of these (ms)
LOOK_INTERVAL = 400

# what has been looked at is written this often, if it changed (ms)
WRITE_INTERVAL = 30000

# the view is off the cell when it is zoomed out more than this from where the sweep put it
MIN_ZOOM_SHARE = 0.4

# or when it shows less than this much of the cell, and less than this much of it is in the cell
MIN_SHARE_ON_CELL = 0.5

# the image used to find where there is no imagery
THUMBNAIL_WIDTH = 1200

COLOR_DONE = QColor(0, 200, 90)
COLOR_FLAGGED = QColor(255, 150, 0)
COLOR_CURRENT = QColor(255, 255, 0)
COLOR_TODO = QColor(255, 255, 255, 110)

METADATA_KEY = "taglab_sweep"


class QtSweepPanel(QtToolMessagePanel):
    """
    The panel of the sweep: a narrow one, in the corner of the viewer where it is least in the way of the cell.
    """

    MINIMUM_WIDTH = 150
    CORNERS = ("top-right", "top-left", "bottom-right", "bottom-left")

    def __init__(self, parent=None):
        super(QtSweepPanel, self).__init__(parent)
        self.position = "top-right"

    def createButtonsLayout(self):
        layout = QVBoxLayout()
        layout.setSpacing(4)
        return layout

    def place(self, corner):
        """
        Where the panel is, in the given corner.
        """
        viewport = self.parent().viewport()
        right = max(self.margin, viewport.width() - self.width() - self.margin)
        bottom = max(self.margin, viewport.height() - self.height() - self.margin)
        x = right if corner.endswith("right") else self.margin
        y = bottom if corner.startswith("bottom") else self.margin
        return QRect(x, y, self.width(), self.height())

    def avoid(self, cell, panel):
        """
        Go to the corner that hides the least of the cell, and of the panel of the tool (rectangles of the viewport).
        """
        def hidden(corner):
            own = self.place(corner)
            a, b = own.intersected(cell), own.intersected(panel)
            return a.width() * a.height() * (not a.isEmpty()) + 2 * b.width() * b.height() * (not b.isEmpty())

        # it stays where it is unless that is worth it
        best = min(self.CORNERS, key=hidden)
        if hidden(best) < 0.8 * hidden(self.position):
            self.position = best
        self.updatePosition()

    def updatePosition(self):

        super(QtSweepPanel, self).updatePosition()
        if self.isVisible() and self.parent():
            self.move(self.place(self.position).topLeft())


class QtSweepDialog(QDialog):
    """
    What to go over, and in how large cells.
    """

    def __init__(self, parent, cell, zoom, has_working_area, use_working_area, started):
        super(QtSweepDialog, self).__init__(parent)

        self.setWindowTitle("Guided Sweep")

        self.combo_area = QComboBox()
        if has_working_area:
            self.combo_area.addItem("The working area", True)
        self.combo_area.addItem("The whole map", False)
        if has_working_area and not use_working_area:
            self.combo_area.setCurrentIndex(1)

        self.spin_cell = QDoubleSpinBox()
        self.spin_cell.setRange(0.05, 20.0)
        self.spin_cell.setDecimals(2)
        self.spin_cell.setSingleStep(0.1)
        self.spin_cell.setSuffix(" m")
        self.spin_cell.setValue(cell)

        self.spin_zoom = QSpinBox()
        self.spin_zoom.setRange(5, 200)
        self.spin_zoom.setSingleStep(5)
        self.spin_zoom.setSuffix(" %")
        self.spin_zoom.setValue(zoom)
        self.spin_zoom.setToolTip("A place counts as covered once it has been in view, standing still, at this zoom or more")

        self.check_restart = QCheckBox("Start over (forget the cells done and what has been looked at)")
        self.check_restart.setVisible(started)

        form = QFormLayout()
        form.addRow("Go over:", self.combo_area)
        form.addRow("Size of the cells:", self.spin_cell)
        form.addRow("Covered at a zoom of:", self.spin_zoom)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout()
        layout.addWidget(QLabel("Go through the map one cell at a time: TAB marks a cell done and moves to the next."))
        layout.addLayout(form)
        layout.addWidget(self.check_restart)
        layout.addWidget(buttons)
        self.setLayout(layout)

    def useWorkingArea(self):
        return bool(self.combo_area.currentData())

    def cell(self):
        return self.spin_cell.value()

    def zoom(self):
        return self.spin_zoom.value()

    def restart(self):
        return self.check_restart.isChecked()


class SweepController(QObject):
    """
    The sweep of the map shown by a viewer.
    """

    # the cells changed, or the map they are of
    changed = pyqtSignal()
    # the sweep was switched off from its panel
    closed = pyqtSignal()

    def __init__(self, viewer):
        super(SweepController, self).__init__(viewer)

        self.viewer = viewer
        self.active = False
        self.sweep = None
        self.coverage = None
        self.show_fog = False
        self.show_more = False
        self.thumbnail = None
        self.items = []
        self.fog_item = None
        self.last_view = None
        self.last_gap = None

        self.panel = QtSweepPanel(viewer)
        self.panel.hide()

        self.look_timer = QTimer(self)
        self.look_timer.setInterval(LOOK_INTERVAL)
        self.look_timer.timeout.connect(self.lookAround)

        self.write_timer = QTimer(self)
        self.write_timer.setInterval(WRITE_INTERVAL)
        self.write_timer.timeout.connect(self.saveCoverage)

        viewer.activeImageChanged.connect(self.imageChanged)
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.saveCoverage)

    # ------------------------------------------------------------------ settings

    def settings(self):
        return QSettings("VCLAB", "TagLab")

    def cellSize(self):
        return self.settings().value(CELL_SETTING, defaultValue=CELL_DEFAULT, type=float)

    def coverageZoom(self):
        return self.settings().value(ZOOM_SETTING, defaultValue=ZOOM_DEFAULT, type=int)

    # ------------------------------------------------------------------ on and off

    def isOn(self):
        return self.active and self.sweep is not None

    def start(self):
        """
        Switch the sweep on, asking what to go over if this map has none. Returns False if the user called it off.
        """
        if self.viewer.image is None:
            return False

        self.active = True
        self.load()
        if self.sweep is None and not self.chooseOptions():
            self.active = False
            return False

        self.show()
        self.goToCell()
        return True

    def startQuietly(self):
        """
        Switch it on for a map that may have no sweep.
        """
        self.active = True
        if self.viewer.image is not None:
            self.load()
            self.show()

    def stop(self):

        if self.active:
            self.saveCoverage()
        self.active = False
        self.hide()
        self.sweep = None
        self.coverage = None
        self.changed.emit()

    def close(self):
        self.stop()
        self.closed.emit()

    def imageClosing(self):
        """
        The viewer is about to let its map go.
        """
        self.saveCoverage()
        self.hide()
        self.sweep = None
        self.coverage = None
        self.thumbnail = None

    def imageChanged(self, image=None):

        if self.active and self.viewer.image is not None:
            self.load()
            self.show()

    def show(self):

        if self.sweep is None:
            self.hide()
        else:
            self.draw()
            self.look_timer.start()
            self.write_timer.start()
            self.updatePanel()
        self.changed.emit()

    def hide(self):

        self.look_timer.stop()
        self.write_timer.stop()
        self.undraw()
        self.panel.clear()

    # ------------------------------------------------------------------ what is gone over

    def areaCorners(self, use_working_area):

        viewer = self.viewer
        project = viewer.project
        wa = project.working_area if project is not None else None
        if use_working_area and wa is not None and len(wa) == 4 and wa[2] > 0 and wa[3] > 0:
            return genutils.workingAreaCorners(wa, getattr(project, "working_area_angle", 0.0))

        w, h = float(viewer.img_map.width()), float(viewer.img_map.height())
        return np.array([[0, 0], [w, 0], [w, h], [0, h]])

    def hasWorkingArea(self):
        wa = self.viewer.project.working_area if self.viewer.project is not None else None
        return wa is not None and len(wa) == 4 and wa[2] > 0 and wa[3] > 0

    def isOnWorkingArea(self):
        if self.sweep is None:
            return True
        return bool(np.abs(self.sweep.frame.corners - self.areaCorners(False)).max() > 1.0)

    def chooseOptions(self):
        """
        Ask what to go over. Returns False if the user called it off.
        """
        started = self.sweep is not None and self.sweep.count(DONE) + self.sweep.count(FLAGGED) > 0
        dialog = QtSweepDialog(self.viewer, self.cellSize(), self.coverageZoom(), self.hasWorkingArea(),
                               self.isOnWorkingArea(), started)
        if dialog.exec_() != QDialog.Accepted:
            return False

        self.settings().setValue(CELL_SETTING, dialog.cell())
        self.settings().setValue(ZOOM_SETTING, dialog.zoom())

        corners = self.areaCorners(dialog.useWorkingArea())
        cell = dialog.cell() * 1000.0 / max(1e-6, self.viewer.image.pixelSize())
        other = self.sweep is None or abs(self.sweep.requested - cell) > 1e-6 or \
            np.abs(self.sweep.frame.corners - corners).max() > 1.0

        if other and started and not dialog.restart():
            answer = QMessageBox.question(self.viewer, "Guided Sweep",
                                          "With other cells the ones that are done have to be gone over again. Go on?",
                                          QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                other = False

        if other:
            self.begin(corners, cell)
        if dialog.restart():
            self.sweep.restart()
            self.coverage.reset()

        self.save()
        if self.active:
            self.show()
            if other or dialog.restart():
                self.goToCell()
        return True

    def begin(self, corners, cell):

        before = self.coverage
        self.sweep = Sweep(corners, cell)
        self.sweep.setBlank(self.hasImagery)
        self.makeCoverage()
        if before is not None:
            # the same places stay looked at
            self.coverage.load(before.toDict())

    def makeCoverage(self):
        self.coverage = Coverage(self.sweep)
        self.coverage.setBlank(self.hasImagery)

    def hasImagery(self, points):
        """
        Where the map has something to show.
        """
        img = self.viewer.img_map
        if self.thumbnail is None:
            thumb = genutils.thumbnailFromQImage(img, min(THUMBNAIL_WIDTH, img.width()))
            thumb = thumb.convertToFormat(QImage.Format_ARGB32)
            w, h = thumb.width(), thumb.height()
            bits = thumb.bits()
            bits.setsize(thumb.byteCount())
            pixels = np.frombuffer(bits, np.uint8).reshape(h, thumb.bytesPerLine())[:, :w * 4].reshape(h, w, 4)
            color, alpha = pixels[..., :3], pixels[..., 3]
            self.thumbnail = (alpha > 10) & (color.max(axis=2) > 4) & (color.min(axis=2) < 251)

        h, w = self.thumbnail.shape
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        x = np.floor(points[:, 0] * w / img.width()).astype(int)
        y = np.floor(points[:, 1] * h / img.height()).astype(int)
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        result = np.zeros(len(points), dtype=bool)
        result[inside] = self.thumbnail[y[inside], x[inside]]
        return result

    # ------------------------------------------------------------------ saving

    def load(self):
        """
        The sweep of the map being shown, if it has one.
        """
        self.sweep = None
        self.coverage = None
        image = self.viewer.image
        metadata = image.metadata if isinstance(image.metadata, dict) else {}
        sweep = Sweep.fromDict(metadata.get(METADATA_KEY))
        if sweep is None:
            return

        self.sweep = sweep
        self.makeCoverage()
        key = self.coverageKey()
        if key is not None:
            self.coverage.load(self.readCoverage().get(key))

    def save(self):
        """
        Progress is saved with the project.
        """
        image = self.viewer.image
        if image is None or self.sweep is None:
            return
        # a new dictionary: images without metadata may be sharing one
        metadata = dict(image.metadata) if isinstance(image.metadata, dict) else {}
        metadata[METADATA_KEY] = self.sweep.toDict()
        image.metadata = metadata

    def coverageFile(self):
        return os.path.join(self.viewer.taglab_dir, "autosave", "coverage.json")

    def coverageKey(self):
        project, image = self.viewer.project, self.viewer.image
        if project is None or image is None or not project.filename:
            return None
        return os.path.abspath(os.path.join(self.viewer.taglab_dir, project.filename)) + "|" + str(image.id)

    def readCoverage(self):
        try:
            with open(self.coverageFile(), "r") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def saveCoverage(self):
        """
        What has been looked at is written apart from the project, which looking does not change.
        """
        if self.coverage is None or not self.coverage.changed:
            return
        key = self.coverageKey()
        if key is None:
            return
        try:
            data = self.readCoverage()
            data[key] = self.coverage.toDict()
            filename = self.coverageFile()
            os.makedirs(os.path.dirname(filename), exist_ok=True)
            with open(filename + ".tmp", "w") as f:
                json.dump(data, f)
            os.replace(filename + ".tmp", filename)
            self.coverage.changed = False
        except OSError as e:
            self.viewer.logfile.info("[SWEEP] What has been looked at could not be written: " + str(e))

    # ------------------------------------------------------------------ drawing

    def undraw(self):

        for item in self.items:
            self.viewer.scene.removeItem(item)
        self.items = []
        self.undrawFog()

    def undrawFog(self):

        if self.fog_item is not None:
            self.viewer.scene.removeItem(self.fog_item)
            self.fog_item = None

    def draw(self):

        self.undraw()
        scene = self.viewer.scene

        # everything but the current cell, darkened
        outside = QPainterPath()
        w, h = self.viewer.img_map.width(), self.viewer.img_map.height()
        outside.addRect(QRectF(0, 0, w, h))
        current = QPainterPath()
        current.addPolygon(polygonOf(self.sweep.polygon(self.sweep.current)))
        current.closeSubpath()
        self.addPath(outside.subtracted(current), None, QColor(0, 0, 0, 95), 3)

        for state, color, width in ((TODO, COLOR_TODO, 1), (DONE, COLOR_DONE, 2), (FLAGGED, COLOR_FLAGGED, 2)):
            path = QPainterPath()
            for index in range(len(self.sweep)):
                if self.sweep.state(index) == state and index != self.sweep.current:
                    path.addPolygon(polygonOf(inset(self.sweep.polygon(index), 0.02)))
                    path.closeSubpath()
            self.addPath(path, color, None, 3.5, width)

        color = COLOR_FLAGGED if self.sweep.state(self.sweep.current) == FLAGGED else COLOR_CURRENT
        self.addPath(current, color, None, 3.6, 3)

        if self.show_fog:
            self.drawFog()

        scene.invalidate()

    def addPath(self, path, color, fill, z, width=1):

        pen = QPen(Qt.NoPen) if color is None else QPen(color, width)
        pen.setCosmetic(True)
        brush = QBrush(Qt.NoBrush) if fill is None else QBrush(fill)
        item = self.viewer.scene.addPath(path, pen, brush)
        item.setZValue(z)
        self.items.append(item)

    def drawFog(self):
        """
        Shade what has not been looked at closely enough.
        """
        self.undrawFog()
        unseen = self.coverage.unseen(self.coverageZoom())
        h, w = unseen.shape
        pixels = np.zeros((h, w, 4), np.uint8)
        pixels[unseen] = (90, 20, 120, 150)       # blue, green, red, alpha
        image = QImage(pixels.tobytes(), w, h, w * 4, QImage.Format_ARGB32).copy()

        frame = self.coverage.frame
        u, v = frame.u * frame.width / w, frame.v * frame.height / h
        item = QGraphicsPixmapItem(QPixmap.fromImage(image))
        item.setTransform(QTransform(u[0], u[1], v[0], v[1], frame.corners[0][0], frame.corners[0][1]))
        item.setZValue(2.8)
        self.viewer.scene.addItem(item)
        self.fog_item = item

    # ------------------------------------------------------------------ the panel

    def pointsInCell(self):
        """
        How many regions, and points of the tools that outline many corals, have their centre in the current cell.
        """
        index = self.sweep.current
        regions = [(float(b.centroid[0]), float(b.centroid[1])) for b in self.viewer.annotations.seg_blobs]
        points = []
        for key in ("ISOLATE", "SEED"):
            tool = self.viewer.tools.tools[key]
            session = tool.sessions.get(self.viewer.image)
            if session is not None:
                points += [point.center() for point in session.points]
        return int(self.sweep.contains(index, regions).sum()), int(self.sweep.contains(index, points).sum())

    def viewCenter(self):
        rect = self.viewer.viewportToScene()
        return rect.center().x(), rect.center().y()

    def fitZoom(self):
        _, _, w, h = self.sweep.box(self.sweep.current)
        viewport = self.viewer.viewport()
        return SHARE_OF_VIEW * min(viewport.width() / max(w, 1.0), viewport.height() / max(h, 1.0))

    def isOnCell(self):
        """
        Whether the view is on the current cell: TAB marks a cell done only then. The middle of the view may be out
        of the cell, at the edges of the map, so what counts is that it shows the cell, or is inside of it.
        """
        fit = min(self.fitZoom(), self.viewer.ZOOM_FACTOR_MAX)
        if self.viewer.zoom_factor < MIN_ZOOM_SHARE * fit:
            return False

        cell = self.sweep.polygon(self.sweep.current)
        view = self.viewer.viewportToScene()
        side = 12
        a, b = np.meshgrid((np.arange(side) + 0.5) / side, (np.arange(side) + 0.5) / side)
        a, b = a.reshape(-1, 1), b.reshape(-1, 1)

        points = cell[0] + a * (cell[1] - cell[0]) + b * (cell[3] - cell[0])
        shown = np.mean((points[:, 0] >= view.left()) & (points[:, 0] <= view.right()) &
                        (points[:, 1] >= view.top()) & (points[:, 1] <= view.bottom()))
        if shown >= MIN_SHARE_ON_CELL:
            return True

        points = np.array([view.left(), view.top()]) + np.hstack((a * view.width(), b * view.height()))
        return bool(np.mean(self.sweep.contains(self.sweep.current, points)) >= MIN_SHARE_ON_CELL)

    def updatePanel(self):

        if not self.isOn():
            return

        sweep = self.sweep
        total = len(sweep) - sweep.count(BLANK)
        done, flagged, todo = sweep.count(DONE), sweep.count(FLAGGED), sweep.count(TODO)
        regions, points = self.pointsInCell()

        text = "<p>"
        if todo + flagged == 0:
            text += "<b>All {:d} cells are done.</b>".format(total)
        else:
            text += "<b>{:d} of {:d} cells done</b>".format(done, total)
            if flagged:
                text += "<br/>{:d} flagged".format(flagged)
        text += "<br/>In this cell:<br/>{:d} {:s}, {:d} {:s}</p>".format(
            regions, "region" if regions == 1 else "regions", points, "point" if points == 1 else "points")

        zoom = self.coverageZoom()
        if self.show_fog or todo + flagged == 0:
            gaps = self.coverage.gaps(zoom)
            if gaps:
                text += "<p>{:d}% looked at<br/>(at {:d}% zoom or more),<br/>{:d} {:s} left in purple</p>".format(
                    int(100 * self.coverage.share(zoom)), zoom, len(gaps), "place" if len(gaps) == 1 else "places")
            else:
                text += "<p>Everything was looked at,<br/>at {:d}% zoom or more.</p>".format(zoom)

        actions = []
        on_cell = self.isOnCell()
        following = sweep.following()
        if not on_cell:
            actions.append(("To the cell (Tab)", self.advance))
        else:
            actions.append(("Done, next (Tab)" if following is not None else "Done (Tab)", self.advance))
        here = None if on_cell else sweep.cellAt(*self.viewCenter())
        if here is not None and here != sweep.current and sweep.state(here) != BLANK:
            actions.append(("Start here", self.startHere))
        if on_cell:
            actions.append(("Flag", self.flag))
        # Tab goes one cell on, done or not: this goes to the work left, when Tab would not
        undone = sweep.next()
        if undone is not None and undone != sweep.current and undone != following:
            actions.append(("Next not done", self.nextUndone))
        actions.append(("Back (Shift+Tab)", self.goBack))
        if done + flagged > 0:
            actions.append(("Start over", self.startOver))
        if self.show_fog and self.coverage.gaps(zoom):
            actions.append(("Next gap", self.nextGap))
        if self.show_more or self.show_fog:
            actions.append(("Hide coverage" if self.show_fog else "Coverage", self.toggleFog))
        if self.show_more:
            actions.append(("Options", self.chooseOptions))
            actions.append(("Close", self.close))
        actions.append(("Less" if self.show_more else "More", self.toggleMore))

        self.panel.showMessage('<div style="text-align: left;">' + text + '</div>', actions=actions)
        self.panel.updatePosition()
        self.placePanel()

    def toggleMore(self):

        self.show_more = not self.show_more
        self.updatePanel()

    def placePanel(self):
        """
        Keep the panel off the cell.
        """
        corners = [self.viewer.mapFromScene(QPointF(float(x), float(y)))
                   for x, y in self.sweep.polygon(self.sweep.current)]
        xs, ys = [p.x() for p in corners], [p.y() for p in corners]
        cell = QRect(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        other = self.viewer.toolsMessagePanel
        self.panel.avoid(cell.intersected(self.viewer.viewport().rect()),
                         other.geometry() if other.isVisible() else QRect())

    # ------------------------------------------------------------------ the way

    def goToCell(self):

        if not self.isOn():
            return
        self.viewer.showBox(self.sweep.box(self.sweep.current), SHARE_OF_VIEW)
        self.viewer.viewChanged()
        self.draw()
        self.updatePanel()
        self.changed.emit()

    def advance(self):
        """
        TAB: the current cell is done, go to the one after it along the way, done or not. If the view is elsewhere,
        return to the cell first.
        """
        if not self.isOn():
            return
        if not self.isOnCell():
            self.goToCell()
            return
        self.leave(DONE)

    def flag(self):
        """
        Come back to this cell later (Next not done goes to it), and go on.
        """
        if self.isOn():
            self.leave(FLAGGED)

    def leave(self, state):

        self.lookAt()
        more = self.sweep.leave(state)
        self.save()
        if more:
            self.goToCell()
            return

        self.draw()
        self.changed.emit()
        zoom = self.coverageZoom()
        gaps = self.coverage.gaps(zoom)
        left = self.sweep.count(TODO) + self.sweep.count(FLAGGED)
        if left:
            text = "This is the last cell. {:d} {:s} not done: see Next not done".format(
                left, "cell is" if left == 1 else "cells are")
        elif gaps:
            self.show_fog = True
            self.drawFog()
            text = "All the cells are done. {:d} {:s} never looked at closely: see Next gap".format(
                len(gaps), "place was" if len(gaps) == 1 else "places were")
        else:
            text = "All the cells are done, and everything was looked at"
        self.updatePanel()
        self.viewer.showWarning(text, 8000)

    def nextUndone(self):
        """
        Go to the next cell to do, or else the next one flagged.
        """
        if not self.isOn():
            return
        undone = self.sweep.next()
        if undone is not None and undone != self.sweep.current:
            self.sweep.go(undone)
            self.save()
            self.goToCell()

    def goBack(self):

        if self.isOn() and self.sweep.back():
            self.save()
            self.goToCell()

    def startOver(self):
        """
        All the cells to do again, from the first, and nothing looked at.
        """
        if not self.isOn():
            return
        done, flagged = self.sweep.count(DONE), self.sweep.count(FLAGGED)
        if done + flagged == 0:
            return
        what = "{:d} {:s} done".format(done, "cell" if done == 1 else "cells")
        if flagged:
            what += " and {:d} flagged".format(flagged)
        answer = QMessageBox.question(self.viewer, "Guided Sweep",
                                      "Start the sweep over from the first cell? The " + what + " will have to be "
                                      "gone over again, and what has been looked at is forgotten.",
                                      QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        self.sweep.restart()
        self.coverage.reset()
        self.save()
        if self.show_fog:
            self.drawFog()
        self.goToCell()

    def startHere(self):
        """
        Go on from the cell in the middle of the view.
        """
        here = self.sweep.cellAt(*self.viewCenter())
        if here is not None and self.sweep.state(here) != BLANK:
            self.sweep.go(here)
            self.save()
            self.goToCell()

    # ------------------------------------------------------------------ what is looked at

    def currentView(self):
        rect = self.viewer.viewportToScene()
        return rect.left(), rect.top(), rect.right(), rect.bottom(), self.viewer.zoom_factor

    def lookAround(self):
        """
        Every now and then: if the view has not moved, what is in it has been looked at.
        """
        if not self.isOn() or not self.viewer.isVisible() or not self.viewer.window().isActiveWindow():
            return

        view = self.currentView()
        moved = view != self.last_view
        self.last_view = view
        if moved:
            # the buttons depend on where the view is
            self.updatePanel()
        else:
            self.lookAt()

    def lookAt(self):

        news = self.coverage.look(*self.currentView())
        if news and self.show_fog:
            self.drawFog()
            self.updatePanel()

    def toggleFog(self):

        self.show_fog = not self.show_fog
        self.last_gap = None
        if self.show_fog:
            self.drawFog()
        else:
            self.undrawFog()
        self.updatePanel()

    def nextGap(self):
        """
        Show the next place that was not looked at closely, the largest first.
        """
        zoom = self.coverageZoom()
        gaps = self.coverage.gaps(zoom)
        if not gaps:
            self.updatePanel()
            return

        # looking at one takes it off the list; if it did not (it is larger than the view), go on to the next
        position = 0
        if self.last_gap in gaps:
            position = (gaps.index(self.last_gap) + 1) % len(gaps)
        self.last_gap = gaps[position]

        (top, left, width, height), (x, y) = self.last_gap
        viewport = self.viewer.viewport()
        fit = SHARE_OF_VIEW * min(viewport.width() / max(width, 1.0), viewport.height() / max(height, 1.0))
        closest = zoom / 100.0 * 1.05
        if fit < closest:
            # it does not fit at the zoom it needs: start from a point of it, near the corner of the view
            w, h = viewport.width() / closest, viewport.height() / closest
            box = (y - 0.1 * h, x - 0.1 * w, w, h)
            share = 1.0
        else:
            # no closer than a cell
            w = max(width, self.sweep.cell_width * 0.5)
            h = max(height, self.sweep.cell_height * 0.5)
            box = (top - (h - height) / 2.0, left - (w - width) / 2.0, w, h)
            share = SHARE_OF_VIEW
        self.viewer.showBox(box, share, closest)
        self.viewer.viewChanged()
        self.updatePanel()


def polygonOf(points):
    return QPolygonF([QPointF(float(x), float(y)) for x, y in points])


def inset(points, share):
    """
    A polygon made smaller, towards its centre.
    """
    center = points.mean(axis=0)
    return center + (points - center) * (1.0 - share)


def isEditingText(viewer):
    """
    Whether TAB is wanted by something being written.
    """
    if isinstance(viewer.scene.focusItem(), QGraphicsTextItem):
        return True
    widget = QApplication.focusWidget()
    return widget is not None and any(widget.inherits(kind) for kind in ("QLineEdit", "QTextEdit", "QPlainTextEdit",
                                                                         "QAbstractSpinBox"))
