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
import weakref

import numpy as np

from PyQt5.QtCore import Qt, QSettings, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, \
    QMessageBox, QSlider, QVBoxLayout

from source import Device
from source.Blob import Blob
from source.ClassCodes import class_code
from source.CoralIdentifier import BALANCE_OUTLINES, FIT_LEAST_MM, FIT_MARGIN, MAX_PIECE, REDUCED_PIECE, SIZE, \
    TUNE_LEAST, UNKNOWN, Answer, CoralIdentifier, colourRange, cutPieces, expected, genusClass, isGenus, modelPath, resized, \
    thresholdFor
from source.Image import Image
from source.Label import Label
from source.Links import family
from source.RegionTransfer import find_table, link_orientation, pixel_matrix
from source.ReviewQueue import CLASSES, ReviewQueue, isAt, placeOf, store, stored
from source.TimepointLinks import OldRegion, classFromLinks, findLinks, globalShift
from source.genutils import qimageToNumpyArray
from source.tools.Tool import Tool

# the share of the classes given that should be right, where the threshold starts
RIGHT_DEFAULT = 0.95

# how many outlines are handed to the network at once, and how many that have a class are learnt from
OUTLINES_AT_ONCE = 8
LEARN_AT_MOST = 400

# how long the window may be busy cutting pieces of map (ms)
CUT_INTERVAL = 5

EMPTY, UNIDENTIFIED, SELECTED = "empty", "unidentified", "selected"
SCOPES = ((EMPTY, "Without a class"), (UNIDENTIFIED, "Without a class, or Unidentified_coral"),
          (SELECTED, "Selected (whatever their class)"))

METADATA_KEY = "taglab_identified"

TAG = "IDENTIFY"

# how many guesses are kept for an outline
GUESSES_KEPT = 4

# the classes of another timepoint: how much the mix of them weighs on the guesses, and how unlikely to the network the
# class of the colony a region is linked with must be for it to be left to the user. On sites it had never seen, the first
# filled in 74% at 96% right instead of 62%; the second questioned 4% of the right classes and 86% of those of another
# genus.
PRIOR_WEIGHT = 0.5
DOUBT = 0.02

# a timepoint has to have this many regions with a class to be of use
LEAST_CLASSES = 10

# the dictionary the classes come from
DICTIONARY = os.path.join("dictionaries", "carribean_corals.json")


class Suggestions(object):
    """
    The guesses for the outlines that were looked at, which are kept with the map.
    """

    @staticmethod
    def of(blob, image):
        """
        A list of (class, probability), or None.
        """
        kept = stored(image, TAG).get("guesses", {}).get(str(blob.id))
        try:
            x, y, guesses = kept
            return [(str(name), float(p)) for name, p in guesses] if isAt(blob, (x, y)) else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def asKept(blob, guesses):
        return placeOf(blob) + [[[name, round(p, 3)] for name, p in guesses[:GUESSES_KEPT]]]


class QtIdentifyDialog(QDialog):
    """
    What to identify, and how sure to be.
    """

    def __init__(self, parent, levels, tuned_levels, threshold, scope, use_genus, learn, learnable, timepoints=(),
                 earlier=None, link=True):
        super(QtIdentifyDialog, self).__init__(parent)

        self.setWindowTitle("Identify Corals")
        self.levels, self.tuned_levels, self.learnable = levels, tuned_levels, learnable

        self.combo_scope = QComboBox()
        for key, text in SCOPES:
            self.combo_scope.addItem(text, key)
        self.combo_scope.setCurrentIndex([key for key, _ in SCOPES].index(scope))

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(30, 99)
        self.slider.setValue(int(round(threshold * 100)))
        self.slider.setMinimumWidth(260)
        self.label_threshold = QLabel()
        self.label_expected = QLabel()
        self.label_expected.setWordWrap(True)

        self.check_genus = QCheckBox("Give the genus (e.g. Orbicella_sp.) when its species cannot be told apart")
        self.check_genus.setChecked(use_genus)
        self.check_learn = QCheckBox("Learn from the outlines of this map that have a class ({:d})".format(learnable))
        self.check_learn.setChecked(learn and learnable >= TUNE_LEAST)
        self.check_learn.setEnabled(learnable >= TUNE_LEAST)
        self.check_learn.setToolTip("Even 20 make it a good deal better at the corals, and the light, of this map.\n"
                                    "Those it has given a class to itself are not learnt from.")

        self.combo_earlier = QComboBox()
        self.combo_earlier.addItem("None", None)
        for image, classified in timepoints:
            self.combo_earlier.addItem("{:s} ({:d} regions with a class)".format(image.name, classified), image.id)
        index = self.combo_earlier.findData(earlier)
        self.combo_earlier.setCurrentIndex(max(0, index))
        self.combo_earlier.setToolTip("Regions on, or next to, a colony of that timepoint take its class, unless the "
                                      "network is sure it is something else;\nthe others are identified knowing which "
                                      "corals are common there.")
        self.check_link = QCheckBox("Link the regions to those colonies")
        self.check_link.setChecked(link)
        self.check_link.setToolTip("Regions that are on one of its colonies, or near enough to be what is left of it, "
                                   "are matched with it.")
        self.combo_earlier.currentIndexChanged.connect(self.updateEarlier)

        form = QFormLayout()
        form.addRow("Outlines:", self.combo_scope)
        form.addRow("Classes of another timepoint:", self.combo_earlier)
        form.addRow("", self.check_link)
        form.addRow("Confidence needed:", self.slider)
        form.addRow("", self.label_threshold)
        form.addRow("", self.label_expected)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout()
        layout.addLayout(form)
        layout.addWidget(self.check_genus)
        layout.addWidget(self.check_learn)
        layout.addWidget(buttons)
        self.setLayout(layout)

        self.slider.valueChanged.connect(self.updateExpected)
        self.check_learn.stateChanged.connect(self.updateExpected)
        self.updateExpected()
        self.updateEarlier()

    def updateEarlier(self, _=None):
        self.check_link.setEnabled(self.earlier() is not None)

    def earlier(self):
        return self.combo_earlier.currentData()

    def link(self):
        return self.check_link.isChecked()

    def updateExpected(self, _=None):

        threshold = self.threshold()
        self.label_threshold.setText("{:d}%: below it the outline is left to you".format(self.slider.value()))
        self.label_expected.setText(expectation(self.tuned_levels if self.learn() else self.levels, threshold))

    def threshold(self):
        return self.slider.value() / 100.0

    def scope(self):
        return self.combo_scope.currentData()

    def useGenus(self):
        return self.check_genus.isChecked()

    def learn(self):
        return self.check_learn.isChecked()


def expectation(levels, threshold):

    share, right = expected(levels, threshold)
    return "On reefs it had never seen it filled in {:.0f}%, {:.0f}% of them right".format(100 * share, 100 * right)


class IdentifyWorker(QThread):
    """
    Runs the network, so that the window goes on responding. It is given copies of the pieces of map it needs.
    """

    loaded = pyqtSignal(object)
    described = pyqtSignal()
    finished_all = pyqtSignal(object, int)
    failed = pyqtSignal(str)

    def __init__(self, model_file, device):
        super(IdentifyWorker, self).__init__()

        self.model_file = model_file
        self.device = device
        self.jobs = queue.Queue()
        self.cancelled = False

    def submit(self, job):
        self.jobs.put(job)

    def stop(self):
        self.cancelled = True
        self.jobs.put(None)

    def run(self):

        identifier = None
        features = {}
        try:
            identifier = CoralIdentifier(self.model_file, self.device)
            self.loaded.emit((identifier.levels, identifier.tuned_levels))

            while not self.cancelled:
                job = self.jobs.get()
                if job is None:
                    break

                if job[0] == "describe":
                    _, keys, pieces, colours = job
                    for key, vector in zip(keys, identifier.describe(pieces, colours)):
                        features[key] = vector
                    if not self.cancelled:
                        self.described.emit()
                else:
                    _, learn, targets = job
                    learn = [(key, name) for key, name in learn if key in features]
                    learnt = 0
                    if learn:
                        learnt = identifier.tune(np.stack([features[key] for key, _ in learn]),
                                                 [name for _, name in learn])
                    targets = [key for key in targets if key in features]
                    result = {}
                    if targets:
                        probabilities = identifier.probabilities(np.stack([features[key] for key in targets]))
                        result = dict(zip(targets, probabilities))
                    # what is needed to decide, without the network
                    judge = Judge(identifier.classes, identifier.tuned_levels if learnt else identifier.levels)
                    if not self.cancelled:
                        self.finished_all.emit((result, judge), learnt)

        except Exception as e:
            if not self.cancelled:
                self.failed.emit(Device.failureMessage(e, self.device))
        finally:
            identifier = None
            Device.releaseMemory()


class Judge(object):
    """
    Decides on probabilities, once the network is gone.
    """

    def __init__(self, classes, levels):
        self.classes = classes
        self.levels = levels

    species = CoralIdentifier.species
    answer = CoralIdentifier.answer
    targets = CoralIdentifier.targets

    def chanceOf(self, probabilities, name):
        """
        How likely a class is, by the probabilities; that of its species together if it is a genus. None if the network
        does not know of it.
        """
        row = self.targets([name])[0]
        return float((probabilities * row).sum()) if row.any() else None


class IdentifyCorals(Tool):
    """
    Give a class to the outlines of a map, and leave the uncertain ones to the user.
    """

    # the two viewers share what is left to review on a map, the likeliest first
    queues = weakref.WeakKeyDictionary()

    # thresholds and what to expect of them, read once
    levels = None
    tuned_levels = None
    classes = ()

    # classes were added to the dictionary of the project
    dictionaryExtended = pyqtSignal()

    def __init__(self, viewerplus):
        super(IdentifyCorals, self).__init__(viewerplus)

        self.active = False
        self.worker = None
        self.show_help = False
        self.resetRun()

        # pieces of map are cut a few at a time, between other events
        self.timer = QTimer(self)
        self.timer.setInterval(CUT_INTERVAL)
        self.timer.timeout.connect(self.cutSome)

        # many regions may change at once: the panel is brought up to date after them
        self.refresh = QTimer(self)
        self.refresh.setSingleShot(True)
        self.refresh.setInterval(50)
        self.refresh.timeout.connect(self.updatePanel)

        self.viewerplus.activeImageChanged.connect(self.imageChanged)
        self.viewerplus.selectionChanged.connect(self.selectionChanged)
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.quitting)

        message = "<p><i>Identify the corals that are outlined</i></p>"
        message += "<p>Outlines it is sure of get a class. The others are left to you:<br/>\
                    <b>Review</b> (V) shows them one by one, with the likeliest classes to choose from,<br/>and any tool can be used meanwhile, to edit their outlines for example.</p>"
        message += "<p>It learns from the outlines of this map that have a class: give one to some<br/>\
                    of those left (20 help a lot) and <b>identify again</b>.</p>"
        message += "<p>Trained on corals of the Caribbean.</p>"
        self.tool_message = message

    # ------------------------------------------------------------------ settings

    def settings(self):
        return QSettings("VCLAB", "TagLab")

    def threshold(self, levels):
        """
        The confidence needed: what the user has chosen, or what is right often enough by the given levels.
        """
        value = self.settings().value("identify-threshold", defaultValue=0.0, type=float)
        if value > 0:
            return value
        return thresholdFor(levels, RIGHT_DEFAULT) if levels else 0.9

    def scope(self):
        scope = self.settings().value("identify-scope", defaultValue=EMPTY, type=str)
        return scope if scope in [key for key, _ in SCOPES] else EMPTY

    def useGenus(self):
        return self.settings().value("identify-genus", defaultValue=True, type=bool)

    def learns(self):
        return self.settings().value("identify-learn", defaultValue=True, type=bool)

    # ------------------------------------------------------------------ another timepoint

    def timepoints(self):
        """
        The other maps of the project with enough regions that have a class, the latest first, with how many.
        """
        image = self.viewerplus.image
        found = []
        for other in self.viewerplus.project.images:
            if other is image:
                continue
            classified = sum(1 for blob in other.annotations.seg_blobs if blob.class_name not in UNKNOWN)
            if classified >= LEAST_CLASSES:
                found.append((other, classified))
        return sorted(found, key=lambda item: str(item[0].acquisition_date), reverse=True)

    def earlierImage(self):
        """
        The timepoint whose classes are used: the one chosen, or by default the latest before this one.
        """
        image = self.viewerplus.image
        if image is None:
            return None
        chosen = stored(image, TAG).get("earlier")
        timepoints = [other for other, _ in self.timepoints()]
        if chosen is not None:
            return next((other for other in timepoints if other.id == chosen), None)
        before = [other for other in timepoints
                  if other.acquisition_date and image.acquisition_date and str(other.acquisition_date) < str(image.acquisition_date)]
        return before[0] if before else None

    def linksRegions(self):
        return bool(stored(self.viewerplus.image, TAG).get("link", True))

    def linksTo(self, source, targets):
        """
        The links of the regions to the colonies of another timepoint, as {id of the region: [Link]}. Those that are
        matched with one of them already keep their matches, and are left out.
        """
        project, image = self.viewerplus.project, self.viewerplus.image
        matrix = pixel_matrix(source, image)
        if matrix is None:
            return {}

        table = find_table(project, source, image)
        matched = set()
        if table is not None:
            mine, theirs = ("Blob2", "Blob1") if table.source is source else ("Blob1", "Blob2")
            data = table.data
            matched = set(int(i) for i in data[(data[mine] >= 0) & (data[theirs] >= 0)][mine])
        targets = [blob for blob in targets if blob.id not in matched]
        if not targets:
            return {}

        olds = [OldRegion(blob, matrix) for blob in source.annotations.seg_blobs]
        boxes = np.array([blob.bbox for blob in targets], dtype=np.float64)
        area = [int(boxes[:, 0].min()), int(boxes[:, 1].min()), int((boxes[:, 1] + boxes[:, 2]).max() - boxes[:, 1].min()),
                int((boxes[:, 0] + boxes[:, 3]).max() - boxes[:, 0].min())]
        dx, dy = globalShift(olds, targets, area, image.pixelSize())
        if dx or dy:
            matrix = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]]) @ matrix
            olds = [OldRegion(blob, matrix) for blob in source.annotations.seg_blobs]

        links = {}
        for link in findLinks(olds, targets, image.pixelSize()):
            links.setdefault(link.new.id, []).append(link)
        return links

    def storeLinks(self, source, links):
        """
        Match the regions with the colonies they are linked with. A colony and the regions it is linked with, and those
        they were matched with already, are matched all together.
        """
        viewer, project, image = self.viewerplus, self.viewerplus.project, self.viewerplus.image
        table = find_table(project, source, image)
        if table is None:
            first, second = link_orientation(project, source, image)
            table = project.createCorrespondencesTable(project.images.index(first), project.images.index(second))
        snapshot = project.matchSnapshot(image)
        forward = table.source is source

        parent = {}

        def root(node):
            while parent.setdefault(node, node) != node:
                node = parent[node]
            return node

        def join(a, b):
            parent[root(a)] = root(b)

        for found in links.values():
            for link in found:
                join(("old", link.old.id), ("new", link.new.id))
        data = table.data
        old_column, new_column = ("Blob1", "Blob2") if forward else ("Blob2", "Blob1")
        nodes = set(parent)
        for i, j in zip(data[old_column], data[new_column]):
            if i >= 0 and j >= 0 and (("old", int(i)) in nodes or ("new", int(j)) in nodes):
                join(("old", int(i)), ("new", int(j)))

        groups = {}
        for node in list(parent):
            groups.setdefault(root(node), []).append(node)
        for members in groups.values():
            olds = [source.annotations.blobById(i) for kind, i in members if kind == "old"]
            news = [image.annotations.blobById(i) for kind, i in members if kind == "new"]
            olds, news = [b for b in olds if b is not None], [b for b in news if b is not None]
            if olds and news:
                if forward:
                    table.set(olds, news)
                else:
                    table.set(news, olds)

        for change in project.matchChanges(snapshot):
            viewer.undo_data.setMatches(*change)
        project.correspTableChanged.emit()

    def readLevels(self):
        """
        What to expect of the thresholds is in the model file.
        """
        if IdentifyCorals.levels is None and os.path.exists(modelPath(self.viewerplus.taglab_dir)):
            try:
                import torch
                data = torch.load(modelPath(self.viewerplus.taglab_dir), map_location="cpu", weights_only=True,
                                  mmap=True)
                IdentifyCorals.levels = [tuple(level) for level in data["levels"]]
                IdentifyCorals.tuned_levels = [tuple(level) for level in data.get("tuned_levels", data["levels"])]
                IdentifyCorals.classes = tuple(data["classes"])
            except Exception as e:
                self.log.emit("[TOOL][IDENTIFY] The model could not be read: " + str(e))
        return IdentifyCorals.levels

    def currentLevels(self, learning):

        self.readLevels()
        return IdentifyCorals.tuned_levels if learning else IdentifyCorals.levels

    # ------------------------------------------------------------------ being switched on and off

    def activate(self):

        self.active = True
        self.updatePanel()

    def deactivate(self):

        self.cancelRun()
        self.active = False
        self.viewerplus.clearMessage()

    def reset(self):
        pass

    def imageClosing(self):
        self.cancelRun()

    def imageChanged(self, image=None):

        if self.active:
            self.updatePanel()

    @pyqtSlot(Image, str, Blob)
    def classChanged(self, image, class_name, blob):

        if self.active and not self.isRunning():
            self.refresh.start()

    def selectionChanged(self):

        if self.active and not self.isRunning() and self.scope() == SELECTED:
            self.refresh.start()

    def quitting(self):
        self.cancelRun()

    # ------------------------------------------------------------------ the outlines

    def blobs(self):
        return list(self.viewerplus.annotations.seg_blobs) if self.viewerplus.image is not None else []

    def targets(self):
        """
        The outlines to identify.
        """
        scope = self.scope()
        if scope == SELECTED:
            return list(self.viewerplus.selected_blobs)
        names = UNKNOWN if scope == UNIDENTIFIED else (UNKNOWN[0],)
        return [blob for blob in self.blobs() if blob.class_name in names]

    def given(self):
        """
        The classes given by the tool on this map: {id of the region: (class, confidence)}.
        """
        metadata = self.viewerplus.image.metadata
        data = metadata.get(METADATA_KEY) if isinstance(metadata, dict) else None
        return data if isinstance(data, dict) else {}

    def recordGiven(self, given):

        image = self.viewerplus.image
        metadata = dict(image.metadata) if isinstance(image.metadata, dict) else {}
        present = {str(blob.id): blob.class_name for blob in self.blobs()}
        kept = {key: value for key, value in self.given().items() if present.get(key) == value[0]}
        kept.update(given)
        metadata[METADATA_KEY] = kept
        image.metadata = metadata

    def forgetGiven(self, blob):
        """
        The user has confirmed the class of a region: it is the user's now.
        """
        image = self.viewerplus.image
        given = dict(self.given())
        if given.pop(str(blob.id), None) is not None:
            metadata = dict(image.metadata)
            metadata[METADATA_KEY] = given
            image.metadata = metadata

    def learnable(self, targets=()):
        """
        The outlines that were given a class by the user.
        """
        given = self.given()
        excluded = set(id(blob) for blob in targets)
        found = []
        for blob in self.blobs():
            if blob.class_name in UNKNOWN or id(blob) in excluded:
                continue
            mark = given.get(str(blob.id))
            if mark is not None and mark[0] == blob.class_name:
                continue
            found.append(blob)
        return found

    # ------------------------------------------------------------------ the dictionary of the project

    def names(self):
        """
        How the classes are called in the project: their full names, or their codes (e.g. OFAV).
        """
        self.readLevels()
        labels = self.viewerplus.project.labels
        genera = [genusClass(name) for name in IdentifyCorals.classes]
        found = {}
        for name in list(IdentifyCorals.classes) + [genus for genus in genera if genus is not None]:
            for label in (name, class_code(name)):
                if label in labels:
                    found[name] = label
                    break
        return found

    def addDictionary(self):
        """
        Add the corals of the Caribbean to the dictionary of the project. The classes it has stay as they are.
        """
        with open(os.path.join(self.viewerplus.taglab_dir, DICTIONARY)) as f:
            entries = json.load(f)["Labels"]
        labels = self.viewerplus.project.labels
        for entry in entries:
            if entry["name"] not in labels:
                labels[entry["name"]] = Label(id=entry["id"], name=entry["name"], fill=entry["fill"],
                                              border=entry["border"])
        self.log.emit("[TOOL][IDENTIFY] The corals of the Caribbean were added to the dictionary.")
        self.dictionaryExtended.emit()
        self.updatePanel()

    # ------------------------------------------------------------------ the panel

    def updatePanel(self):

        if not self.active:
            return
        show = self.viewerplus.showMessage

        if self.viewerplus.image is None:
            show(self.panelText(""))
            return

        if self.isRunning():
            text = "<p><b>{:s}</b></p>".format(self.progress())
            show(self.panelText(text, False), actions=[("Cancel", self.cancelAndTell), ("Move", self.movePanel)])
            return

        if not os.path.exists(modelPath(self.viewerplus.taglab_dir)):
            show(self.panelText("<p><b>models/{:s} was not found.</b> Run <i>python update.py</i> in the "
                                "TagLab folder to download it.</p>".format(
                os.path.basename(modelPath(self.viewerplus.taglab_dir)))))
            return

        if not self.names():
            show(self.panelText("<p><b>The dictionary of this project has no classes of corals.</b></p>"),
                 actions=[("Add the Caribbean corals", self.addDictionary), ("Move", self.movePanel)])
            return

        targets, learnable = self.targets(), len(self.learnable())
        review = self.regionsToReview()
        learning = self.learns() and learnable >= TUNE_LEAST
        levels = self.currentLevels(learning)
        threshold = self.threshold(levels)

        what = {EMPTY: "without a class", UNIDENTIFIED: "without a class or unidentified", SELECTED: "selected"}
        text = "<p><b>{:d} {:s} {:s}</b>".format(len(targets), "outline" if len(targets) == 1 else "outlines",
                                                 what[self.scope()])
        if learning:
            text += ", {:d} on this map to learn from".format(learnable)
        text += "<br/>Confidence needed: {:.0f}%".format(100 * threshold)
        earlier = self.earlierImage()
        if earlier is not None:
            text += "<br/>With the classes of {:s}{:s}".format(earlier.name, ", linking" if self.linksRegions() else "")
        text += "</p>"
        last = stored(self.viewerplus.image, TAG).get("last")
        if last is not None:
            text += "<p>{:s}</p>".format(last)
        elif levels:
            text += "<p>{:s}</p>".format(expectation(levels, threshold))

        actions = []
        if targets:
            actions.append(("Identify again" if last is not None else "Identify", self.apply))
        if review:
            begun = self.queue().current is not None
            actions.append(("{:s} ({:d})".format("Continue review" if begun else "Review", len(review)), self.review))
        actions.append(("Options", self.chooseOptions))
        actions.append(("Hide help" if self.show_help else "Help", self.toggleHelp))
        actions.append(("Move", self.movePanel))
        show(self.panelText(text, self.show_help or last is None), actions=actions)

    def panelText(self, text, usage=True):
        return '<div style="text-align: left;">' + (self.tool_message if usage else "") + text + '</div>'

    def toggleHelp(self):
        self.show_help = not self.show_help
        self.updatePanel()

    def movePanel(self):
        self.viewerplus.toolsMessagePanel.switchPosition()

    def progress(self):

        total = len(self.queue_blobs)
        if self.colours is None:
            return "Looking at the colours of the map..."
        if self.done < total:
            return "Looking at outline {:d} of {:d}...".format(min(self.done + 1, total), total)
        return "Identifying..."

    def chooseOptions(self):

        if self.isRunning():
            return
        if not self.readLevels():
            return
        learnable = len(self.learnable())
        learning = self.learns() and learnable >= TUNE_LEAST
        threshold = self.threshold(self.currentLevels(learning))
        earlier = self.earlierImage()
        dialog = QtIdentifyDialog(self.viewerplus, IdentifyCorals.levels, IdentifyCorals.tuned_levels, threshold,
                                  self.scope(), self.useGenus(), self.learns(), learnable, self.timepoints(),
                                  earlier.id if earlier is not None else None, self.linksRegions())
        if dialog.exec_() != QDialog.Accepted:
            return
        self.keep(earlier=dialog.earlier() if dialog.earlier() is not None else "", link=dialog.link())

        settings = self.settings()
        if abs(dialog.threshold() - threshold) > 0.005:
            settings.setValue("identify-threshold", dialog.threshold())
        settings.setValue("identify-scope", dialog.scope())
        settings.setValue("identify-genus", dialog.useGenus())
        if learnable >= TUNE_LEAST:
            settings.setValue("identify-learn", dialog.learn())
        self.updatePanel()

    # ------------------------------------------------------------------ running

    def resetRun(self):

        self.run_targets = []
        self.run_learn = []
        self.queue_blobs = []      # the outlines to describe: (key, region)
        self.sample = []           # outlines the colours are taken from
        self.sample_images = []
        self.colours = None
        self.next = 0
        self.waiting = 0           # batches handed to the worker and not yet back
        self.done = 0
        self.asked = False

    def isRunning(self):
        return self.worker is not None

    def apply(self):
        """
        Identify the outlines (the Identify button, or SPACEBAR).
        """
        if self.isRunning() or self.viewerplus.image is None:
            return
        model_file = modelPath(self.viewerplus.taglab_dir)
        if not os.path.exists(model_file):
            box = QMessageBox()
            box.setText("The network of this tool was not found: " + model_file +
                        "\n\nRun \"python update.py\" in the TagLab folder to download it.")
            box.exec()
            return

        if not self.names():
            self.updatePanel()
            return

        targets = self.targets()
        if not targets:
            self.viewerplus.showWarning("There are no outlines to identify")
            return

        self.resetRun()
        self.run_targets = targets
        if self.learns():
            learn = self.learnable(targets)
            if len(learn) > LEARN_AT_MOST:
                order = np.random.default_rng(0).permutation(len(learn))[:LEARN_AT_MOST]
                learn = [learn[i] for i in order]
            self.run_learn = learn if len(learn) >= TUNE_LEAST else []

        self.queue_blobs = [(("learn", i), blob) for i, blob in enumerate(self.run_learn)] + \
                           [(("target", i), blob) for i, blob in enumerate(self.run_targets)]
        everything = self.blobs()
        order = np.random.default_rng(1).permutation(len(everything))[:BALANCE_OUTLINES]
        self.sample = [everything[i] for i in order]

        self.log.emit("[TOOL][IDENTIFY] Run begins on {:d} outlines.".format(len(targets)))
        self.worker = IdentifyWorker(model_file, Device.bestDevice())
        self.worker.loaded.connect(self.workerLoaded)
        self.worker.described.connect(self.workerDescribed)
        self.worker.finished_all.connect(self.workerFinished)
        self.worker.failed.connect(self.workerFailed)
        self.worker.start()
        self.updatePanel()

    def fromWorker(self):
        # what a stopped worker had still to say (its sender may be gone)
        return self.worker is not None and self.sender() is self.worker

    def workerLoaded(self, levels):

        if not self.fromWorker():
            return
        IdentifyCorals.levels, IdentifyCorals.tuned_levels = levels
        self.timer.start()

    def read(self, left, top, side, size):
        """
        A square of the map, as an RGB array.
        """
        piece = self.viewerplus.img_map.copy(left, top, side, side)
        if side > MAX_PIECE:
            piece = piece.scaled(REDUCED_PIECE, REDUCED_PIECE, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        return resized(qimageToNumpyArray(piece.convertToFormat(QImage.Format_RGB32)), size)

    def cutSome(self):
        """
        Cut the pieces of map of some outlines, if the worker can do with them.
        """
        if self.worker is None:
            self.timer.stop()
            return

        pixel_size = max(1e-6, self.viewerplus.image.pixelSize())

        if self.colours is None:
            for blob in self.sample[len(self.sample_images):len(self.sample_images) + OUTLINES_AT_ONCE]:
                s = int(max(round(FIT_LEAST_MM / pixel_size), np.ceil(max(blob.bbox[2], blob.bbox[3]) * FIT_MARGIN)))
                x = int(blob.bbox[1] + blob.bbox[2] / 2.0 - s / 2.0)
                y = int(blob.bbox[0] + blob.bbox[3] / 2.0 - s / 2.0)
                self.sample_images.append(self.read(x, y, s, SIZE))
            if len(self.sample_images) >= len(self.sample):
                self.colours = colourRange(self.sample_images)
                self.sample_images = []
                self.updatePanel()
            return

        if self.waiting >= 2:
            return

        if self.next >= len(self.queue_blobs):
            if self.waiting == 0 and not self.asked:
                self.asked = True
                self.timer.stop()
                full = {label: name for name, label in self.names().items()}
                self.worker.submit(("finish", [(("learn", i), full.get(blob.class_name, blob.class_name))
                                               for i, blob in enumerate(self.run_learn)],
                                    [("target", i) for i in range(len(self.run_targets))]))
                self.updatePanel()
            return

        keys, pieces = [], []
        for key, blob in self.queue_blobs[self.next:self.next + OUTLINES_AT_ONCE]:
            piece = cutPieces(self.read, blob.getMask(), int(blob.bbox[1]), int(blob.bbox[0]), pixel_size)
            if piece is not None:
                keys.append(key)
                pieces.append(piece)
        self.next += OUTLINES_AT_ONCE
        if pieces:
            self.waiting += 1
            self.worker.submit(("describe", keys, pieces, self.colours))

    def workerDescribed(self):

        if not self.fromWorker():
            return
        self.waiting -= 1
        self.done = min(len(self.queue_blobs), self.done + OUTLINES_AT_ONCE)
        self.updatePanel()

    def workerFailed(self, message):

        if not self.fromWorker():
            return
        self.cancelRun()
        self.updatePanel()
        box = QMessageBox()
        box.setText(message)
        box.exec()

    def workerFinished(self, results, learnt):

        if not self.fromWorker():
            return
        targets = self.run_targets
        self.cancelRun()

        probabilities, judge = results
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.assign([(blob, probabilities.get(("target", i))) for i, blob in enumerate(targets)], judge, learnt)
        finally:
            QApplication.restoreOverrideCursor()
        self.updatePanel()

    def cancelRun(self):

        self.timer.stop()
        if self.worker is None:
            return
        worker, self.worker = self.worker, None
        worker.stop()
        worker.wait()
        self.resetRun()

    def cancelAndTell(self):

        self.cancelRun()
        self.updatePanel()

    # ------------------------------------------------------------------ classes

    def assign(self, outlines, judge, learnt):
        """
        Give a class to the outlines that are sure, in one step to undo.

        :param outlines: list of (region, its probabilities or None)
        """
        viewer, project, image = self.viewerplus, self.viewerplus.project, self.viewerplus.image
        present = set(id(blob) for blob in viewer.annotations.seg_blobs)
        outlines = [(blob, p) for blob, p in outlines if id(blob) in present and p is not None]
        threshold = self.threshold(judge.levels)
        labels = self.names()

        # another timepoint: what the regions are linked with there, and which corals are common there
        source = self.earlierImage()
        links, prior = {}, None
        if source is not None:
            QApplication.processEvents()
            links = self.linksTo(source, [blob for blob, _ in outlines])
            if self.linksRegions() and links:
                self.storeLinks(source, links)
            full = {label: name for name, label in labels.items()}
            known = [full.get(blob.class_name, blob.class_name) for blob in source.annotations.seg_blobs
                     if blob.class_name not in UNKNOWN]
            counts = judge.targets(known)
            counts = (counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)).sum(axis=0) + 1.0
            prior = (counts / counts.sum()) ** PRIOR_WEIGHT
        linked_class = {blob_id: classFromLinks(found) for blob_id, found in links.items()}

        # pieces of one coral, on this map and on others, are of one class
        project.updateGenets()
        relatives = {}
        for other in project.images:
            for blob in other.annotations.seg_blobs:
                if blob.genet is not None:
                    relatives.setdefault(blob.genet, []).append(blob)
        chances = {id(blob): p for blob, p in outlines}

        # what is kept of the runs before, without the regions that are gone
        ids = set(str(blob.id) for blob in viewer.annotations.seg_blobs)
        kept = {key: value for key, value in stored(image, TAG).get("guesses", {}).items() if key in ids}
        given, left, matched, as_genus, doubted = {}, [], 0, 0, 0
        full = {label: name for name, label in labels.items()}
        genera = [label for name, label in labels.items() if isGenus(name)]
        decided = []
        for blob, p in outlines:

            family = relatives.get(blob.genet, [blob]) if blob.genet is not None else [blob]
            names = set(b.class_name for b in family if b.class_name not in UNKNOWN and id(b) not in chances)
            together = [chances[id(b)] for b in family if id(b) in chances]
            if len(together) > 1:
                p = np.exp(np.mean(np.log(np.maximum(together, 1e-6)), axis=0))
                p = p / p.sum()
            if prior is not None:
                p = p * prior
                p = p / p.sum()
            if linked_class.get(blob.id) is not None:
                names = {linked_class[blob.id]}

            answer = judge.answer(p, threshold, self.useGenus(), labels)
            guesses = [(labels[name], chance) for name, chance in answer.guesses if name in labels]
            kept[str(blob.id)] = Suggestions.asKept(blob, guesses)
            answer = Answer(labels.get(answer.name), answer.confidence, guesses)
            genus = answer.name is not None and answer.name in genera
            if len(names) == 1:
                name = next(iter(names))
                # the colony it is linked with says what it is, unless the network is sure it is not that
                chance = judge.chanceOf(p, full.get(name, name))
                if chance is not None and chance < DOUBT:
                    answer = Answer(None, chance, answer.guesses)
                    doubted += 1
                else:
                    answer = Answer(name, 1.0, answer.guesses)
                    matched += 1
                genus = False
            decided.append((blob, answer, genus))

        for blob, answer, genus in decided:
            if answer.name is None:
                left.append((answer.confidence, blob))
                continue
            viewer.setBlobClass(blob, answer.name)
            given[str(blob.id)] = [answer.name, round(answer.confidence, 3)]
            if genus:
                as_genus += 1
        viewer.saveUndo()
        self.recordGiven(given)

        left.sort(key=lambda item: -item[0])
        # those just looked at again are put in their new order, before the others that still have no class
        queue = self.queue()
        others = [blob for blob in self.regionsToReview() if id(blob) not in chances]
        queue.restart()
        queue.places = {}
        queue.add([blob for _, blob in left] + others)

        viewer.resetSelection()
        viewer.scene.invalidate()

        text = "{:d} identified".format(len(given))
        details = []
        if as_genus:
            details.append("{:d} to genus".format(as_genus))
        if matched:
            details.append("{:d} from {:s}".format(matched, source.name if source is not None else "their matches"))
        if details:
            text += " (" + ", ".join(details) + ")"
        text += ", {:d} left to you".format(len(left))
        if doubted:
            text += " ({:d} unlike what they are linked with)".format(doubted)
        if links and self.linksRegions():
            text += ". {:d} linked to {:s}".format(len(links), source.name)
        if learnt:
            text += ". Learnt from {:d}".format(learnt)
        self.keep(guesses=kept, last=text)
        viewer.showWarning(text, 8000)
        self.log.emit("[TOOL][IDENTIFY] Run ends: " + text)

    # ------------------------------------------------------------------ review

    def queue(self):

        image = self.viewerplus.image
        queue = IdentifyCorals.queues.get(image)
        if queue is None:
            queue = ReviewQueue()
            queue.readDict(stored(image, TAG).get("queue", {}))
            IdentifyCorals.queues[image] = queue
        return queue

    def keep(self, **values):
        """
        Keep the review, and other values, with the map.
        """
        image = self.viewerplus.image
        data = dict(stored(image, TAG))
        data.update(values)
        data["queue"] = self.queue().toDict()
        store(image, TAG, data)

    def regionsToReview(self):
        """
        The outlines that were left, and still have no class.
        """
        if self.viewerplus.image is None or not self.queue().places:
            return []
        return self.queue().present([blob for blob in self.blobs() if blob.class_name in UNKNOWN])

    def review(self):
        """
        Go over the outlines that were left, with any tool.
        """
        self.viewerplus.review.start(CLASSES)

    def passGuesses(self, pieces):
        """
        The pieces of a region, as (region, piece), have its guesses.
        """
        guesses = dict(stored(self.viewerplus.image, TAG).get("guesses", {}))
        for old, new in pieces:
            kept = guesses.get(str(old.id))
            if kept:
                guesses[str(new.id)] = placeOf(new) + [kept[2]]
        self.keep(guesses=guesses)

    def choices(self, blob):
        """
        The likeliest classes of a region, with that of the genus of the first.
        """
        labels = self.names()
        full = {label: name for name, label in labels.items()}
        guesses = [(name, p) for name, p in (Suggestions.of(blob, self.viewerplus.image) or []) if name in full]
        choices = guesses[:3]
        if choices:
            genus = genusClass(full[choices[0][0]])
            if genus in labels and labels[genus] not in [name for name, _ in choices]:
                choices.append((labels[genus], sum(p for name, p in guesses if genusClass(full[name]) == genus)))

        # what the colonies it is linked with on other maps are
        image = self.viewerplus.image
        for other_image, other in family(self.viewerplus.project, image, [blob]):
            name = other.class_name
            if other_image is not image and name not in UNKNOWN and name not in [n for n, _ in choices]:
                chance = dict(guesses).get(name, 0.0)
                choices.insert(0, (name, chance))
                break
        return choices
