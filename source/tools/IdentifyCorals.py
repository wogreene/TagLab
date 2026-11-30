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
from source.ReviewQueue import ReviewQueue, inSight, isAt, placeOf, store, stored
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

    def __init__(self, parent, levels, tuned_levels, threshold, scope, use_genus, learn, learnable):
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

        form = QFormLayout()
        form.addRow("Outlines:", self.combo_scope)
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
        self.reviewed = None       # the region being reviewed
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
                    <b>Review</b> shows them one by one, with the likeliest classes to choose from.</p>"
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
        self.reviewed = None
        self.active = False
        self.viewerplus.clearMessage()

    def reset(self):
        pass

    def imageClosing(self):
        self.cancelRun()
        self.reviewed = None

    def imageChanged(self, image=None):

        self.reviewed = None
        if self.active:
            self.updatePanel()

    @pyqtSlot(Image, str, Blob)
    def classChanged(self, image, class_name, blob):

        if self.active and not self.isRunning():
            self.refresh.start()

    def selectionChanged(self):

        if self.active and not self.isRunning() and self.reviewed is None and self.scope() == SELECTED:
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
            show(self.panelText("<p><b>models/{:s} was not found.</b></p>".format(
                os.path.basename(modelPath(self.viewerplus.taglab_dir)))))
            return

        if not self.names():
            show(self.panelText("<p><b>The dictionary of this project has no classes of corals.</b></p>"),
                 actions=[("Add the Caribbean corals", self.addDictionary), ("Move", self.movePanel)])
            return

        if self.reviewed is not None and self.showReview():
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
        text += "<br/>Confidence needed: {:.0f}%</p>".format(100 * threshold)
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
            actions.append(("{:s} ({:d})".format("Continue review" if begun else "Review", len(review)), self.reviewNext))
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
        dialog = QtIdentifyDialog(self.viewerplus, IdentifyCorals.levels, IdentifyCorals.tuned_levels, threshold,
                                  self.scope(), self.useGenus(), self.learns(), learnable)
        if dialog.exec_() != QDialog.Accepted:
            return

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
            box.setText("The network of this tool was not found: " + model_file)
            box.exec()
            return

        if not self.names():
            self.updatePanel()
            return

        targets = self.targets()
        if not targets:
            self.viewerplus.showWarning("There are no outlines to identify")
            return

        self.reviewed = None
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
        given, left, matched, as_genus = {}, [], 0, 0
        genera = [label for name, label in labels.items() if isGenus(name)]
        decided = []
        for blob, p in outlines:

            family = relatives.get(blob.genet, [blob]) if blob.genet is not None else [blob]
            names = set(b.class_name for b in family if b.class_name not in UNKNOWN and id(b) not in chances)
            together = [chances[id(b)] for b in family if id(b) in chances]
            if len(together) > 1:
                p = np.exp(np.mean(np.log(np.maximum(together, 1e-6)), axis=0))
                p = p / p.sum()

            answer = judge.answer(p, threshold, self.useGenus(), labels)
            guesses = [(labels[name], chance) for name, chance in answer.guesses if name in labels]
            kept[str(blob.id)] = Suggestions.asKept(blob, guesses)
            answer = Answer(labels.get(answer.name), answer.confidence, guesses)
            genus = answer.name is not None and answer.name in genera
            if len(names) == 1:
                name = next(iter(names))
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
            details.append("{:d} from their matches".format(matched))
        if details:
            text += " (" + ", ".join(details) + ")"
        text += ", {:d} left to you".format(len(left))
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

    def inSight(self, item):
        return inSight(self.viewerplus, item.bbox)

    def reviewing(self):
        """
        Whether the view is on the region being reviewed.
        """
        if self.viewerplus.image is None or self.isRunning():
            return False
        current = next((blob for blob in self.blobs() if blob.id == self.queue().current), None)
        return current is not None and self.inSight(current)

    def canReview(self):
        return not self.isRunning() and len(self.regionsToReview()) > 0

    def reviewNext(self):
        """
        Show the next outline that was left. Those passed over come back at the end. If the view has left the one
        being reviewed, it comes back to it.
        """
        if self.isRunning() or self.viewerplus.image is None:
            return
        blob = self.queue().advance(self.regionsToReview(), self.inSight, again=True)
        if blob is None:
            self.reviewed = None
            self.viewerplus.showWarning("There is nothing left to review")
            self.updatePanel()
            return
        self.keep()
        self.show(blob)

    def reviewBack(self):
        """
        Back to the region before, which may have been given a class. Returns False if there is none.
        """
        if self.isRunning() or self.viewerplus.image is None:
            return False
        queue = self.queue()
        blob = queue.back(queue.present(self.blobs()))
        if blob is None:
            return False
        self.keep()
        self.show(blob)
        return True

    def show(self, blob):

        self.reviewed = blob
        self.viewerplus.resetSelection()
        self.viewerplus.addToSelectedList(blob)
        self.viewerplus.showRegion(blob)
        self.updatePanel()

    def showReview(self):
        """
        The panel for the region being reviewed. Returns False if there is none any more.
        """
        blob = self.reviewed
        if not any(b is blob for b in self.blobs()):
            # its border may have been edited, which makes another of it
            blob = next((b for b in self.queue().present(self.blobs()) if b.id == blob.id), None)
            self.reviewed = blob
            if blob is None:
                return False

        choices = self.choices(blob)
        text = "<p><b>Region {:d}</b>, {:d} to review".format(blob.id, len(self.regionsToReview()))
        if blob.class_name not in UNKNOWN:
            text += "<br/>It is now {:s}".format(blob.class_name)
        for name, chance in choices:
            text += "<br/>{:s}{:s}".format(name, " {:.0f}%".format(100 * chance))
        text += "</p><p>Choose one, or any other from the labels. V: next, SHIFT + V: back.</p>"

        actions = [(class_code(name), lambda n=name: self.choose(n)) for name, _ in choices]
        actions.append(("Next (V)", self.reviewNext))
        if self.queue().current is not None:
            actions.append(("Previous", self.reviewBack))
        actions.append(("Stop", self.stopReview))
        actions.append(("Move", self.movePanel))
        self.viewerplus.showMessage(self.panelText(text, False), actions=actions)
        return True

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
        return choices

    def choose(self, name):

        blob = self.reviewed
        if blob is None:
            return
        self.viewerplus.setBlobClass(blob, name)
        self.viewerplus.saveUndo()
        self.forgetGiven(blob)
        self.reviewNext()

    def stopReview(self):

        self.reviewed = None
        self.viewerplus.resetSelection()
        self.updatePanel()
