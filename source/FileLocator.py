# TagLab
# A semi-automatic segmentation tool
#
# Copyright(C) 2020
# Visual Computing Lab
# ISTI - Italian National Research Council
# All rights reserved.

# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.See the
# GNU General Public License (http://www.gnu.org/licenses/gpl.txt)
# for more details.

"""
Finding the files of a project's maps when they are not where the project says.

A project stores the path of each map file relative to the TagLab folder (or absolute, for a file
on another drive on Windows), so moving the project, its maps or TagLab itself breaks the paths. The
format is TagLab's and is left as it is; instead, when a file is not where the path says, it is
looked for:

- beside the project file, and in the folders above it, under the end of its old path: a project
  and its maps copied together to another disk or computer are found whatever the folders above
  them are called;
- in the same way around every folder where a file of the project has been found or shown by hand.

What is still missing is asked for, one file at a time, saying which map and which file it is, and
starting from the folder of the project; once one is shown, the others are looked for around it.
"""

import os
import re

from PyQt5.QtCore import QDir
from PyQt5.QtWidgets import QFileDialog, QMessageBox

# how many folders above the project file are searched
LEVELS_UP = 3

KINDS = {"RGB": "image", "DEM": "DEM", "GEOREF": "georeferencing file"}


def parts(path):
    """
    The folders and the name of a path, from any system: no drive letter, no "..".
    """
    pieces = [p for p in re.split(r"[\\/]+", path) if p not in ("", ".", "..")]
    return [p for p in pieces if not re.match(r"^[A-Za-z]:$", p)]


def absolute(stored, taglab_dir):
    """
    Where a stored path points, on this computer.
    """
    if os.path.isabs(stored) or re.match(r"^[A-Za-z]:[\\/]", stored):
        return os.path.normpath(stored)
    return os.path.normpath(os.path.join(taglab_dir, stored))


def ancestors(folder, levels):
    out = []
    folder = os.path.abspath(folder)
    for _ in range(levels + 1):
        out.append(folder)
        parent = os.path.dirname(folder)
        if parent == folder:
            break
        folder = parent
    return out


class Wanted(object):
    """
    A file of the project, and where it has been found.
    """

    def __init__(self, stored, kind, image, number, count):
        self.stored = stored        # the path in the project
        self.kind = kind            # RGB, DEM, GEOREF
        self.image = image
        self.number = number        # of the map, from 1
        self.count = count          # maps in the project
        self.found = None           # absolute path, once found

    def name(self):
        pieces = parts(self.stored)
        return pieces[-1] if pieces else self.stored

    def mapName(self):
        text = "Map " + str(self.number) + " of " + str(self.count)
        name = self.image.name if self.image.name else self.image.id
        if name:
            text += ", " + str(name)
        date = getattr(self.image, "acquisition_date", "")
        if date and str(date) not in str(name):
            text += " (" + str(date) + ")"
        return text


class FileLocator(object):

    def __init__(self, taglab_dir, project_file):
        self.taglab_dir = os.path.abspath(taglab_dir)
        self.project_dir = os.path.dirname(absolute(project_file, taglab_dir)) if project_file else self.taglab_dir
        self.hints = [self.project_dir]     # the folders searched around, most likely first
        self.changed = False                # a path of the project has been changed

    def roots(self):
        out = []
        for hint in self.hints:
            # the project file's folder is searched further up than a folder shown by hand
            for folder in ancestors(hint, LEVELS_UP if hint == self.project_dir else 2):
                if folder not in out:
                    out.append(folder)
        return out

    def search(self, stored):
        """
        The file a stored path is now, or None.
        """
        where = absolute(stored, self.taglab_dir)
        if os.path.isfile(where):
            return where
        pieces = parts(stored)
        if not pieces:
            return None
        for root in self.roots():
            for k in range(len(pieces)):        # the longest end of the old path first
                candidate = os.path.join(root, *pieces[k:])
                if os.path.isfile(candidate):
                    return candidate
        return None

    def storable(self, path):
        """
        A found file as the project stores it: relative to the TagLab folder.
        """
        return QDir(self.taglab_dir).relativeFilePath(path)

    # ------------------------------------------------------------------ the project

    def wanted(self, images):
        out = {}
        count = len(images)
        for number, image in enumerate(images, 1):
            for channel in image.channels:
                if channel.filename and len(channel.filename) > 4 and channel.filename not in out:
                    out[channel.filename] = Wanted(channel.filename, channel.type, image, number, count)
            georef = image.georef_filename
            if georef and georef not in out:
                out[georef] = Wanted(georef, "GEOREF", image, number, count)
        return list(out.values())

    def locate(self, images, ask=True, parent=None):
        """
        Make the paths of the maps point at their files, asking for those that cannot be found if ask is True.
        Returns the files still missing.
        """
        wanted = self.wanted(images)
        self.searchAll(wanted)

        skip_all = False
        for w in wanted:
            if w.found is not None or not ask or skip_all:
                continue
            missing = [x for x in wanted if x.found is None]
            answer = self.askFor(w, len(missing), parent)
            if answer == "skip all":
                skip_all = True
            elif answer is not None:
                w.found = answer
                folder = os.path.dirname(answer)
                if folder in self.hints:
                    self.hints.remove(folder)
                self.hints.insert(0, folder)
                # what is beside it, or under the same folders, is found without asking
                self.searchAll(wanted)

        self.apply(images, wanted)
        return [w for w in wanted if w.found is None]

    def searchAll(self, wanted):
        for w in wanted:
            if w.found is None:
                w.found = self.search(w.stored)
                if w.found is not None:
                    folder = os.path.dirname(w.found)
                    if folder not in self.hints:
                        self.hints.append(folder)

    def apply(self, images, wanted):
        # a file where its path says keeps the path as it is
        new = {w.stored: self.storable(w.found) for w in wanted
               if w.found is not None and w.found != absolute(w.stored, self.taglab_dir)}
        for image in images:
            for channel in image.channels:
                if channel.filename in new and new[channel.filename] != channel.filename:
                    channel.filename = new[channel.filename]
                    self.changed = True
            if image.georef_filename in new and new[image.georef_filename] != image.georef_filename:
                image.georef_filename = new[image.georef_filename]
                self.changed = True

    # ------------------------------------------------------------------ asking

    def askFor(self, w, missing, parent):
        """
        The file chosen for a missing one, None to leave it, or "skip all".
        """
        # said in a message first: the title of a file dialog is not shown on macOS
        box = QMessageBox(parent)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Map file not found")
        box.setText("<b>" + w.mapName() + "</b>: its " + KINDS.get(w.kind, "file") +
                    " was not found.<br/><br/>File: <b>" + w.name() + "</b>")
        info = "It was last at:\n" + os.path.dirname(absolute(w.stored, self.taglab_dir)) + "\n\n" \
               "Show where it is now: the other files of the project in the same folder are then found too."
        if missing > 1:
            info += "\n\n" + str(missing) + " files of this project are missing."
        box.setInformativeText(info)
        locate = box.addButton("Locate " + w.name() + "...", QMessageBox.AcceptRole)
        skip = box.addButton("Skip", QMessageBox.RejectRole)
        skip_all = box.addButton("Skip all", QMessageBox.DestructiveRole) if missing > 1 else None
        box.setDefaultButton(locate)
        box.exec()

        clicked = box.clickedButton()
        if skip_all is not None and clicked is skip_all:
            return "skip all"
        if clicked is not locate:
            return None

        extension = os.path.splitext(w.name())[1].lower()
        filters = [w.name() + " (" + w.name() + ")"]
        if w.kind == "DEM" or extension in (".tif", ".tiff"):
            filters.append("GeoTIFF (*.tif *.tiff)")
        filters.append("Images (*.png *.jpg *.jpeg *.tif *.tiff)")
        filters.append("All files (*)")
        start = self.hints[0] if os.path.isdir(self.hints[0]) else self.project_dir
        filename, _ = QFileDialog.getOpenFileName(parent, w.mapName() + ": find " + w.name(), start,
                                                  ";;".join(filters), filters[0])
        if not filename:
            return None
        return os.path.abspath(filename)
