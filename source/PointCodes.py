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
The codes points are given in point-count mode: classes of their own, apart from the classes of regions in the
dictionary of the project. They are read from a tab-separated file of the installation, not kept in the project: a
point keeps its code as its class, which any TagLab can read.
"""

import os

from PyQt5.QtCore import QSettings
from PyQt5.QtGui import QColor

# the file chosen, if not the one that comes with TagLab
FILE_SETTING = "point-codes-file"
DEFAULT_FILE = os.path.join("dictionaries", "point_codes.tsv")

# keys that are not codes: they move between the points
RESERVED_KEYS = ("[", "]")

COLUMNS = ("code", "name", "group", "key", "color")


class Code(object):

    def __init__(self, code, name, group, key, color):
        self.code = code
        self.name = name
        self.group = group
        self.key = key          # one upper-case letter or digit, or "" if none
        self.color = color      # [r, g, b]


def read(path):
    """
    The codes of a file, and what was wrong with it (a list of messages).
    """
    codes, problems = [], []
    with open(path, "r", encoding="utf-8-sig") as f:
        lines = [line.rstrip("\r\n") for line in f]

    columns = None
    taken_keys = {}
    for number, line in enumerate(lines, 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        cells = [cell.strip() for cell in line.split("\t")]
        if columns is None:
            columns = [cell.lower() for cell in cells]
            if "code" not in columns:
                problems.append("The first line that is not a comment must name the columns, among them code.")
                return [], problems
            continue

        value = lambda name: cells[columns.index(name)] if name in columns and columns.index(name) < len(cells) else ""
        code = value("code")
        if not code:
            continue
        if any(c.code == code for c in codes):
            problems.append("Line {:d}: {:s} is there twice.".format(number, code))
            continue

        key = value("key").upper()
        if key and (len(key) != 1 or not key.isalnum()):
            problems.append("Line {:d}: the key of {:s} must be one letter or digit.".format(number, code))
            key = ""
        if key and key in taken_keys:
            problems.append("Line {:d}: {:s} has the key {:s} of {:s}.".format(number, code, key, taken_keys[key]))
            key = ""
        if key:
            taken_keys[key] = code

        color = QColor(value("color"))
        if not color.isValid():
            # spread around the hues, for codes without a colour
            color = QColor.fromHsv((len(codes) * 47) % 360, 160, 230)
        codes.append(Code(code, value("name") or code, value("group") or code, key, [color.red(), color.green(),
                                                                                        color.blue()]))
    return codes, problems


class PointCodes(object):
    """
    The codes in use.
    """

    codes = []
    by_code = {}
    path = None
    problems = []

    @classmethod
    def filename(cls, taglab_dir):
        chosen = QSettings("VCLAB", "TagLab").value(FILE_SETTING, "", type=str)
        if chosen and os.path.isfile(chosen):
            return chosen
        return os.path.join(taglab_dir, DEFAULT_FILE)

    @classmethod
    def load(cls, taglab_dir):
        """
        Read the codes of the file chosen. Returns whether there are any.
        """
        path = cls.filename(taglab_dir)
        try:
            codes, problems = read(path)
        except OSError as e:
            codes, problems = [], [str(e)]
        cls.codes = codes
        cls.by_code = {code.code: code for code in codes}
        cls.path = path
        cls.problems = problems
        return bool(codes)

    @classmethod
    def choose(cls, taglab_dir, path):
        """
        Use the codes of another file, or of the one that comes with TagLab if path is empty.
        """
        QSettings("VCLAB", "TagLab").setValue(FILE_SETTING, path or "")
        return cls.load(taglab_dir)

    @classmethod
    def get(cls, name):
        return cls.by_code.get(name)

    @classmethod
    def byKey(cls, key):
        return next((code for code in cls.codes if code.key and code.key == key), None)
