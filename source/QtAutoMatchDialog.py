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

from PyQt5.QtCore import QSettings
from PyQt5.QtWidgets import (QButtonGroup, QDialog, QDialogButtonBox, QDoubleSpinBox, QHBoxLayout, QLabel, QRadioButton,
                             QVBoxLayout)

from source.TimepointLinks import NEAR_MM

GAP_SETTING = "automatch-gap-mm"


class QtAutoMatchDialog(QDialog):
    """
    How to match the regions of two maps automatically: keeping the matches there are, or starting over, and how far
    apart the outlines of a colony can be.
    """

    def __init__(self, parent, source_name, target_name, matched):
        super(QtAutoMatchDialog, self).__init__(parent)

        self.setWindowTitle("Automatic Matches")
        layout = QVBoxLayout()

        intro = QLabel("Match the regions of <b>{:s}</b> and <b>{:s}</b> by where they are: a region with those it "
                       "lies on, or else with the nearest one within the gap below.".format(source_name, target_name))
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.keep = QRadioButton("Match only the regions not matched yet ({:d} matches are kept)".format(matched))
        self.restart = QRadioButton("Start over: replace all the matches")
        group = QButtonGroup(self)
        group.addButton(self.keep)
        group.addButton(self.restart)
        if matched:
            self.keep.setChecked(True)
            layout.addWidget(self.keep)
            layout.addWidget(self.restart)
        else:
            self.restart.setChecked(True)

        gap_layout = QHBoxLayout()
        gap_layout.addWidget(QLabel("Gap allowed between the outlines of a colony:"))
        self.gap = QDoubleSpinBox()
        self.gap.setRange(0.0, 200.0)
        self.gap.setDecimals(0)
        self.gap.setSingleStep(5.0)
        self.gap.setSuffix(" mm")
        self.gap.setValue(QSettings("VCLAB", "TagLab").value(GAP_SETTING, defaultValue=NEAR_MM, type=float))
        gap_layout.addWidget(self.gap)
        gap_layout.addStretch()
        layout.addLayout(gap_layout)

        note = QLabel("Classes are not needed to agree: matches with different classes are flagged for review, with "
                      "uncertain matches, large new colonies and colonies not found.")
        note.setWordWrap(True)
        layout.addWidget(note)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Match")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.setLayout(layout)
        self.setMinimumWidth(460)

    def accept(self):
        QSettings("VCLAB", "TagLab").setValue(GAP_SETTING, self.gap.value())
        super(QtAutoMatchDialog, self).accept()

    def keeps(self):
        return self.keep.isChecked()

    def gapMM(self):
        return float(self.gap.value())
