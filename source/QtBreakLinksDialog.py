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

from PyQt5.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QLabel, QVBoxLayout


class QtBreakLinksDialog(QDialog):
    """
    Which links of some regions to break.
    """

    def __init__(self, parent, ids, links):
        super(QtBreakLinksDialog, self).__init__(parent)

        self.setWindowTitle("Break Links")
        self.links = links

        layout = QVBoxLayout()
        layout.addWidget(QLabel("Break these links of region {:s}:".format(", ".join(str(i) for i in ids))
                                if len(ids) == 1 else
                                "Break these links of regions {:s}:".format(", ".join(str(i) for i in ids))))
        self.checks = []
        for link in links:
            check = QCheckBox(link.text())
            check.setChecked(link.suggested)
            check.stateChanged.connect(self.updateButtons)
            self.checks.append(check)
            layout.addWidget(check)

        note = QLabel("Linked regions are one colony, and share a class. Those that join it to other regions of this "
                      "map are ticked.")
        note.setWordWrap(True)
        layout.addWidget(note)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Break")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.setLayout(layout)

    def updateButtons(self, _=None):
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(len(self.chosen()) > 0)

    def chosen(self):
        return [link for link, check in zip(self.links, self.checks) if check.isChecked()]
