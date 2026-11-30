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

from PyQt5.QtCore import QObject, QPoint, Qt, pyqtSignal
from PyQt5.QtWidgets import QComboBox, QFrame, QGraphicsView, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSlider, \
    QVBoxLayout

from source.Colours import AS_THEY_ARE, CURRENT_VIEW, WHOLE_MAP, ColourSettings, colourRange, keepSettings, \
    lookupTable, settingsOf, viewRect

MODES = ((AS_THEY_ARE, "As they are"), (WHOLE_MAP, "Fitted to the whole map"),
         (CURRENT_VIEW, "Fitted to the current view"))


class ColourController(QObject):
    """
    The colours of the map shown by a viewer.
    """

    def __init__(self, viewer):
        super(ColourController, self).__init__(viewer)

        self.viewer = viewer
        self.settings = ColourSettings()
        self.original = False        # the map is shown as it is, to compare
        self.range_of_map = None     # (key of the image, colours)
        self.last_rect = None
        self.update_mode = viewer.viewportUpdateMode()

        self.badge = QLabel("Colors adjusted", viewer)
        self.badge.setStyleSheet("background-color: rgba(40, 40, 40, 170); color: white; border-radius: 4px; "
                                 "padding: 2px 8px;")
        self.badge.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.badge.hide()

        viewer.activeImageChanged.connect(self.reload)

    # ------------------------------------------------------------------ settings

    def reload(self, image=None):
        """
        Take the settings of the map being shown.
        """
        self.settings = settingsOf(self.viewer.image)
        self.refresh()

    def change(self, settings):
        """
        Other settings for the map being shown. They are saved with the project.
        """
        if self.viewer.image is None:
            return
        self.settings = settings
        self.original = False
        keepSettings(self.viewer.image, settings)
        self.refresh()

    def showOriginal(self, original):
        """
        Show the map as it is, or with its colours adjusted.
        """
        self.original = original
        self.refresh()

    def imageClosing(self):

        self.settings = ColourSettings()
        self.original = False
        self.range_of_map = None
        self.viewer.pixmapitem.setTable(None)
        self.viewer.setViewportUpdateMode(self.update_mode)
        self.badge.hide()

    def isOn(self):
        """
        Whether the colours being shown are not those of the map.
        """
        viewer = self.viewer
        channel = getattr(viewer, "channel", None)
        return viewer.image is not None and viewer.img_map is not None and not self.original and \
            not self.settings.isNeutral() and channel is not None and channel.type == "RGB"

    # ------------------------------------------------------------------ drawing

    def refresh(self):

        viewer = self.viewer
        self.last_rect = None
        on = self.isOn()
        follows = on and self.settings.stretches() and self.settings.mode == CURRENT_VIEW

        # what was drawn with other colours cannot be moved along with the view
        mode = QGraphicsView.FullViewportUpdate if follows else self.update_mode
        if viewer.viewportUpdateMode() != mode:
            viewer.setViewportUpdateMode(mode)

        if not on:
            viewer.pixmapitem.setTable(None)
        elif not follows:
            viewer.pixmapitem.setTable(lookupTable(self.settings, self.colours()))

        self.badge.setVisible(on)
        self.placeBadge()
        viewer.viewport().update()

    def colours(self):
        """
        The range of the colours of the map.
        """
        if not self.settings.stretches():
            return None
        image = self.viewer.pixmapitem.image
        key = image.cacheKey()
        if self.range_of_map is None or self.range_of_map[0] != key:
            self.range_of_map = (key, colourRange(image))
        return self.range_of_map[1]

    def beforePaint(self):
        """
        The view is about to be drawn: fit the colours to it, if it has changed.
        """
        if self.viewer.viewportUpdateMode() != QGraphicsView.FullViewportUpdate or not self.isOn() or \
                self.settings.mode != CURRENT_VIEW:
            return
        view = self.viewer.mapToScene(self.viewer.viewport().rect()).boundingRect()
        rect = (view.x(), view.y(), view.width(), view.height())
        if rect == self.last_rect:
            return
        self.last_rect = rect
        image = self.viewer.pixmapitem.image
        colours = colourRange(image, viewRect(*rect, self.viewer.image.pixelSize()))
        if colours is None:
            colours = self.colours()
        self.viewer.pixmapitem.setTable(lookupTable(self.settings, colours))

    def placeBadge(self):

        if self.badge.isHidden():
            return
        self.badge.adjustSize()
        viewport = self.viewer.viewport()
        self.badge.move((viewport.width() - self.badge.width()) // 2, viewport.height() - self.badge.height() - 8)


class QtColourPanel(QFrame):
    """
    The settings of the colours of a map. They are applied at once.
    """

    changed = pyqtSignal(object)
    allRequested = pyqtSignal()

    def __init__(self, parent=None):
        super(QtColourPanel, self).__init__(parent, Qt.Popup)

        self.setStyleSheet("QFrame { background-color: rgb(60, 60, 65); } QLabel { color: white; }")
        self.setting = False

        self.combo = QComboBox()
        for key, text in MODES:
            self.combo.addItem(text, key)

        self.sliders, self.values = {}, {}
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        for row, (name, text, least) in enumerate((("strength", "Strength", 0), ("brightness", "Brightness", -100),
                                                   ("contrast", "Contrast", -100))):
            slider = QSlider(Qt.Horizontal)
            slider.setRange(least, 100)
            slider.setMinimumWidth(200)
            value = QLabel()
            value.setMinimumWidth(38)
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            grid.addWidget(QLabel(text), row, 0)
            grid.addWidget(slider, row, 1)
            grid.addWidget(value, row, 2)
            slider.valueChanged.connect(self.edited)
            self.sliders[name], self.values[name] = slider, value

        self.button_reset = QPushButton("Reset")
        self.button_all = QPushButton("Use on all maps")
        buttons = QHBoxLayout()
        buttons.addWidget(self.button_reset)
        buttons.addWidget(self.button_all)

        note = QLabel("Only what is shown changes: the map, and what the tools read, stay as they are. "
                      "Do not judge bleaching from adjusted colors. Press O to compare.")
        note.setWordWrap(True)

        layout = QVBoxLayout()
        layout.addWidget(self.combo)
        layout.addLayout(grid)
        layout.addLayout(buttons)
        layout.addWidget(note)
        self.setLayout(layout)

        self.combo.currentIndexChanged.connect(self.edited)
        self.button_reset.clicked.connect(self.reset)
        self.button_all.clicked.connect(self.allRequested)

    def show_(self, settings, several, below):
        """
        Show the panel under a widget.
        """
        self.load(settings)
        self.button_all.setVisible(several)
        self.adjustSize()
        self.move(below.mapToGlobal(QPoint(0, below.height() + 2)))
        self.show()

    def load(self, settings):

        self.setting = True
        self.combo.setCurrentIndex([key for key, _ in MODES].index(settings.mode))
        for name, slider in self.sliders.items():
            slider.setValue(getattr(settings, name))
        self.setting = False
        self.updateValues()

    def settings(self):
        return ColourSettings(self.combo.currentData(), **{name: s.value() for name, s in self.sliders.items()})

    def updateValues(self):

        for name, slider in self.sliders.items():
            self.values[name].setText(("{:d}%" if name == "strength" else "{:+d}").format(slider.value()))
        self.sliders["strength"].setEnabled(self.combo.currentData() != AS_THEY_ARE)

    def edited(self, _=None):

        self.updateValues()
        if not self.setting:
            self.changed.emit(self.settings())

    def reset(self):

        self.load(ColourSettings())
        self.changed.emit(self.settings())
