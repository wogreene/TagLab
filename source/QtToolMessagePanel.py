# TagLab
# A semi-automatic segmentation tool
#
# Copyright(C) 2019
# Visual Computing Lab
# ISTI - Italian National Research Council
# All rights reserved.

from PyQt5.QtCore import Qt, QTimer, QSettings
from PyQt5.QtGui import QCursor
from PyQt5.QtWidgets import QWidget, QLabel, QHBoxLayout, QPushButton, QVBoxLayout, QSizePolicy, QToolButton

# the tools whose usage has been learned: it is shown folded, under the name of the tool, until asked for
LEARNED_SETTING = "tool-help-learned"


def learnedTools():
    value = QSettings("VCLAB", "TagLab").value(LEARNED_SETTING, defaultValue="", type=str)
    return set(key for key in value.split(",") if key)


def learnTool(key):
    learned = learnedTools()
    if key and key not in learned:
        learned.add(key)
        QSettings("VCLAB", "TagLab").setValue(LEARNED_SETTING, ",".join(sorted(learned)))


class QtToolMessagePanel(QWidget):
    """
    Integrated message panel for displaying tool instructions and status messages.
    Designed to be embedded in the QtImageViewerPlus layout.
    """

    # with buttons, it is at least this wide
    MINIMUM_WIDTH = 380

    def __init__(self, parent=None):
        super(QtToolMessagePanel, self).__init__(parent)

        # Widget styling
        self.setStyleSheet("background-color: rgba(40, 40, 40, 200); color: white; border-radius: 5px;")
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)

        # Position state - starts at bottom-left
        self.position = 'bottom-left'  # or 'top-left'
        self.margin = 10

        # Message label
        self.message_label = QLabel()
        self.message_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.message_label.setWordWrap(True)
        self.message_label.setTextFormat(Qt.RichText)
        # the panel draws the background, also behind the buttons
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.message_label.setStyleSheet("padding: 10px; background: transparent;")

        # the name of the tool, with a button that unfolds and folds its usage
        self.help_key = None
        self.help_text = ""
        self.help_open = False
        self.help_asked = False      # unfolded on request: it stays so until folded again
        self.header = QWidget()
        self.header.setStyleSheet("background: transparent;")
        self.header_label = QLabel()
        self.header_label.setTextFormat(Qt.RichText)
        self.header_label.setStyleSheet("background: transparent;")
        self.help_button = QToolButton()
        self.help_button.setText("?")
        self.help_button.setCheckable(True)
        self.help_button.setFocusPolicy(Qt.NoFocus)
        self.help_button.setCursor(Qt.PointingHandCursor)
        self.help_button.setFixedSize(20, 20)
        self.help_button.setStyleSheet("QToolButton { background-color: rgb(80, 80, 80); color: white; border: none; "
                                       "border-radius: 10px; font-weight: bold; }"
                                       "QToolButton:hover { background-color: rgb(110, 110, 110); }"
                                       "QToolButton:checked { background-color: rgb(0, 120, 60); }")
        self.help_button.clicked.connect(self.toggleHelp)
        header_layout = QHBoxLayout()
        header_layout.setContentsMargins(10, 6, 6, 6)
        header_layout.setSpacing(10)
        header_layout.addWidget(self.header_label)
        header_layout.addStretch()
        header_layout.addWidget(self.help_button)
        self.header.setLayout(header_layout)
        self.header.hide()

        # Buttons, if the tool has any
        self.buttons = []
        self.buttons_layout = self.createButtonsLayout()
        self.buttons_layout.setContentsMargins(10, 0, 10, 10)

        # Layout
        layout = QVBoxLayout()
        layout.addWidget(self.header)
        layout.addWidget(self.message_label)
        layout.addLayout(self.buttons_layout)
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)

        # Auto-hide timer
        self.auto_hide_timer = QTimer(self)
        self.auto_hide_timer.setSingleShot(True)
        self.auto_hide_timer.timeout.connect(self.clear)

        # Initially hidden
        self.hide()

    def setActions(self, actions):
        """
        Show a button for each of the actions, a list of (text, function to call).
        """
        actions = actions or []

        # the buttons are reused when they are the same, so that updating the text does not get in the way of a click
        if [button.text() for button in self.buttons] == [text for text, _ in actions]:
            for button, (_, function) in zip(self.buttons, actions):
                button.clicked.disconnect()
                button.clicked.connect(lambda checked=False, f=function: f())
            return

        for button in self.buttons:
            self.buttons_layout.removeWidget(button)
            button.hide()
            button.deleteLater()
        self.buttons = []

        for i, (text, function) in enumerate(actions):
            button = QPushButton(text)
            # the keys go on working as if it was not there
            button.setFocusPolicy(Qt.NoFocus)
            button.setCursor(Qt.PointingHandCursor)
            color = "rgb(0, 120, 60)" if i == 0 else "rgb(80, 80, 80)"
            hover = "rgb(0, 150, 75)" if i == 0 else "rgb(110, 110, 110)"
            button.setStyleSheet("QPushButton { background-color: " + color + "; color: white; border: none; "
                                 "border-radius: 4px; padding: 5px 14px; }"
                                 "QPushButton:hover { background-color: " + hover + "; }")
            button.clicked.connect(lambda checked=False, f=function: f())
            self.buttons_layout.insertWidget(i, button)
            button.show()    # at once, for the panel to make room for it
            self.buttons.append(button)

    def createButtonsLayout(self):
        layout = QHBoxLayout()
        layout.addStretch()
        return layout

    def showMessage(self, text, status='info', timeout=None, actions=None):
        """
        Display a message in the panel.
        
        Args:
            text: HTML-formatted message text
            status: Message type ('info', 'warning', 'error', 'progress') - for future styling
            timeout: Auto-hide after this many milliseconds (None = no auto-hide)
            actions: Buttons to show below the text, a list of (text, function to call)
        """
        if not text:
            self.clear()
            return

        self.endHelp()
        self.message_label.setText(text)
        self.message_label.show()
        self.setActions(actions)
        self.show()
        self.raise_()

        # Set up auto-hide if timeout specified
        if timeout is not None and timeout > 0:
            self.auto_hide_timer.start(timeout)
        else:
            self.auto_hide_timer.stop()

    def showHelp(self, key, title, text):
        """
        Show how to use a tool, under its name. Once the tool has been used it is folded, and the ? button unfolds it.
        """
        self.auto_hide_timer.stop()
        self.setActions(None)
        self.help_key, self.help_text = key, text
        self.help_open = key not in learnedTools()
        self.help_asked = False
        self.header_label.setText("<b>" + title + "</b>")
        self.header.show()
        self.showHelpText()
        self.show()
        self.raise_()

    def showHelpText(self):
        self.help_button.setChecked(self.help_open)
        self.help_button.setToolTip("Hide how to use this tool" if self.help_open else "How to use this tool")
        if self.help_open:
            self.message_label.setText(self.help_text)
            self.message_label.setStyleSheet("padding: 0px 10px 10px 10px; background: transparent;")
            self.message_label.show()
        else:
            self.message_label.clear()
            self.message_label.hide()

    def toggleHelp(self):
        if self.help_key is None:
            return
        self.help_open = not self.help_open
        self.help_asked = self.help_open
        self.showHelpText()
        self.updatePosition()

    def toolUsed(self, key):
        """
        The tool has done something: from now on its usage is folded, unless it was unfolded on request.
        """
        learnTool(key)
        if self.help_key == key and self.help_open and not self.help_asked:
            self.help_open = False
            self.showHelpText()
            self.updatePosition()

    def endHelp(self):
        if self.help_key is None:
            return
        self.help_key = None
        self.header.hide()
        self.message_label.setStyleSheet("padding: 10px; background: transparent;")

    def updateMessage(self, text):
        """
        Update the current message text without changing visibility.
        Useful for progress updates.
        """
        if text:
            self.message_label.setText(text)

    def clear(self):
        """
        Clear the message and hide the panel.
        """
        self.auto_hide_timer.stop()
        self.endHelp()
        self.message_label.clear()
        self.setActions(None)
        self.hide()

    def setStatus(self, status):
        """
        Change the visual style based on message type.
        
        Args:
            status: 'info', 'warning', 'error', or 'progress'
        """
        # Color coding for different message types
        colors = {
            'info': 'rgba(40, 40, 40, 200)',
            'warning': 'rgba(200, 150, 0, 200)',
            'error': 'rgba(180, 0, 0, 200)',
            'progress': 'rgba(0, 100, 180, 200)'
        }
        
        bg_color = colors.get(status, colors['info'])
        self.setStyleSheet(f"background-color: {bg_color}; color: white; border-radius: 5px;")

    def switchPosition(self):
        """Move the panel to the other corner."""
        self.position = 'bottom-left' if self.position == 'top-left' else 'top-left'
        self.updatePosition()

    def enterEvent(self, event):
        """Toggle panel position when mouse enters."""
        # with buttons it stays put, or they could not be pressed; the same for the ? button of the usage
        if not self.buttons and not self.overHelpButton():
            self.switchPosition()
        super(QtToolMessagePanel, self).enterEvent(event)

    def overHelpButton(self):
        if self.help_key is None:
            return False
        # folded, it is small enough to stay where it is
        if not self.help_open:
            return True
        return self.header.geometry().contains(self.mapFromGlobal(QCursor.pos()))

    def updatePosition(self):
        """Update panel position based on current state."""
        if not self.isVisible() or not self.parent():
            return
        
        viewport = self.parent().viewport()
        if not viewport:
            return
            
        max_width = viewport.width() - 2 * self.margin
        self.setMaximumWidth(max_width)
        # the text and the buttons may just have changed
        self.setMinimumWidth(min(self.MINIMUM_WIDTH, max_width) if self.buttons else 0)
        self.layout().invalidate()
        self.layout().activate()
        self.adjustSize()
        
        if self.position == 'top-left':
            self.move(self.margin, self.margin)
        else:  # bottom-left
            y_pos = viewport.height() - self.height() - self.margin
            self.move(self.margin, y_pos)
        
        self.raise_()
