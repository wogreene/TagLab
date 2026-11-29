# TagLab
# A semi-automatic segmentation tool
#
# Copyright(C) 2019
# Visual Computing Lab
# ISTI - Italian National Research Council
# All rights reserved.

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QWidget, QLabel, QHBoxLayout, QPushButton, QVBoxLayout, QSizePolicy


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

        # Buttons, if the tool has any
        self.buttons = []
        self.buttons_layout = self.createButtonsLayout()
        self.buttons_layout.setContentsMargins(10, 0, 10, 10)

        # Layout
        layout = QVBoxLayout()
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

        self.message_label.setText(text)
        self.setActions(actions)
        self.show()
        self.raise_()

        # Set up auto-hide if timeout specified
        if timeout is not None and timeout > 0:
            self.auto_hide_timer.start(timeout)
        else:
            self.auto_hide_timer.stop()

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
        # with buttons it stays put, or they could not be pressed
        if not self.buttons:
            self.switchPosition()
        super(QtToolMessagePanel, self).enterEvent(event)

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
