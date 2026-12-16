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
Updates from within TagLab.

At startup the version published on GitHub (the TAGLAB_VERSION file of the repository update.py
updates from) is read in the background. If it is higher than the installed one, a dialog offers
the update: it runs update.py, shows what it prints, and offers to restart TagLab. Only the version
number counts: new commits without a new version number are not offered. Declining changes
nothing, and the prompt at startup can be turned off; Help > Check for Updates brings the dialog
back at any time.
"""

import os
import sys
import urllib.request

from PyQt5.QtCore import Qt, QProcess, QProcessEnvironment, QSettings, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QApplication, QCheckBox, QDialog, QHBoxLayout, QLabel, QPlainTextEdit, \
    QPushButton, QVBoxLayout

TAGLAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TAGLAB_DIR not in sys.path:
    sys.path.insert(0, TAGLAB_DIR)
import update as updater    # update.py, which does the work in the terminal as well

# QSettings key: True when the prompt at startup is not wanted
PROMPT_OFF_SETTING = "update-prompt-off"
# how long to wait for GitHub (s)
TIMEOUT = 10
# from the start, so that the window and any other question at startup come first (ms)
STARTUP_DELAY = 2500


def localVersion():
    """
    The version installed, as written in TAGLAB_VERSION.
    """
    version = updater.read_local_version()
    return version if version else "unknown"


def changelogUrl():
    return "https://github.com/" + updater.UPDATE_REPO + "/blob/" + updater.UPDATE_BRANCH + \
           "/CHANGELOG-perry-fork.md"


def isGitCheckout():
    """
    A folder kept with git is updated with git: copying the download over it would overwrite
    the changes made in it.
    """
    return os.path.exists(os.path.join(TAGLAB_DIR, ".git"))


def promptOff():
    value = QSettings("VCLAB", "TagLab").value(PROMPT_OFF_SETTING, False)
    return value in (True, "true", "True", 1, "1")


def setPromptOff(off):
    QSettings("VCLAB", "TagLab").setValue(PROMPT_OFF_SETTING, bool(off))


class VersionCheck(QThread):
    """
    Reads the version published on GitHub, without holding up the window.
    """

    # the version online ("" if it could not be read), and why not
    checked = pyqtSignal(str, str)

    def run(self):
        try:
            request = urllib.request.Request(updater.RAW_URL, headers={"User-Agent": "TagLab"})
            online = urllib.request.urlopen(request, timeout=TIMEOUT).read().decode("utf-8").strip()
            self.checked.emit(online, "")
        except Exception as e:
            self.checked.emit("", str(e))


class QtUpdater(QDialog):
    """
    What there is to update to, and the update itself.
    """

    def __init__(self, taglab, local, online, error="", parent=None):
        super(QtUpdater, self).__init__(parent)

        self.taglab = taglab
        self.local = local
        self.online = online
        self.process = None
        self.updated = False

        self.setWindowTitle("TagLab update")
        self.setMinimumWidth(560)

        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.RichText)
        self.label.setOpenExternalLinks(True)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(220)
        font = QFont("Courier")
        font.setStyleHint(QFont.Monospace)
        self.log.setFont(font)
        self.log.hide()

        self.checkbox_off = QCheckBox("Do not show again")
        self.checkbox_off.setToolTip("Do not look for a new version when TagLab starts.\n"
                                     "Help > Check for Updates... still does.")
        self.checkbox_off.setChecked(promptOff())
        self.checkbox_off.toggled.connect(setPromptOff)

        self.btn_update = QPushButton("Update now")
        self.btn_update.clicked.connect(self.startUpdate)
        self.btn_restart = QPushButton("Restart TagLab")
        self.btn_restart.clicked.connect(self.restart)
        self.btn_restart.hide()
        self.btn_close = QPushButton("Not now")
        self.btn_close.clicked.connect(self.reject)

        buttons = QHBoxLayout()
        buttons.addWidget(self.checkbox_off)
        buttons.addStretch()
        buttons.addWidget(self.btn_close)
        buttons.addWidget(self.btn_update)
        buttons.addWidget(self.btn_restart)

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.log)
        layout.addLayout(buttons)
        self.setLayout(layout)

        self.showState(error)

    def newer(self):
        return bool(self.online) and self.local != "unknown" and updater.is_newer(self.online, self.local)

    def showState(self, error=""):

        if not self.online:
            self.label.setText("<p>The version available could not be read from GitHub.</p>"
                               "<p>Check the connection to the internet and try again with "
                               "<i>Help &gt; Check for Updates...</i></p>"
                               + ("<p><small>" + error + "</small></p>" if error else ""))
            self.btn_update.hide()
            self.btn_close.setText("Close")
            return

        if not self.newer():
            self.label.setText("<p>TagLab <b>" + self.local + "</b> is the latest version.</p>")
            self.btn_update.hide()
            self.btn_close.setText("Close")
            return

        text = "<p><b>TagLab " + self.online + " is available.</b> You have " + self.local + \
               ". <a href=\"" + changelogUrl() + "\">What is new</a></p>"
        if isGitCheckout():
            text += "<p>This TagLab folder is kept with git, so it is not updated from here, which " \
                    "would overwrite the changes in it: pull the new version with git or GitHub " \
                    "Desktop instead.</p>"
            self.btn_update.setEnabled(False)
        else:
            text += "<p>Updating downloads it from GitHub and replaces the program files; your " \
                    "projects, maps, settings, dictionaries and networks are left alone. TagLab " \
                    "restarts afterwards, so save your work first.</p>" \
                    "<p>Not updating changes nothing.</p>"
        self.label.setText(text)

    # ------------------------------------------------------------------ the update

    def startUpdate(self):

        self.btn_update.setEnabled(False)
        self.btn_close.setEnabled(False)
        self.checkbox_off.setEnabled(False)
        self.log.show()
        self.log.clear()
        self.label.setText("<p><b>Updating to TagLab " + self.online + "...</b></p>"
                           "<p>This takes a minute or two. Keep TagLab open until it is done.</p>")

        self.process = QProcess(self)
        self.process.setWorkingDirectory(TAGLAB_DIR)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONUNBUFFERED", "1")
        self.process.setProcessEnvironment(environment)
        self.process.readyReadStandardOutput.connect(self.readOutput)
        self.process.finished.connect(self.updateFinished)
        self.process.errorOccurred.connect(self.updateFailedToStart)
        self.process.start(sys.executable, ["-u", os.path.join(TAGLAB_DIR, "update.py")])

    def readOutput(self):

        text = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        self.log.moveCursor(self.log.textCursor().End)
        self.log.insertPlainText(text)
        self.log.ensureCursorVisible()

    def updateFailedToStart(self, error):

        if error == QProcess.FailedToStart:
            self.log.appendPlainText("update.py could not be started.")
            self.updateFinished(-1, QProcess.CrashExit)

    def updateFinished(self, code, status=None):

        if self.process is None:
            return
        self.readOutput()
        self.process = None

        installed = localVersion()
        self.updated = installed != self.local and not updater.is_newer(self.local, installed)
        self.btn_close.setEnabled(True)
        self.checkbox_off.setEnabled(True)
        self.btn_update.hide()

        if self.updated:
            text = "<p><b>TagLab has been updated to " + installed + ".</b> " \
                   "Restart it to use the new version.</p>"
            if code != 0:
                text += "<p>Not everything went through: see the messages above. Running " \
                        "<i>Help &gt; Check for Updates...</i> again after the restart retries " \
                        "what is missing.</p>"
            self.label.setText(text)
            self.btn_restart.show()
            self.btn_restart.setDefault(True)
            self.btn_close.setText("Restart later")
        else:
            self.label.setText("<p><b>TagLab was not updated.</b> See the messages above; nothing "
                               "was changed, and this version keeps working. Try again later, or "
                               "run update.py from the TagLab folder.</p>")
            self.btn_close.setText("Close")

    def restart(self):
        """
        Close TagLab, which asks about unsaved work first, and start it again.
        """
        self.accept()
        window = self.taglab.window()
        if window.close():
            arguments = [os.path.abspath(sys.argv[0])] + sys.argv[1:]
            QProcess.startDetached(sys.executable, arguments, TAGLAB_DIR)
            QApplication.instance().quit()

    # ------------------------------------------------------------------ not to be closed while updating

    def reject(self):
        if self.process is None:
            super(QtUpdater, self).reject()

    def closeEvent(self, event):
        if self.process is not None:
            event.ignore()
        else:
            super(QtUpdater, self).closeEvent(event)


class UpdateChecker(object):
    """
    Looks for a new version at startup, and on request.
    """

    def __init__(self, taglab):
        self.taglab = taglab
        self.thread = None
        self.dialog = None
        self.on_request = False

    def checkAtStartup(self):
        if not promptOff():
            QTimer.singleShot(STARTUP_DELAY, lambda: self.check(False))

    def checkNow(self):
        """
        Help > Check for Updates...
        """
        self.check(True)

    def check(self, on_request):

        if self.dialog is not None and self.dialog.isVisible():
            self.dialog.raise_()
            self.dialog.activateWindow()
            return
        if self.thread is not None and self.thread.isRunning():
            self.on_request = self.on_request or on_request
            return

        self.on_request = on_request
        if on_request:
            QApplication.setOverrideCursor(Qt.WaitCursor)
        self.thread = VersionCheck()
        self.thread.checked.connect(self.checked)
        self.thread.start()

    def checked(self, online, error):

        if self.on_request:
            QApplication.restoreOverrideCursor()
        local = localVersion()

        # at startup, only a newer version is worth a word
        if not self.on_request and (not online or local == "unknown" or not updater.is_newer(online, local)):
            return
        if not self.on_request and promptOff():
            return
        self.show(local, online, error)

    def show(self, local, online, error):

        # not over another question, such as the one about a project to recover
        if not self.on_request and QApplication.activeModalWidget() is not None:
            QTimer.singleShot(2000, lambda: self.show(local, online, error))
            return

        self.dialog = QtUpdater(self.taglab, local, online, error, self.taglab)
        self.dialog.setWindowModality(Qt.ApplicationModal)
        self.dialog.show()
