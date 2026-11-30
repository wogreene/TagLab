import math
import os.path

import cv2
import numpy as np

from PyQt5.QtCore import Qt, QPointF, QRectF, QFileInfo, QDir, pyqtSlot, pyqtSignal, QT_VERSION_STR
from PyQt5.QtGui import QImage, QPainter, QPainterPath, QPen, QImageReader, QMouseEvent, QTransform
from PyQt5.QtWidgets import QApplication, QGraphicsView, QGraphicsScene, QFileDialog, QGraphicsItem


# more pixels of an image than this are not worked on at once
MOST_PIXELS = 32 * 1000 * 1000


class QGraphicsBigImageItem(QGraphicsItem):
    """
    Graphics item that paints a QImage directly, without an intermediate QPixmap.

    QGraphicsPixmapItem would hold a second full-resolution copy of the map (4 bytes per pixel,
    i.e. ~14 GB on a 60000x60000 orthomosaic on top of the 14 GB of the QImage itself).
    Painting from the QImage keeps a single copy in memory. Only the exposed rectangle is
    blitted on each repaint, so the cost per frame depends on the viewport, not on the map size.
    """

    def __init__(self, parent=None):
        super(QGraphicsBigImageItem, self).__init__(parent)

        # without this flag Qt reports the whole bounding rect as exposed, which on a large map
        # would mean blitting billions of pixels per repaint
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption, True)

        self.image = QImage()

        # the colours are changed with this (1 x 256 x 4) as the image is drawn
        self.table = None

    def setTable(self, table):
        self.table = table

    def setImage(self, image):
        self.prepareGeometryChange()
        self.image = image if image is not None else QImage()
        self.update()

    def boundingRect(self):
        return QRectF(self.image.rect())

    def paint(self, painter, option, widget=None):
        if self.image.isNull():
            return

        exposed = option.exposedRect.intersected(QRectF(self.image.rect()))
        if exposed.isEmpty():
            return

        if self.table is None:
            painter.drawImage(exposed, self.image, exposed)
        else:
            self.paintAdjusted(painter, exposed)

    def paintAdjusted(self, painter, exposed):
        """
        Draw the image with its colours changed. Only what is to be seen is worked on: pixels of the image when they are
        shown large, and of the screen when they are shown small.
        """
        device = painter.device()
        ratio = device.devicePixelRatioF() if device is not None else 1.0
        transform = painter.worldTransform()

        # when a view is drawn elsewhere than on the screen all of the image is exposed
        if device is not None and transform.isInvertible():
            visible = transform.inverted()[0].mapRect(QRectF(0, 0, device.width(), device.height()))
            exposed = exposed.intersected(visible)
            if exposed.isEmpty():
                return

        if abs(transform.m11()) * ratio >= 0.75:
            # whole pixels of the image, or they would not be where they are without the adjustment
            place = exposed.toAlignedRect().adjusted(-1, -1, 1, 1).intersected(self.image.rect())
            if self.image.depth() == 32 and place.width() * place.height() <= MOST_PIXELS:
                part = self.image.copy(place)
                self.adjust(part)
                painter.drawImage(QRectF(place), part)
                return

        target = transform.mapRect(exposed)
        x0, y0 = math.floor(target.left() * ratio), math.floor(target.top() * ratio)
        x1, y1 = math.ceil(target.right() * ratio), math.ceil(target.bottom() * ratio)
        part = QImage(x1 - x0, y1 - y0, QImage.Format_ARGB32_Premultiplied)
        part.fill(0)

        p = QPainter(part)
        p.setRenderHints(painter.renderHints())
        p.setWorldTransform(transform * QTransform.fromScale(ratio, ratio) * QTransform.fromTranslate(-x0, -y0))
        p.drawImage(exposed, self.image, exposed)
        p.end()
        self.adjust(part)

        part.setDevicePixelRatio(ratio)
        painter.save()
        painter.resetTransform()
        painter.drawImage(QPointF(x0 / ratio, y0 / ratio), part)
        painter.restore()

    def adjust(self, part):
        """
        Change the colours of an image.
        """
        bits = part.bits()
        bits.setsize(part.sizeInBytes())
        pixels = np.frombuffer(bits, np.uint8).reshape(part.height(), part.width(), 4)
        adjusted = cv2.LUT(pixels, self.table)
        if self.table[0, 0, :3].any():
            # where there is no imagery it stays black
            cv2.copyTo(pixels, cv2.inRange(pixels, (0, 0, 0, 0), (0, 0, 0, 255)), adjusted)
        pixels[:] = adjusted


class QtImageViewer(QGraphicsView):
    """
    Basic PyQt image viewer with pan and zoom capabilities.
    The input image must be a QImage; it is painted directly, without being copied into a QPixmap.
    """

    viewUpdated = pyqtSignal(QRectF)                  # region visible in percentage
    viewHasChanged = pyqtSignal(float, float, float)  # posx, posy, posz

    mouseDown = pyqtSignal(QMouseEvent)
    mouseMove = pyqtSignal(QMouseEvent)
    mouseUp = pyqtSignal(QMouseEvent)

    mouseOut = pyqtSignal()

    def __init__(self):
        QGraphicsView.__init__(self)

        self.setStyleSheet("background-color: rgb(40,40,40)")

        # MAIN SCENE
        self.scene = QGraphicsScene()
        self.setScene(self.scene)

        # local handle to the scene's current image.
        self.pixmapitem = QGraphicsBigImageItem()
        self.pixmapitem.setZValue(0)
        # Don't add to scene yet - will be added when the image is set in setImg()

        # overlay drawn on top of the map (see setOverlayImage)
        self.overlayitem = QGraphicsBigImageItem()
        self.overlayitem.setZValue(1)
        self.overlayitem.setVisible(False)

        # OVERLAY
        self.scene_overlay = QGraphicsScene()

        self.img_map = None

        # current image size
        self.imgwidth = 0
        self.imgheight = 0

        # Image aspect ratio mode.
        self.aspectRatioMode = Qt.KeepAspectRatio

        # Set scrollbar
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        self.verticalScrollBar().valueChanged.connect(self.viewChanged)
        self.horizontalScrollBar().valueChanged.connect(self.viewChanged)

        # Panning is enabled if and only if the image is greater than the viewport.
        self.panEnabled = True
        self.zoomEnabled = True

        # zoom is always active
        self.zoom_factor = 1.0
        self.ZOOM_FACTOR_MIN = 0.5
        self.ZOOM_FACTOR_MAX = 16.0

        self.px_to_mm = 1.0

        # transparency
        self.opacity = 1.0

        MIN_SIZE = 250
        self.thumb = None
        self.overlay_image = QImage(1, 1, QImage.Format_ARGB32)

        self.viewport().setMinimumWidth(MIN_SIZE)
        self.viewport().setMinimumHeight(MIN_SIZE)

        self.resetTransform()
        self.setMouseTracking(True)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)

    def setImg(self, img, zoomf=0.0, scene_size=None, sampling_img=None):
        """
        Set the scene's current image (input image must be a QImage)
        For calculating the zoom factor automatically set it to 0.0.

        scene_size is the (width, height) the image should occupy in scene coordinates, and
        defaults to the image's own size. A DEM stored at a coarser resolution than the ortho is
        drawn scaled up to fill the same scene rectangle, so scene coordinates always stay in
        ortho pixels and the annotations keep lining up whichever channel is being viewed.

        sampling_img is the image the tools read through img_map. Every tool crops img_map with
        scene coordinates, so img_map has to be at scene resolution; when the displayed channel
        is not (a coarser DEM), the caller supplies an image that is.
        """

        self.img_map = sampling_img if sampling_img is not None else img
        if type(img) is QImage:
            self.thumb = None
            self.imgwidth, self.imgheight = scene_size if scene_size else (img.width(), img.height())
            if self.imgheight:
                self.ZOOM_FACTOR_MIN = min(1.0 * self.width() / self.imgwidth, 1.0 * self.height() / self.imgheight)
        else:
            raise RuntimeError("Argument must be a QImage.")

        # Add the image item to scene if not already added
        if self.pixmapitem.scene() is None:
            self.scene.addItem(self.pixmapitem)
        if self.overlayitem.scene() is None:
            self.scene.addItem(self.overlayitem)

        self.pixmapitem.setImage(img)
        self.pixmapitem.setScale(self.imgwidth / img.width() if img.width() else 1.0)
        self.overlayitem.setVisible(False)

        if zoomf < 0.0000001:

            # calculate zoom factor

            # Set scene size to image size (!)
            self.setSceneRect(QRectF(0.0, 0.0, float(self.imgwidth), float(self.imgheight)))

            # calculate zoom factor
            pixels_of_border = 10
            zf1 = (self.viewport().width() - pixels_of_border) / self.imgwidth
            zf2 = (self.viewport().height() - pixels_of_border) / self.imgheight

            zf = min(zf1, zf2)
            self.zoom_factor = zf

        self.updateViewer()

    @pyqtSlot()
    def viewChanged(self):
        if not self.imgwidth:
            return
        rect = self.viewportToScenePercent()
        self.viewUpdated.emit(rect)
        posx = self.horizontalScrollBar().value() 
        posy = self.verticalScrollBar().value() 
        zoom = self.zoom_factor / self.px_to_mm
        self.viewHasChanged.emit(posx, posy, zoom)

    @pyqtSlot(float, float, float)
    def setViewParameters(self, posx, posy, zoomfactor):
        if not self.isVisible():
            return
        self.blockSignals(True)
        self.horizontalScrollBar().setValue(int(posx))
        self.verticalScrollBar().setValue(int(posy))
        self.zoom_factor = zoomfactor * self.px_to_mm
        self.updateViewer()
        self.blockSignals(False)

    def updateViewer(self):
        """ Show current zoom (if showing entire image, apply current aspect ratio mode).
        """
        self.resetTransform()
        self.scale(self.zoom_factor, self.zoom_factor)
        self.invalidateScene()

    def clear(self):
        self.pixmapitem.setImage(None)
        self.overlayitem.setImage(None)
        self.overlayitem.setVisible(False)
        self.img_map = None
        self.thumb = None

    def disableScrollBars(self):
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

    def enablePan(self):
        self.panEnabled = True

    def disablePan(self):
        self.panEnabled = False

    def enableZoom(self):
        self.zoomEnabled = True

    def disableZoom(self):
        self.zoomEnabled = False

    def viewportToScene(self):
        #check
        topleft = self.mapToScene(self.viewport().rect().topLeft())
        bottomright = self.mapToScene(self.viewport().rect().bottomRight())
        return QRectF(topleft, bottomright)

    def viewportToScenePercent(self):
        view = self.viewportToScene()
        view.setCoords(view.left()/self.imgwidth, view.top()/self.imgheight,
                    view.right()/self.imgwidth, view.bottom()/self.imgheight)
        return view

    def clampCoords(self, x, y):

        if self.img_map is not None:
            # clamp in scene coordinates, which are ortho pixels whatever channel is displayed
            xc = max(0, min(int(x), self.imgwidth))
            yc = max(0, min(int(y), self.imgheight))
        else:
            xc = 0
            yc = 0

        return (xc, yc)

    def setOpacity(self, opacity):
        self.opacity = opacity

    def setOverlayImage(self, image):
        self.overlay_image = image.convertToFormat(QImage.Format_ARGB32)
        self.drawOverlayImage()

    def drawOverlayImage(self):

        if self.overlay_image.width() <= 1:
            return

        # the overlay used to be composited into a copy of the whole map, which meant a
        # full-resolution copy per update; drawing it as an item on top is equivalent and free
        if self.overlayitem.scene() is None:
            self.scene.addItem(self.overlayitem)

        self.overlayitem.setImage(self.overlay_image)
        self.overlayitem.setOpacity(self.opacity)
        self.overlayitem.setVisible(True)

    def clipScenePos(self, scenePosition):
        posx = scenePosition.x()
        posy = scenePosition.y()
        if posx < 0:
            posx = 0
        if posy < 0:
            posy = 0
        if posx > self.imgwidth:
            posx = self.imgwidth
        if posy > self.imgheight:
            posy = self.imgheight

        return [round(posx), round(posy)]

    def resizeEvent(self, event):
        """ Maintain current zoom on resize.
        """
        if self.imgheight:
            self.ZOOM_FACTOR_MIN = min(1.0 * self.width() / self.imgwidth, 1.0 * self.height() / self.imgheight)
        self.updateViewer()

    @pyqtSlot(float, float)
    def center(self, x, y):
        if self.img_map is None:
            return
        zf = self.zoom_factor

        # NOTE: self.img_map is None if image is not loaded
        # this will cause an exception when calling center() method as the object has no width/height
        if self.img_map is None:
            # We do not have access to the logging object.
            print("Warning: Image not loaded. Cannot center image.")
            return
        
        xmap = float(self.imgwidth) * x
        ymap = float(self.imgheight) * y

        view = self.viewportToScene()
        (w, h) = (view.width(), view.height())

        posx = max(0, xmap - w / 2)
        posy = max(0, ymap - h / 2)

        posx = min(posx, self.imgwidth - w / 2)
        posy = min(posy, self.imgheight - h / 2)

        self.horizontalScrollBar().setValue(int(posx * zf))
        self.verticalScrollBar().setValue(int(posy * zf))

    def mouseMoveEvent(self, event):
        self.mouseMove.emit(event)
        QGraphicsView.mouseMoveEvent(self, event)

    def mousePressEvent(self, event):
        """
        Begin panning (if enable)
        """
        if event.button() == Qt.LeftButton:
            if self.panEnabled:
                self.setDragMode(QGraphicsView.ScrollHandDrag)

        self.mouseDown.emit(event)
        QGraphicsView.mousePressEvent(self, event)

    def mouseReleaseEvent(self, event):
        """
        Stop mouse pan.
        """
        self.mouseUp.emit(event)
        QGraphicsView.mouseReleaseEvent(self, event)
        if event.button() == Qt.LeftButton:
            self.setDragMode(QGraphicsView.NoDrag)

    def leaveEvent(self, event) -> None:
        self.mouseOut.emit()

    def wheelEvent(self, event):
        """
        Zoom in/zoom out.
        """
        if self.zoomEnabled:

            view_pos = event.pos()
            scene_pos = self.mapToScene(view_pos)
            self.centerOn(scene_pos)

            pt = event.angleDelta()

            self.zoom_factor = self.zoom_factor*pow(pow(2, 1/2), pt.y()/100)
            if self.zoom_factor < self.ZOOM_FACTOR_MIN * 0.5:
                self.zoom_factor = self.ZOOM_FACTOR_MIN * 0.5
            if self.zoom_factor > self.ZOOM_FACTOR_MAX:
                self.zoom_factor = self.ZOOM_FACTOR_MAX

            self.resetTransform()
            self.scale(self.zoom_factor, self.zoom_factor)

            delta = self.mapToScene(view_pos) - self.mapToScene(self.viewport().rect().center())
            self.centerOn(scene_pos - delta)

            self.invalidateScene()

    def paintEvent(self, event):

        # render the main scene (self.scene)
        super(QtImageViewer, self).paintEvent(event)

        # render the overlay
        p = QPainter(self.viewport())
        p.setRenderHints(self.renderHints())
        self.scene_overlay.render(p, QRectF(self.viewport().rect()))

