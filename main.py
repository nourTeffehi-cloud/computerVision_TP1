# main.py
import sys, os
from PyQt5 import QtWidgets, QtCore
from PyQt5.QtWidgets import QFileDialog, QMessageBox
from PyQt5.QtGui import QPixmap, QImage
import cv2
import matplotlib
matplotlib.use('Agg')  # on génère des PNG en mémoire / disque, pas d'UI bloquante
import matplotlib.pyplot as plt
import numpy as np
from design import Ui_MainWindow
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

def _excepthook(exctype, value, tb):
    import traceback
    details = "".join(traceback.format_exception(exctype, value, tb))
    print("\n=== UNCAUGHT EXCEPTION ===\n", details)
    try:
        QtWidgets.QMessageBox.critical(None, "Exception non gérée", details)
    except Exception:
        pass
import sys as _sys
_sys.excepthook = _excepthook



class DesignWindow(QtWidgets.QMainWindow, Ui_MainWindow):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        # Contraste/Brillance → image gris
        self.DisplayGrayImg.clicked.connect(self.show_UpdatedImgGray)
        print("=== QLabel présents ===")
        for w in self.findChildren(QtWidgets.QLabel):
            print(" -", w.objectName())
        print("=== QPushButton présents ===")
        for w in self.findChildren(QtWidgets.QPushButton):
            print(" -", w.objectName())

        # ===== État applicatif =====
        self.cv_img_bgr = None
        self.cv_img_gray = None
        self.cv_img_gray_updated = None  # version gris après alpha/beta

        # ===== Connexions des boutons =====
        self.BrowseBtn.clicked.connect(self.get_image)



        # Canaux RVB
        self.DisplayRedChan.clicked.connect(self.showRedChannel)
        self.DisplayGreenChan.clicked.connect(self.showGreenChannel)
        self.DisplayBlueChan.clicked.connect(self.showBlueChannel)

        # Histogramme couleur
        self.DisplayColorHist.clicked.connect(self.show_HistColor)

        # Contraste/Brillance -> image gris
        self.DisplayGrayImg.clicked.connect(self.show_UpdatedImgGray)

        # Histogramme gris
        self.DisplayGrayHist.clicked.connect(self.show_HistGray)

        # (Optionnel) état initial des zones
        if hasattr(self, "DimensionsLabel"):
            self.DimensionsLabel.setText("—")


    def _convert_cv_qt(self, cv_img):
        """
        OpenCV (GRAY or BGR) -> QPixmap pour QLabel, compatible PyQt5.
        Gère le cas où cv_img.data est un memoryview (Windows/PyQt5) en convertissant en bytes.
        """
        if cv_img is None:
            return QPixmap()

        # --- GRIS (1 canal) ---
        if len(cv_img.shape) == 2:
            h, w = cv_img.shape
            bytes_per_line = int(cv_img.strides[0])  # stride réel
            try:
                qimg = QImage(cv_img.data, w, h, bytes_per_line, QImage.Format_Grayscale8)
            except TypeError:
                # Fallback si .data est un memoryview
                qimg = QImage(cv_img.tobytes(), w, h, bytes_per_line, QImage.Format_Grayscale8)
            return QPixmap.fromImage(qimg.copy())  # copy() pour détacher du buffer NumPy

        # --- Couleur BGR (3 canaux) ---
        if cv_img.shape[2] == 3:
            h, w, ch = cv_img.shape
            bytes_per_line = int(cv_img.strides[0])
            try:
                qimg = QImage(cv_img.data, w, h, bytes_per_line, QImage.Format_BGR888)
            except TypeError:
                qimg = QImage(cv_img.tobytes(), w, h, bytes_per_line, QImage.Format_BGR888)
            return QPixmap.fromImage(qimg.copy())

        # --- 4 canaux (rare) ---
        if cv_img.shape[2] == 4:
            h, w, ch = cv_img.shape
            bytes_per_line = int(cv_img.strides[0])
            try:
                qimg = QImage(cv_img.data, w, h, bytes_per_line, QImage.Format_RGBA8888)
            except TypeError:
                qimg = QImage(cv_img.tobytes(), w, h, bytes_per_line, QImage.Format_RGBA8888)
            return QPixmap.fromImage(qimg.copy())

        return QPixmap()

    def _display_pixmap_in_label(self, label, pm: QPixmap):
        """Ajuste le QPixmap à la taille du QLabel en gardant le ratio."""
        if not isinstance(label, QtWidgets.QLabel) or pm.isNull():
            return
        target = label.size()
        scaled = pm.scaled(target, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        label.setPixmap(scaled)

    def makeFigure(self, target_widget, draw_fn, *, dpi=140):

        if not isinstance(target_widget, QtWidgets.QWidget):
            QMessageBox.warning(self, "Widget invalide",
                                "Le conteneur cible n'est pas un QWidget Qt.")
            return

        # 1) Créer figure + axes
        fig = Figure(figsize=(6, 4), dpi=dpi, tight_layout=True)
        ax = fig.add_subplot(111)

        # 2) Laisser l'appelant dessiner (histogramme, etc.)
        draw_fn(ax)

        # 3) Créer le canvas Qt et le poser dans le widget cible
        canvas = FigureCanvas(fig)

        # S’il y a déjà un layout/canvas, on nettoie
        layout = target_widget.layout()
        if layout is None:
            layout = QtWidgets.QVBoxLayout(target_widget)
            layout.setContentsMargins(0, 0, 0, 0)
        else:
            while layout.count():
                item = layout.takeAt(0)
                w = item.widget()
                if w:
                    w.setParent(None)

        layout.addWidget(canvas)

    def _show_dims(self, img):
        """Affiche (H, W, C) dans DimensionsLabel."""
        if img is None:
            return
        if len(img.shape) == 2:
            h, w = img.shape
            c = 1
        else:
            h, w, c = img.shape
        if hasattr(self, "DimensionsLabel"):
            self.DimensionsLabel.setText(f"Hauteur: {h}\nLargeur: {w}\nNombre de canaux: {c}")

    def _get_numeric_input(self, widget, default_value=0.0, to_float=True):

        try:
            from PyQt5.QtWidgets import QLineEdit, QTextEdit, QSpinBox, QDoubleSpinBox
            if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                v = widget.value()
                return float(v) if to_float else int(v)
            if isinstance(widget, QLineEdit):
                s = widget.text().strip().replace(",", ".")
                return float(s) if to_float else int(float(s))
            if isinstance(widget, QTextEdit):
                s = widget.toPlainText().strip().replace(",", ".")
                return float(s) if to_float else int(float(s))
        except Exception:
            pass
        return default_value

    def _get_alpha(self):
        # Contraste (alpha) — défaut 1.0
        widget = getattr(self, "ContrastInput", None)
        return self._get_numeric_input(widget, default_value=1.0, to_float=True)

    def _get_beta(self):
        # Brillance (beta) — défaut 0.0
        widget = getattr(self, "BrightnessInput", None)
        return self._get_numeric_input(widget, default_value=0.0, to_float=True)

    # ---------------------------------------------------------------------
    # 1) Chargement de l'image (Bouton Parcourir)
    # ---------------------------------------------------------------------
    def get_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Choisir une image", "", "Images (*.jpg *.jpeg *.png)"
        )
        if not file_path:
            return

        # Lecture imposée par le TP: OpenCV -> BGR
        self.cv_img_bgr = cv2.imread(file_path)
        if self.cv_img_bgr is None:
            QMessageBox.warning(self, "Erreur", "Impossible de lire l'image.")
            return

        # Affichage Original
        pm = self._convert_cv_qt(self.cv_img_bgr)
        self._display_pixmap_in_label(self.OriginalImg, pm)

        # Dimensions
        self._show_dims(self.cv_img_bgr)

        # Prépare version GRAY standard
        self.cv_img_gray = cv2.cvtColor(self.cv_img_bgr, cv2.COLOR_BGR2GRAY)
        self.cv_img_gray_updated = None

        # Nettoie les anciennes vues/histos
        for name in ("RedChannel", "GreenChannel", "BlueChannel", "ColorHist", "GrayImg", "GrayHist"):
            lab = getattr(self, name, None)
            if isinstance(lab, QtWidgets.QLabel):
                lab.clear()

    def _ensure_loaded(self):
        if self.cv_img_bgr is None:
            QMessageBox.information(self, "Info", "Veuillez d'abord charger une image.")
            return False
        return True



    def showRedChannel(self):
        try:
            if getattr(self, "cv_img_bgr", None) is None:
                QMessageBox.information(self, "Info", "Veuillez d'abord charger une image.")
                return
            # Décomposer B,G,R (ordre OpenCV = BGR)
            b, g, r = cv2.split(self.cv_img_bgr)
            zeros = np.zeros_like(b)
            # Conserver uniquement ROUGE (met les autres canaux à 0)
            red_only_bgr = cv2.merge([zeros, zeros, r])  # [B=0, G=0, R=r]
            pm = self._convert_cv_qt(red_only_bgr)
            self._display_pixmap_in_label(self.RedChannel, pm)
        except Exception as e:
            QMessageBox.critical(self, "Exception", f"showRedChannel -> {e}")

    def showGreenChannel(self):
        try:
            if not self._ensure_loaded(): return
            b, g, r = cv2.split(self.cv_img_bgr)
            zeros = np.zeros_like(b)
            green_only_bgr = cv2.merge([zeros, g, zeros])  # [B=0, G=g, R=0]
            pm = self._convert_cv_qt(green_only_bgr)
            self._display_pixmap_in_label(self.GreenChannel, pm)
        except Exception as e:
            QMessageBox.critical(self, "Exception", f"showGreenChannel -> {e}")

    def showBlueChannel(self):
        try:
            if not self._ensure_loaded(): return
            b, g, r = cv2.split(self.cv_img_bgr)
            zeros = np.zeros_like(b)
            blue_only_bgr = cv2.merge([b, zeros, zeros])  # [B=b, G=0, R=0]
            pm = self._convert_cv_qt(blue_only_bgr)
            self._display_pixmap_in_label(self.BlueChannel, pm)
        except Exception as e:
            QMessageBox.critical(self, "Exception", f"showBlueChannel -> {e}")

    def show_HistColor(self):
        if not self._ensure_loaded():
            return

        out_path = "Color_Histogram.png"


        import matplotlib.pyplot as plt
        plt.rcParams.update({
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "lines.linewidth": 1.8,
        })

        fig, ax = plt.subplots()

        colors = ('b', 'g', 'r')  # B, G, R (OpenCV est BGR)
        for i, col in enumerate(colors):
            hist = cv2.calcHist([self.cv_img_bgr], [i], None, [256], [0, 256])
            ax.plot(hist, color=col)
        ax.set_xlim(0, 256)
        ax.set_title("Histogramme par canaux (BGR)")

        # 🔸 TAILLE = Taille réelle du QLabel ColorHist
        self._save_fig_to_label_size(fig, out_path, self.ColorHist, dpi=160)
        plt.close(fig)

        # Affichage dans le QLabel
        if os.path.exists(out_path):
            self._display_pixmap_in_label(self.ColorHist, QPixmap(out_path))


    def getContrast(self):
        """Conforme au TP : lit le niveau de contraste (alpha)."""
        return self._get_alpha()  # wrapper vers ton helper

    # --- 2.6.b getBrightness() ---
    def getBrightness(self):
        """Conforme au TP : lit le niveau de brillance (beta)."""
        return self._get_beta()  # wrapper vers ton helper

    def show_UpdatedImgGray(self):
        if not self._ensure_loaded():
            return

        alpha = self._get_alpha()  # contraste
        beta = self._get_beta()  # brillance

        if self.cv_img_gray is None:
            self.cv_img_gray = cv2.cvtColor(self.cv_img_bgr, cv2.COLOR_BGR2GRAY)

        # I' = alpha * I + beta (8 bits)
        self.cv_img_gray_updated = cv2.convertScaleAbs(self.cv_img_gray, alpha=alpha, beta=beta)

        # ✅ Affichage image ajustée
        pm = self._convert_cv_qt(self.cv_img_gray_updated)
        self._display_pixmap_in_label(self.GrayIMG, pm)

        # ✅ Mettre à jour l'histogramme "gris" correspondant

    def calc_HistGray(self):

        gray = self._gray_for_hist()
        if gray is None:
            return None, None
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        return hist, gray

    def show_HistGray(self):
        if not self._ensure_loaded():
            return

        gray = self._gray_for_hist()
        if gray is None:
            QMessageBox.information(self, "Info", "Aucune image en niveaux de gris.")
            return

        out_path = "Gray_Histogram.png"

        import matplotlib.pyplot as plt
        plt.rcParams.update({
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "lines.linewidth": 1.8,
        })

        fig, ax = plt.subplots()
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        ax.plot(hist, color='k')
        ax.set_xlim(0, 256)
        ax.set_title("Histogramme (niveaux de gris)")

        # 🔸 TAILLE = Taille réelle du QLabel GrayHist
        self._save_fig_to_label_size(fig, out_path, self.GrayHist, dpi=160)
        plt.close(fig)

        if os.path.exists(out_path):
            self._display_pixmap_in_label(self.GrayHist, QPixmap(out_path))


    def _save_fig_to_label_size(self, fig, out_path, target_label, dpi=160):

        if not isinstance(target_label, QtWidgets.QLabel):
            # Sauvegarde fallback si le label n'existe pas
            fig.set_size_inches(6, 4)  # taille par défaut
            fig.tight_layout(pad=0.2)
            fig.savefig(out_path, bbox_inches="tight", pad_inches=0.03, dpi=dpi)
            return

        # Taille réelle du label (pixels)
        lw = max(1, target_label.width())
        lh = max(1, target_label.height())

        # Facteur HiDPI (ex. écrans 125% / 150%)
        dpr = getattr(target_label.window().windowHandle(), "devicePixelRatio", lambda: 1.0)()
        # Convertir en pouces pour Matplotlib
        w_in = max(1.0, (lw * dpr) / dpi)
        h_in = max(1.0, (lh * dpr) / dpi)

        # Appliquer la taille à la figure
        fig.set_dpi(dpi)
        fig.set_size_inches(w_in, h_in, forward=True)

        # Marges serrées pour “remplir”
        fig.tight_layout(pad=0.15)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.12)

        # Sauvegarde
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.02)

    # ---------------------------------------------------------------------
    # 5) Histogramme niveaux de gris (version mise à jour si dispo)
    # ---------------------------------------------------------------------
    def _gray_for_hist(self):
        if self.cv_img_gray_updated is not None:
            return self.cv_img_gray_updated
        if self.cv_img_gray is not None:
            return self.cv_img_gray
        if self.cv_img_bgr is not None:
            return cv2.cvtColor(self.cv_img_bgr, cv2.COLOR_BGR2GRAY)
        return None


    # --- 2.1.b showDimensions() : affichage des dimensions (H, W, C) ---
    def showDimensions(self):
        """Conforme au TP : affiche dimensions de l'image dans 'DimensionsLabel'."""
        self._show_dims(self.cv_img_bgr)  # réutilise ton helper interne





if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    w = DesignWindow()
    w.setWindowTitle("TP1_New - Vision (PyQt5/OpenCV)")
    w.show()
    sys.exit(app.exec_())