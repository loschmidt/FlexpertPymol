from pymol import cmd
from pymol.plugins import addmenuitemqt
from pymol.Qt import QtWidgets, QtCore
import os

from .prediction_async import PredictionWorker
from .installation import check_installation, check_and_install
from .predictions import PLUGIN_DIR, flexpert_script, cache_path, weights_path, MODALITIES, normalize_modality


def __init_plugin__(app=None):

    is_installed, missing = check_installation()

    if not is_installed:
        print(f"⚠ Flexpert plugin not fully installed. Missing: {', '.join(missing)}")
        print("Run 'flexpert_install' to complete installation")

    addmenuitemqt('Flexpert Prediction', flexpert_predict_gui)
    addmenuitemqt('Install/Update Flexpert', check_and_install)

    cmd.extend("flexpert_predict", flexpert_predict)
    cmd.extend("flexpert_info", get_plugin_info)
    cmd.extend("flexpert_check_install", check_and_install)

PALETTES = [
    'blue_white_red', 'red_white_blue', 'rainbow', 'rainbow_rev',
    'blue_red', 'red_blue', 'green_yellow_red', 'red_yellow_green',
    'blue_white_yellow', 'yellow_white_blue', 'green_white_magenta', 'magenta_white_green',
]


def palette_error(palette):
    """Return an error message if cmd.spectrum would reject the palette, else None.
    Mirrors spectrum's lookup: a built-in palette name (or abbreviation), otherwise
    at least two colour names, separated by spaces or underscores."""
    if not palette:
        return "Colour palette is empty."
    try:
        if cmd.palette_sc.shortcut.get(palette):
            return None
        from pymol import viewing
        colors = palette if ' ' in palette else (
            getattr(viewing, 'palette_colors_dict', {}).get(palette) or palette.replace('_', ' '))
        names = colors.split()
        unknown = [c for c in names if cmd.get_color_tuple(c) is None]
    except Exception:
        return None  # cannot validate on this PyMOL version; spectrum will report problems
    if len(names) < 2:
        return f"Unknown colour palette '{palette}'."
    if unknown:
        return f"Unknown colour palette '{palette}' (unknown colour: {', '.join(unknown)})."
    return None


def ask_prediction_params():
    dialog = QtWidgets.QDialog()
    dialog.setWindowTitle('Prediction Tool')
    layout = QtWidgets.QFormLayout(dialog)

    selection_edit = QtWidgets.QLineEdit('all')
    layout.addRow(QtWidgets.QLabel('Enter part of protein to predict (standard pymol selection syntax can be used, e.g. chain A):'))
    layout.addRow('Selection:', selection_edit)

    modality_combo = QtWidgets.QComboBox()
    modality_combo.addItem('3D (structure-based prediction', '3D')
    modality_combo.addItem('SEQ (sequence-based prediction', 'SEQ')
    layout.addRow('Modality:', modality_combo)

    palette_combo = QtWidgets.QComboBox()
    palette_combo.setEditable(True)
    palette_combo.addItems(PALETTES)
    palette_combo.setToolTip('PyMOL spectrum palette, or at least two colour names, e.g. "blue white red"')
    layout.addRow('Colour palette:', palette_combo)

    buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
    def on_ok():
        error = palette_error(palette_combo.currentText().strip())
        if error:
            QtWidgets.QMessageBox.warning(dialog, 'Colour palette', error)
            return
        dialog.accept()

    buttons.accepted.connect(on_ok)
    buttons.rejected.connect(dialog.reject)
    layout.addRow(buttons)

    if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None, None, None
    return selection_edit.text().strip(), modality_combo.currentData(), palette_combo.currentText().strip()


def flexpert_predict_gui():
    selection, modality, palette = ask_prediction_params()
    if not selection:
        return

    progress_dialog = QtWidgets.QProgressDialog(f"Running {modality} prediction for {selection}...", None, 0, 0)
    progress_dialog.setWindowTitle("Flexpert Prediction")
    progress_dialog.setMinimumWidth(400)
    progress_dialog.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
    progress_dialog.show()

    worker = PredictionWorker(selection, palette, modality)

    def on_finished():
        progress_dialog.close()
        if worker.success:
            QtWidgets.QMessageBox.information(None, 'Success', 'Prediction coloring applied successfully!')
        else:
            QtWidgets.QMessageBox.critical(None, 'Error', f'Failed to apply prediction: {worker.error_msg}')

    worker.finished.connect(on_finished)
    worker.start()


def flexpert_predict(selection="all", color_palette="blue_white_red", modality="3D"):
    try:
        modality = normalize_modality(modality)
    except ValueError as e:
        print(f"Error: {e}")
        return
    error = palette_error(color_palette)
    if error:
        print(f"Error: {error}")
        return
    print(f"Starting {modality} prediction in background for: {selection}", flush=True)
    worker = PredictionWorker(selection, color_palette, modality)
    worker.start()
    if not hasattr(cmd, '_flexpert_workers'):
        cmd._flexpert_workers = []
    cmd._flexpert_workers.append(worker)


def get_plugin_info():
    print(f"=== Flexpert Plugin Info ===")
    print(f"Plugin directory: {PLUGIN_DIR}")
    print(f"Flexpert script: {flexpert_script}")
    print(f"Flexpert exists: {os.path.exists(flexpert_script)}")
    print(f"Cache directory: {cache_path}")
    print(f"Cache exists: {os.path.exists(cache_path)}")

    if os.path.exists(cache_path):
        cache_size = sum(os.path.getsize(os.path.join(dirpath, filename)) for dirpath, _, filenames in os.walk(cache_path) for filename in filenames)
        print(f"Cache size: {cache_size / (1024 ** 2):.2f} MB")

    is_installed, missing = check_installation()
    print(f"\nInstallation status: {'✓ Complete' if is_installed else '✗ Incomplete'}")
    if not is_installed:
        print(f"Missing: {', '.join(missing)}")

    if os.path.exists(cache_path):
        cache_size = sum(
            os.path.getsize(os.path.join(dirpath, filename))
            for dirpath, _, filenames in os.walk(cache_path)
            for filename in filenames
        )
        print(f"\nCache directory: {cache_path}")
        print(f"Cache size: {cache_size / (1024 ** 2):.2f} MB")

    if os.path.exists(weights_path):
        weights = ['flexpert_3d_weights.bin', 'flexpert_seq_weights.bin']
        print(f"\nModel weights:")
        for weight in weights:
            weight_path = os.path.join(weights_path, weight)
            if os.path.exists(weight_path):
                size = os.path.getsize(weight_path) / (1024 ** 2)
                print(f"  ✓ {weight} ({size:.1f} MB)")
            else:
                print(f"  ✗ {weight} (missing)")

