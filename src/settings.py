"""Remember what was chosen on the Camera page (and the debug panel's fields)
between runs, in the "settings" entry of config.json."""

import choices
from config import load_config, save_config

# (combo, its "Custom..." box)
DROPDOWNS = (
    ("comboResolution", "customResolution"),
    ("comboFPS", "customFPS"),
    ("comboBitrate", "customBitrate"),
    ("comboBoxAspectRatio", "customRatio"),
)
CHECKBOXES = (
    "checkBoxCenterStage",
    "checkBoxMirror_yaxis",
    "checkBoxMirror_xaxis",
    "checkBoxKeepAwake",
)
TEXT_FIELDS = ("lineMediaDir", "lineOther", "lineLog")


class SettingsStore:
    def __init__(self, window, phone, config_path=None):
        """`phone` is the TabMain, which holds the camera choice until the
        phone's camera list has loaded. Restores the saved values, so create
        this once the widgets are wired."""
        self.window = window
        self.phone = phone
        self.config_path = config_path
        self._restore()
        self._watch()

    def _widget(self, name):
        return getattr(self.window, name)

    def _restore(self):
        saved = load_config(self.config_path).get("settings")
        if not isinstance(saved, dict):
            return
        for combo_name, box_name in DROPDOWNS:
            text = saved.get(combo_name)
            if not isinstance(text, str) or not text:
                continue
            combo, box = self._widget(combo_name), self._widget(box_name)
            index = combo.findText(choices.label(text))
            if index < 0:
                box.setText(text)
                index = combo.findText(choices.CUSTOM)
            combo.setCurrentIndex(index)
        for name in CHECKBOXES:
            if isinstance(saved.get(name), bool):
                self._widget(name).setChecked(saved[name])
        for name in TEXT_FIELDS:
            if isinstance(saved.get(name), str):
                self._widget(name).setText(saved[name])
        if isinstance(saved.get("camera"), str):
            self.phone.preferred_camera = saved["camera"]

    def _watch(self):
        for combo_name, box_name in DROPDOWNS:
            self._widget(combo_name).currentIndexChanged.connect(self.save)
            self._widget(box_name).editingFinished.connect(self.save)
        for name in CHECKBOXES:
            self._widget(name).toggled.connect(self.save)
        for name in TEXT_FIELDS:
            self._widget(name).editingFinished.connect(self.save)
        self.window.comboCamera.currentIndexChanged.connect(self._camera_picked)

    def _camera_picked(self, _index):
        camera = self.window.comboCamera.currentData()
        if camera is not None:
            self.phone.preferred_camera = camera
            self.save()

    def _chosen(self, combo_name, box_name):
        """The picked or typed value, or None to keep following the default."""
        combo = self._widget(combo_name)
        if combo.currentIndex() < 0:
            return None
        if combo.currentText() == choices.CUSTOM:
            return self._widget(box_name).text().strip() or None
        return combo.currentText().split(" (")[0]

    def save(self, *_):
        settings = {combo: self._chosen(combo, box) for combo, box in DROPDOWNS}
        settings.update({name: self._widget(name).isChecked() for name in CHECKBOXES})
        settings.update({name: self._widget(name).text() for name in TEXT_FIELDS})
        settings["camera"] = self.phone.preferred_camera
        try:
            config = load_config(self.config_path)
            config["settings"] = settings
            save_config(config, self.config_path)
        except OSError as e:
            print(f"Couldn't remember settings: {e}")
