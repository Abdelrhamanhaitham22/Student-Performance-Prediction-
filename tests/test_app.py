import json
import shutil
import tempfile
import unittest
from pathlib import Path

import joblib
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


class PredictorTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.folder = Path(workspace.name)
        shutil.copy(ROOT / "app.py", self.folder)
        shutil.copytree(ROOT / "models", self.folder / "models")
        self.app = AppTest.from_file(str(self.folder / "app.py"), default_timeout=30).run()
        self.assertFalse(self.app.exception or self.app.error)

    def predict(self):
        self.app.button[0].click().run()
        self.assertFalse(self.app.exception or self.app.error)
        return self.app.success[0].value

    def test_reset_restores_inputs_and_removes_result(self):
        defaults = [field.value for field in [*self.app.number_input, *self.app.selectbox]]
        self.assertEqual(len(defaults), 19)
        self.app.number_input[0].set_value(5.0)
        category = self.app.selectbox[0]
        category.select(category.options[-1])
        self.predict()
        self.app.button[1].click().run()
        self.assertFalse(self.app.exception or self.app.success)
        self.assertEqual(defaults, [field.value for field in [*self.app.number_input, *self.app.selectbox]])

    def test_replacing_model_at_same_path_refreshes_score_and_hides_stale_shap(self):
        before = self.predict()
        self.assertTrue(any(h.value == "Why this prediction?" for h in self.app.subheader))
        path = self.folder / "models/final_model.joblib"
        replacement = joblib.load(path)
        replacement.regressor_.named_steps["model"].intercept_ += 3
        joblib.dump(replacement, path)
        after = self.predict()
        self.assertEqual(int(after.split()[-3]), int(before.split()[-3]) + 3)
        self.assertIn("unavailable", self.app.warning[0].value)
        self.assertFalse(any(h.value == "Why this prediction?" for h in self.app.subheader))

    def test_mismatched_metadata_blocks_prediction(self):
        path = self.folder / "models/final_model_info.json"
        info = json.loads(path.read_bytes())
        info["feature_columns"].pop()
        path.write_text(json.dumps(info), encoding="utf-8")
        self.app.run()
        self.assertIn("do not match", self.app.error[0].value)
        self.assertFalse(self.app.button)
