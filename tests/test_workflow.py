"""Small regression checks for packaged profiles and command-line defaults."""
import contextlib
import io
from pathlib import Path
import unittest

import numpy as np

from src.main import resolve_args
from src.utils import DATASETS, panel_path, profile, sha256


class ProfileTests(unittest.TestCase):
    def test_patient_splits_and_panels(self):
        sizes = {"pcw": (3, 19), "her2st": (8, 36), "stnet": (8, 68), "scc": (4, 12)}
        self.assertEqual(set(DATASETS), set(sizes))
        for name, (count, n_sections) in sizes.items():
            with self.subTest(dataset=name):
                cfg = profile(name)
                self.assertEqual(cfg["dataset"], name)
                self.assertEqual(sha256(panel_path(name)), cfg["panel_sha256"])
                self.assertEqual(len(set(cfg["genes"])), 250)
                self.assertEqual(len(cfg["genes"]), cfg["model"]["num_genes"])
                folds = cfg["folds"]
                self.assertEqual(len(folds), count)
                sections = [s for fold in folds for s in fold["heldout"]]
                self.assertEqual(len(sections), n_sections)
                self.assertEqual(len(set(sections)), n_sections)
                for i, fold in enumerate(folds):
                    self.assertEqual(i, fold["fold"])
                    self.assertEqual(set(fold["train"]), set(sections) - set(fold["heldout"]))
                    groups = cfg.get("section_groups")
                    if groups:
                        self.assertTrue({groups[s] for s in fold["train"]}.isdisjoint(
                            groups[s] for s in fold["heldout"]
                        ))
                # PCW retains the archived panel, including its original dtype.
                if name != "pcw":
                    self.assertEqual(np.load(panel_path(name), allow_pickle=False).tolist(), cfg["genes"])


class CommandTests(unittest.TestCase):
    common = ["--data-root", "dataset path", "--uni", "weights.bin"]

    def test_preprocessing_and_prediction_paths(self):
        for name in DATASETS:
            with self.subTest(dataset=name):
                opts = [*self.common, "--dataset", name, "--work-dir", "demo"]
                prepared = resolve_args(["preprocess", *opts])
                predicted = resolve_args(["predict", *opts, "--fold", "0", "--checkpoint", "best.ckpt"])
                self.assertEqual(predicted.inputs, prepared.inputs)
                self.assertEqual(predicted.graphs, prepared.graphs)
                self.assertEqual(predicted.output, Path("demo/replay/fold0"))

    def test_invalid_fold(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            resolve_args(["predict", *self.common, "--fold", "3", "--checkpoint", "best.ckpt"])
