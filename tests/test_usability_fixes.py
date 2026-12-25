#!/usr/bin/env python3
"""CPU-only regression tests for the public usability fixes (no GPU/dataset needed)."""
import importlib.util
import os
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(REPO_ROOT, "scripts")
for p in (REPO_ROOT, SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

from irhgp.training.resume_utils import (final_training_state_path, find_latest_training_state,
                                        iter_at_step, read_state_iteration)
import luxdit_paths as lp


def _load_script(name):
    path = os.path.join(SCRIPTS, name)
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ResumeArithmeticTests(unittest.TestCase):
    def test_fresh_full(self):
        self.assertEqual(iter_at_step(1, 0, 0), 1)
        self.assertEqual(iter_at_step(20000, 0, 0), 20000)

    def test_resume_5000_10000_15000(self):
        for ck_iter in (5000, 10000, 15000):
            step0 = ck_iter
            step_offset = ck_iter
            first = iter_at_step(step_offset + 1, step0, step_offset)
            last = iter_at_step(20000, step0, step_offset)
            self.assertEqual(first, ck_iter + 1)
            self.assertEqual(last, 20000)

    def test_finetune_resume_offset(self):
        # finetune starts at start_iteration=12000: fresh it=12000+step_local; resume after 1000 finetune steps
        start_iter, total_steps, ck_step = 12000, 10000, 1000
        ck_iter = start_iter + ck_step
        self.assertEqual(iter_at_step(ck_step + 1, ck_iter, ck_step), ck_iter + 1)
        self.assertEqual(iter_at_step(total_steps, ck_iter, ck_step), start_iter + total_steps)


class CheckpointPathTests(unittest.TestCase):
    def test_actual_trainer_path(self):
        p = final_training_state_path("/tmp/model", 20000)
        self.assertEqual(p, os.path.join("/tmp/model", "point_cloud", "iteration_20000", "training_state.pt"))

    def test_find_latest_intermediate(self):
        with tempfile.TemporaryDirectory() as d:
            for it in (5000, 10000, 15000):
                p = final_training_state_path(d, it)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "w") as f: f.write("state%d" % it)
            self.assertEqual(find_latest_training_state(d, 20000), final_training_state_path(d, 15000))
            self.assertEqual(find_latest_training_state(d, 10000), final_training_state_path(d, 10000))
            self.assertEqual(find_latest_training_state(d), final_training_state_path(d, 15000))

    def test_legacy_root_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "training_state.pt"), "w") as f: f.write("legacy")
            self.assertEqual(find_latest_training_state(d), os.path.join(d, "training_state.pt"))

    def test_newer_only_checkpoint_excluded_by_max_iteration(self):
        with tempfile.TemporaryDirectory() as d:
            p = final_training_state_path(d, 15000)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as f: f.write("state15000")
            self.assertIsNone(find_latest_training_state(d, max_iteration=10000))
            self.assertIsNone(find_latest_training_state(d, max_iteration=14999))
            self.assertEqual(find_latest_training_state(d, max_iteration=15000), p)
            self.assertEqual(find_latest_training_state(d), p)

    def test_legacy_root_iteration_verified_against_max_iteration(self):
        try:
            import torch
        except Exception:
            self.skipTest("torch not available for synthetic legacy checkpoint")
        with tempfile.TemporaryDirectory() as d:
            legacy = os.path.join(d, "training_state.pt")
            torch.save({"iteration": 15000, "step": 15000}, legacy)
            self.assertEqual(read_state_iteration(legacy), 15000)
            self.assertIsNone(find_latest_training_state(d, max_iteration=10000))
            self.assertIsNone(find_latest_training_state(d, max_iteration=14999))
            self.assertEqual(find_latest_training_state(d, max_iteration=15000), legacy)
            self.assertEqual(find_latest_training_state(d), legacy)
            torch.save({"iteration": 9000, "step": 9000}, legacy)
            self.assertEqual(find_latest_training_state(d, max_iteration=10000), legacy)
            torch.save({"step": 9000}, legacy)
            self.assertIsNone(find_latest_training_state(d, max_iteration=10000))


class LuxDiTPathTests(unittest.TestCase):
    def _make_file(self, root, rel):
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f: f.write("x")
        return p

    def test_nested_layout_ok(self):
        with tempfile.TemporaryDirectory() as d:
            for f in ("LuxDiT/luxdit_image/config.json", "LuxDiT/luxdit_image/diffusion_pytorch_model.safetensors",
                      "LuxDiT/hdr_merge_mlp/config.json", "LuxDiT/hdr_merge_mlp/diffusion_pytorch_model.safetensors",
                      "CogVideoX-5b-I2V/vae/config.json", "CogVideoX-5b-I2V/vae/diffusion_pytorch_model.safetensors",
                      "CogVideoX-5b-I2V/scheduler/scheduler_config.json", "CogVideoX-5b-I2V/model_index.json"):
                self._make_file(d, f)
            lay = lp.resolve_luxdit_layout(d)
            self.assertEqual(lay["layout"], "nested")
            self.assertEqual(lay["missing"], [])
            self.assertTrue(lay["image_dir"].replace("\\", "/").endswith("LuxDiT/luxdit_image"))

    def test_flat_layout_detected(self):
        with tempfile.TemporaryDirectory() as d:
            for f in ("luxdit_image/config.json", "luxdit_image/diffusion_pytorch_model.safetensors",
                      "hdr_merge_mlp/config.json", "hdr_merge_mlp/diffusion_pytorch_model.safetensors",
                      "CogVideoX-5b-I2V/vae/config.json", "CogVideoX-5b-I2V/vae/diffusion_pytorch_model.safetensors",
                      "CogVideoX-5b-I2V/scheduler/scheduler_config.json", "CogVideoX-5b-I2V/model_index.json"):
                self._make_file(d, f)
            lay = lp.resolve_luxdit_layout(d)
            self.assertEqual(lay["layout"], "flat")
            self.assertEqual(lay["missing"], [])

    def test_missing_weight_files_reported(self):
        with tempfile.TemporaryDirectory() as d:
            lay = lp.resolve_luxdit_layout(d)
            self.assertGreaterEqual(len(lay["missing"]), 3)
            with self.assertRaises(lp.LuxDiTPathError):
                lp.resolve_all(repo=d, weights=d, python=None, repo_root=d, require=True, require_python=False)

    def test_download_required_list(self):
        mod = _load_script("download_prior_weights.py")
        self.assertIn("CogVideoX-5b-I2V/model_index.json", mod.REQ_FILES)
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(len(mod.missing_required(d)), len(mod.REQ_FILES))
            for rel in mod.REQ_FILES:
                self._make_file(d, rel)
            self.assertEqual(mod.missing_required(d), [])


class PriorDocsNoDoubleRotationTests(unittest.TestCase):
    def test_calibration_center_matches_hdr_merger_roll(self):
        import json
        with open(os.path.join(REPO_ROOT, "configs", "luxdit_basis_calibration.json")) as f:
            cal = json.load(f)
        self.assertEqual(cal["selected"]["center"], "+Z")
        self.assertEqual(cal["selected"]["signs"], [1, 1, 1])


if __name__ == "__main__":
    unittest.main()
