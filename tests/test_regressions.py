"""Regression tests for the audit findings on rinalmo_mcp."""

from __future__ import annotations

import json
import os
import re
import asyncio
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
SRC = ROOT / "src"
PYTHON = Path(sys.executable)
TEST_ROOT = Path("/data1024/macromnex/tmp/rinalmo_mcp/tests").resolve()
TEST_ROOT.mkdir(parents=True, exist_ok=True)
os.environ["RINALMO_ALLOWED_ROOTS"] = os.pathsep.join(
    ["/data1024/macromnex", "/data1030/macromnex", str(ROOT), str(TEST_ROOT)]
)
os.environ.setdefault("RINALMO_MODEL_CACHE_DIR", str(TEST_ROOT / "cache"))
os.environ["RINALMO_PYTHON"] = str(PYTHON)


def _env(*, mock: bool = True) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{SRC}:{SCRIPTS}"
    env["HOME"] = "/data1024/macromnex/runtime/rinalmo_mcp/home"
    env["RINALMO_ALLOWED_ROOTS"] = os.pathsep.join(
        ["/data1024/macromnex", "/data1030/macromnex", str(ROOT), str(TEST_ROOT)]
    )
    env["RINALMO_PYTHON"] = str(PYTHON)
    if mock:
        env["RINALMO_MOCK_SEED"] = "7"
    return env


class ModelContractTests(unittest.TestCase):
    def test_mock_and_real_cache_entries_do_not_collide(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib import model_utils

        model_utils._MODEL_CACHE.clear()
        mock_model, mock_alphabet = model_utils.get_rinalmo_model(
            device="cpu", use_mock=True
        )
        self.assertEqual(mock_model.embedding_dim, 1280)
        self.assertTrue(hasattr(mock_alphabet, "batch_tokenize"))

        class Real:
            embedding_dim = 1280

            def to(self, device):
                return self

            def eval(self):
                return self

        def fake_import():
            return (lambda model_name: (Real(), mock_alphabet)), object

        original = model_utils.lazy_import_rinalmo
        original_supports_flash = model_utils._supports_flash_attention
        model_utils.lazy_import_rinalmo = fake_import
        model_utils._supports_flash_attention = lambda device: True
        try:
            real_model, _ = model_utils.get_rinalmo_model(
                device="cpu", use_mock=False
            )
        finally:
            model_utils.lazy_import_rinalmo = original
            model_utils._supports_flash_attention = original_supports_flash
        self.assertIsNot(real_model, mock_model)
        self.assertIsInstance(real_model, Real)
        self.assertTrue(
            any("real" in "/".join(key).lower() for key in model_utils._MODEL_CACHE)
        )

    def test_mock_mode_defaults_to_cpu(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib import model_utils

        model_utils._MODEL_CACHE.clear()
        model, _ = model_utils.get_rinalmo_model(use_mock=True)
        self.assertEqual(model.device, "cpu")

    def test_real_model_cache_parent_is_created_under_allowed_root(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib import model_utils

        cache_home = TEST_ROOT / f"cache-home-{time.time_ns()}"
        cache_home.mkdir(parents=True)
        previous_home = os.environ.get("HOME")
        previous_cache = os.environ.pop("RINALMO_MODEL_CACHE_DIR", None)
        model_utils._MODEL_CACHE.clear()

        class Real:
            embedding_dim = 1280

            def to(self, device):
                return self

            def eval(self):
                return self

        def fake_import():
            return (lambda model_name: (Real(), object())), object

        previous_import = model_utils.lazy_import_rinalmo
        previous_supports_flash = model_utils._supports_flash_attention
        os.environ["HOME"] = str(cache_home)
        model_utils.lazy_import_rinalmo = fake_import
        model_utils._supports_flash_attention = lambda device: True
        try:
            model, _ = model_utils.get_rinalmo_model(device="cpu", use_mock=False)
            self.assertIsInstance(model, Real)
            self.assertTrue((cache_home / ".cache").is_dir())
        finally:
            model_utils.lazy_import_rinalmo = previous_import
            model_utils._supports_flash_attention = previous_supports_flash
            if previous_home is None:
                os.environ.pop("HOME", None)
            else:
                os.environ["HOME"] = previous_home
            if previous_cache is not None:
                os.environ["RINALMO_MODEL_CACHE_DIR"] = previous_cache
            model_utils._MODEL_CACHE.clear()

    def test_cpu_real_model_uses_standard_attention_loader(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib import model_utils

        class Real:
            def to(self, device):
                return self

            def eval(self):
                return self

        calls = {}

        def standard_loader(*, model_name, cache_dir, device):
            calls.update(model_name=model_name, cache_dir=cache_dir, device=device)
            return Real(), object()

        model_utils._MODEL_CACHE.clear()
        original_supports_flash = model_utils._supports_flash_attention
        original_standard_loader = model_utils._load_standard_attention_model
        original_lazy_import = model_utils.lazy_import_rinalmo
        model_utils._supports_flash_attention = lambda device: False
        model_utils._load_standard_attention_model = standard_loader
        model_utils.lazy_import_rinalmo = lambda: (_ for _ in ()).throw(
            AssertionError("flash loader must not be used")
        )
        try:
            model, _ = model_utils.get_rinalmo_model(
                model_name="giga-v1", device="cpu", use_mock=False
            )
        finally:
            model_utils._supports_flash_attention = original_supports_flash
            model_utils._load_standard_attention_model = original_standard_loader
            model_utils.lazy_import_rinalmo = original_lazy_import
            model_utils._MODEL_CACHE.clear()
        self.assertIsInstance(model, Real)
        self.assertEqual(calls["model_name"], "giga-v1")
        self.assertEqual(calls["device"], "cpu")

    def test_flash_attention_requires_ampere_cuda(self):
        sys.path.insert(0, str(SCRIPTS))
        from unittest import mock
        from lib import model_utils

        with mock.patch.object(model_utils.torch.cuda, "is_available", return_value=False):
            self.assertFalse(model_utils._supports_flash_attention("cpu"))
            self.assertFalse(model_utils._supports_flash_attention("cuda:0"))
        with mock.patch.object(model_utils.torch.cuda, "is_available", return_value=True), \
             mock.patch.object(model_utils.torch.cuda, "get_device_capability", return_value=(7, 5)), \
             mock.patch.object(model_utils, "_flash_attention_available", return_value=True, create=True):
            self.assertFalse(model_utils._supports_flash_attention("cuda:0"))
        with mock.patch.object(model_utils.torch.cuda, "is_available", return_value=True), \
             mock.patch.object(model_utils.torch.cuda, "get_device_capability", return_value=(8, 0)), \
             mock.patch.object(model_utils, "_flash_attention_available", return_value=True, create=True):
            self.assertTrue(model_utils._supports_flash_attention("cuda:0"))
        with mock.patch.object(model_utils.torch.cuda, "is_available", return_value=True), mock.patch.object(
            model_utils.torch.cuda, "current_device", return_value=1
        ), mock.patch.object(
            model_utils.torch.cuda,
            "get_device_capability",
            side_effect=lambda index: (7, 5) if index == 1 else (8, 0),
        ), mock.patch.object(
            model_utils, "_flash_attention_available", return_value=True, create=True
        ):
            self.assertFalse(model_utils._supports_flash_attention("cuda"))

    def test_simulated_ampere_without_flash_package_uses_standard_loader(self):
        sys.path.insert(0, str(SCRIPTS))
        from unittest import mock
        from lib import model_utils

        class Real:
            def to(self, device):
                return self

            def eval(self):
                return self

        calls = []

        def standard_loader(*, model_name, cache_dir, device):
            calls.append((model_name, device))
            return Real(), object()

        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as tmp:
            with mock.patch.dict(
                os.environ,
                {
                    "RINALMO_MODEL_CACHE_DIR": tmp,
                    "RINALMO_ALLOWED_ROOTS": str(TEST_ROOT),
                },
                clear=False,
            ), mock.patch.object(
                model_utils.torch.cuda, "is_available", return_value=True
            ), mock.patch.object(
                model_utils.torch.cuda,
                "get_device_capability",
                return_value=(8, 0),
            ), mock.patch.object(
                model_utils,
                "_flash_attention_available",
                return_value=False,
                create=True,
            ), mock.patch.object(
                model_utils,
                "_load_standard_attention_model",
                side_effect=standard_loader,
            ), mock.patch.object(
                model_utils,
                "lazy_import_rinalmo",
                side_effect=AssertionError("Flash loader must not be used"),
            ):
                model_utils._MODEL_CACHE.clear()
                model, _ = model_utils.get_rinalmo_model(
                    model_name="giga-v1", device="cuda:0", use_mock=False
                )
        self.assertIsInstance(model, Real)
        self.assertEqual(calls, [("giga-v1", "cuda:0")])

    def test_simulated_ampere_with_flash_package_uses_flash_loader(self):
        sys.path.insert(0, str(SCRIPTS))
        from unittest import mock
        from lib import model_utils

        class Real:
            def to(self, device):
                return self

            def eval(self):
                return self

        flash_calls = []

        def get_pretrained_model(*, model_name):
            flash_calls.append(model_name)
            return Real(), object()

        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as tmp:
            with mock.patch.dict(
                os.environ,
                {
                    "RINALMO_MODEL_CACHE_DIR": tmp,
                    "RINALMO_ALLOWED_ROOTS": str(TEST_ROOT),
                },
                clear=False,
            ), mock.patch.object(
                model_utils.torch.cuda, "is_available", return_value=True
            ), mock.patch.object(
                model_utils.torch.cuda,
                "get_device_capability",
                return_value=(8, 0),
            ), mock.patch.object(
                model_utils,
                "_flash_attention_available",
                return_value=True,
                create=True,
            ), mock.patch.object(
                model_utils,
                "lazy_import_rinalmo",
                return_value=(get_pretrained_model, object),
            ), mock.patch.object(
                model_utils,
                "_load_standard_attention_model",
                side_effect=AssertionError("Standard loader must not be used"),
            ):
                model_utils._MODEL_CACHE.clear()
                model, _ = model_utils.get_rinalmo_model(
                    model_name="giga-v1", device="cuda:0", use_mock=False
                )
        self.assertIsInstance(model, Real)
        self.assertEqual(flash_calls, ["giga-v1"])

    def test_t4_with_flash_package_still_uses_standard_loader(self):
        sys.path.insert(0, str(SCRIPTS))
        from unittest import mock
        from lib import model_utils

        class Real:
            def to(self, device):
                return self

            def eval(self):
                return self

        standard_calls = []

        def standard_loader(*, model_name, cache_dir, device):
            standard_calls.append((model_name, device))
            return Real(), object()

        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as tmp:
            with mock.patch.dict(
                os.environ,
                {
                    "RINALMO_MODEL_CACHE_DIR": tmp,
                    "RINALMO_ALLOWED_ROOTS": str(TEST_ROOT),
                },
                clear=False,
            ), mock.patch.object(
                model_utils.torch.cuda, "is_available", return_value=True
            ), mock.patch.object(
                model_utils.torch.cuda,
                "get_device_capability",
                return_value=(7, 5),
            ), mock.patch.object(
                model_utils,
                "_flash_attention_available",
                return_value=True,
                create=True,
            ), mock.patch.object(
                model_utils,
                "_load_standard_attention_model",
                side_effect=standard_loader,
            ), mock.patch.object(
                model_utils,
                "lazy_import_rinalmo",
                side_effect=AssertionError("Flash loader must not be used"),
            ):
                model_utils._MODEL_CACHE.clear()
                model, _ = model_utils.get_rinalmo_model(
                    model_name="giga-v1", device="cuda:0", use_mock=False
                )
        self.assertIsInstance(model, Real)
        self.assertEqual(standard_calls, [("giga-v1", "cuda:0")])

    def test_flash_state_is_split_for_standard_attention(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib.model_utils import _convert_flash_attention_state
        import torch

        prefix = "transformer.blocks.0.mh_attn"
        wqkv = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        out_proj = torch.eye(4)
        state = {
            f"{prefix}.Wqkv.weight": wqkv,
            f"{prefix}.out_proj.weight": out_proj,
            "embedding.weight": out_proj,
        }
        converted = _convert_flash_attention_state(state)
        self.assertTrue(
            torch.equal(converted[f"{prefix}.mh_attn.to_q.weight"], wqkv[:2])
        )
        self.assertTrue(
            torch.equal(converted[f"{prefix}.mh_attn.to_k.weight"], wqkv[2:4])
        )
        self.assertTrue(
            torch.equal(converted[f"{prefix}.mh_attn.to_v.weight"], wqkv[4:])
        )
        self.assertTrue(
            torch.equal(converted[f"{prefix}.mh_attn.out_proj.weight"], out_proj)
        )
        self.assertIs(converted["embedding.weight"], out_proj)
        self.assertNotIn(f"{prefix}.Wqkv.weight", converted)

    def test_standard_attention_import_stub_is_lazy_and_explicit(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib.model_utils import _flash_attn_stub_modules

        modules = _flash_attn_stub_modules()
        self.assertIn("flash_attn", modules)
        self.assertIn("flash_attn.layers.rotary", modules)
        self.assertIn("flash_attn.bert_padding", modules)
        with self.assertRaisesRegex(RuntimeError, "FlashAttention is unavailable"):
            modules["flash_attn"].flash_attn_qkvpacked_func(object())

    def test_examples_use_project_repo_and_shared_loader(self):
        for script in sorted((ROOT / "examples" / "scripts").glob("[1-7]_*.py")):
            with self.subTest(script=script.name):
                source = script.read_text()
                self.assertIn('Path(__file__).resolve().parents[2]', source)
                self.assertIn("from lib.model_utils import get_rinalmo_model", source)
                self.assertNotIn("examples/repo", source)
                self.assertNotIn("from rinalmo.pretrained import get_pretrained_model", source)

    def test_mock_classification_contracts(self):
        sys.path.insert(0, str(SCRIPTS))
        import classify_rna_sequences as classify
        from classify_rna_sequences import run_classify_rna_sequences
        self.assertEqual(classify.TASK_CONFIGS["ncrna"]["num_classes"], 88)

        expected = {
            "ncrna": (2,),
            "splice_site": (2,),
            "expression": (2,),
            "ribosome_loading": (2,),
        }
        for task, prediction_shape in expected.items():
            with self.subTest(task=task):
                result = run_classify_rna_sequences(
                    task=task,
                    sequences=["ACUUUGGCCA", "CCCGGU"],
                    config={"use_mock": True, "batch_size": 2, "device": "cpu"},
                )
                self.assertEqual(tuple(__import__("numpy").asarray(result["predictions"]).shape), prediction_shape)
                if task == "ncrna":
                    self.assertEqual(result["probabilities"].shape, (2, 88))
                else:
                    self.assertNotIn("probabilities", result)

    def test_ncrna_class_map_adds_class_names(self):
        sys.path.insert(0, str(SCRIPTS))
        from classify_rna_sequences import run_classify_rna_sequences

        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        path = TEST_ROOT / f"ncrna-class-map-{time.time_ns()}.json"
        path.write_text(
            json.dumps(
                {
                    "class_to_index": {
                        f"RF{i:05d}": i for i in range(88)
                    }
                }
            )
        )
        result = run_classify_rna_sequences(
            task="ncrna",
            sequences=["ACUUUGGCCA", "CCCGGU"],
            config={
                "use_mock": True,
                "batch_size": 2,
                "device": "cpu",
                "class_map_file": str(path),
            },
        )
        self.assertEqual(len(result["class_names"]), 2)
        self.assertTrue(all(name.startswith("RF") for name in result["class_names"]))
        self.assertEqual(result["metadata"]["class_map_file"], str(path.resolve()))

    def test_real_head_fails_closed_without_checkpoint(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib.model_utils import load_task_head

        previous = os.environ.pop("RINALMO_NCRNA_CHECKPOINT", None)
        try:
            with self.assertRaisesRegex(FileNotFoundError, "RINALMO_NCRNA_CHECKPOINT"):
                load_task_head(
                    "ncrna",
                    "ncRNAClassificationHead",
                    use_mock=False,
                    device="cpu",
                )
        finally:
            if previous is not None:
                os.environ["RINALMO_NCRNA_CHECKPOINT"] = previous

    def test_checkpoint_loading_ignores_non_head_metadata(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib.model_utils import _checkpoint_state
        import torch

        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        path = TEST_ROOT / f"checkpoint-metadata-{time.time_ns()}.pt"
        torch.save(
            {
                "pred_head.classifier.0.weight": torch.ones(3, 3),
                "threshold": 0.7,
                "epoch": 4,
            },
            path,
        )
        state = _checkpoint_state(path)
        self.assertEqual(set(state), {"classifier.0.weight"})

    def test_checkpoint_payload_extracts_scaler_and_threshold(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib.model_utils import _checkpoint_payload
        import torch

        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        path = TEST_ROOT / f"checkpoint-payload-{time.time_ns()}.pt"
        torch.save(
            {
                "lm.embedding.weight": torch.ones(2, 2),
                "pred_head.linear_out.weight": torch.ones(1, 2),
                "scaler._mean": torch.tensor([3.5]),
                "scaler._std": torch.tensor([2.0]),
                "threshold": 0.65,
            },
            path,
        )
        payload = _checkpoint_payload(path)
        self.assertEqual(set(payload["head"]), {"linear_out.weight"})
        self.assertAlmostEqual(payload["scaler_mean"], 3.5)
        self.assertAlmostEqual(payload["scaler_std"], 2.0)
        self.assertAlmostEqual(payload["threshold"], 0.65)

    def test_checkpoint_payload_extracts_finetuned_base_weights(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib.model_utils import _checkpoint_payload
        import torch

        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        path = TEST_ROOT / f"checkpoint-base-{time.time_ns()}.pt"
        torch.save(
            {
                "lm.embedding.weight": torch.ones(2, 2),
                "lm.transformer.blocks.0.mh_attn.Wqkv.weight": torch.arange(12).reshape(3, 4),
                "pred_head.linear_out.weight": torch.ones(1, 2),
                "scaler._mean": torch.tensor([1.0]),
                "scaler._std": torch.tensor([1.0]),
            },
            path,
        )
        payload = _checkpoint_payload(path)
        self.assertIn("embedding.weight", payload["base_state"])
        self.assertIn(
            "transformer.blocks.0.mh_attn.Wqkv.weight", payload["base_state"]
        )
        self.assertNotIn("pred_head.linear_out.weight", payload["base_state"])

    def test_checkpoint_base_weights_are_loaded_with_attention_conversion(self):
        sys.path.insert(0, str(SCRIPTS))
        from types import SimpleNamespace
        from lib.model_utils import _load_base_state
        import torch

        class Model:
            config = SimpleNamespace(
                model=SimpleNamespace(
                    transformer=SimpleNamespace(use_flash_attn=False)
                )
            )

            def __init__(self):
                self.loaded = None

            def load_state_dict(self, state, strict=False):
                self.loaded = state
                return [], []

        model = Model()
        state = {
            "transformer.blocks.0.mh_attn.Wqkv.weight": torch.arange(12).reshape(3, 4)
        }
        _load_base_state(model, state)
        self.assertIn(
            "transformer.blocks.0.mh_attn.mh_attn.to_q.weight", model.loaded
        )
        self.assertNotIn("transformer.blocks.0.mh_attn.Wqkv.weight", model.loaded)

    def test_scaled_prediction_head_unscales_outputs(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib.model_utils import _ScaledPredictionHead
        import torch

        class Head(torch.nn.Module):
            def forward(self, x):
                return x[:, 0]

        head = _ScaledPredictionHead(
            Head(),
            mean=torch.tensor([3.5]),
            std=torch.tensor([2.0]),
        )
        result = head(torch.tensor([[1.0], [2.0]]))
        self.assertTrue(torch.allclose(result, torch.tensor([5.5, 7.5])))

    def test_splice_checkpoint_selection_prefers_site_specific_environment(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib import model_utils

        donor = TEST_ROOT / "donor.pt"
        acceptor = TEST_ROOT / "acceptor.pt"
        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        donor.write_bytes(b"donor")
        acceptor.write_bytes(b"acceptor")
        previous = {
            key: os.environ.get(key)
            for key in (
                "RINALMO_SPLICE_CHECKPOINT",
                "RINALMO_SPLICE_DONOR_CHECKPOINT",
                "RINALMO_SPLICE_ACCEPTOR_CHECKPOINT",
            )
        }
        os.environ.pop("RINALMO_SPLICE_CHECKPOINT", None)
        os.environ["RINALMO_SPLICE_DONOR_CHECKPOINT"] = str(donor)
        os.environ["RINALMO_SPLICE_ACCEPTOR_CHECKPOINT"] = str(acceptor)
        try:
            self.assertEqual(
                model_utils._task_checkpoint_path("splice_site", "donor"),
                donor.resolve(),
            )
            self.assertEqual(
                model_utils._task_checkpoint_path("splice_site", "acceptor"),
                acceptor.resolve(),
            )
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_classify_passes_splice_checkpoint_configuration(self):
        sys.path.insert(0, str(SCRIPTS))
        import classify_rna_sequences as classify
        import torch

        class Tokenizer:
            pad_idx = 0

            def batch_tokenize(self, sequences):
                return [[1] * len(seq) for seq in sequences]

        class Model:
            def __call__(self, tokens):
                return {"representation": torch.zeros((*tokens.shape, 4))}

        class Head:
            def __call__(self, embeddings):
                return torch.zeros((embeddings.shape[0], 1))

        calls = {}
        original_model = classify.get_rinalmo_model
        original_head = classify.load_task_head

        def fake_model(**kwargs):
            return Model(), Tokenizer()

        def fake_head(*args, **kwargs):
            calls.update(kwargs)
            return Head()

        classify.get_rinalmo_model = fake_model
        classify.load_task_head = fake_head
        try:
            classify.run_classify_rna_sequences(
                task="splice_site",
                sequences=["ACUUUGGCCA"],
                config={
                    "use_mock": False,
                    "device": "cpu",
                    "batch_size": 1,
                    "use_amp": False,
                    "output_format": "npz",
                    "splice_site_type": "acceptor",
                    "checkpoint_path": "/data1024/acceptor.pt",
                },
            )
        finally:
            classify.get_rinalmo_model = original_model
            classify.load_task_head = original_head
        self.assertEqual(calls["splice_site_type"], "acceptor")
        self.assertEqual(calls["checkpoint_path"], "/data1024/acceptor.pt")
        self.assertIsNotNone(calls["base_model"])

    def test_secondary_structure_passes_checkpoint_path(self):
        sys.path.insert(0, str(SCRIPTS))
        import predict_rna_secondary_structure as predict
        import torch

        class Tokenizer:
            pad_idx = 0

            def batch_tokenize(self, sequences):
                return [[1] * len(seq) for seq in sequences]

        class Model:
            def __call__(self, tokens):
                return {"representation": torch.zeros((*tokens.shape, 4))}

        class Head:
            def __call__(self, embeddings):
                size = embeddings.shape[1]
                return torch.zeros((1, size, size))

        calls = {}
        original_model = predict.get_rinalmo_model
        original_head = predict.load_task_head

        def fake_model(**kwargs):
            return Model(), Tokenizer()

        def fake_head(*args, **kwargs):
            calls.update(kwargs)
            return Head()

        predict.get_rinalmo_model = fake_model
        predict.load_task_head = fake_head
        try:
            predict.run_predict_rna_secondary_structure(
                sequences=["ACUUUGGCCA"],
                config={
                    "use_mock": False,
                    "device": "cpu",
                    "batch_size": 1,
                    "use_amp": False,
                    "thresholds": [0.5],
                    "checkpoint_path": "/data1024/ss.pt",
                },
            )
        finally:
            predict.get_rinalmo_model = original_model
            predict.load_task_head = original_head
        self.assertEqual(calls["checkpoint_path"], "/data1024/ss.pt")
        self.assertIsNotNone(calls["base_model"])

    def test_secondary_structure_uses_checkpoint_threshold_by_default(self):
        sys.path.insert(0, str(SCRIPTS))
        import predict_rna_secondary_structure as predict
        import torch

        class Tokenizer:
            pad_idx = 0

            def batch_tokenize(self, sequences):
                return [[1] * len(seq) for seq in sequences]

        class Model:
            def __call__(self, tokens):
                return {"representation": torch.zeros((*tokens.shape, 4))}

        class Head:
            checkpoint_threshold = 0.06

            def __call__(self, embeddings):
                size = embeddings.shape[1]
                return torch.zeros((1, size, size))

        original_model = predict.get_rinalmo_model
        original_head = predict.load_task_head
        predict.get_rinalmo_model = lambda **kwargs: (Model(), Tokenizer())
        predict.load_task_head = lambda *args, **kwargs: Head()
        import contextlib
        import io

        output = io.StringIO()
        try:
            with contextlib.redirect_stdout(output):
                result = predict.run_predict_rna_secondary_structure(
                    sequences=["ACUUUGGCCA"],
                    config={
                        "use_mock": False,
                        "device": "cpu",
                        "batch_size": 1,
                        "use_amp": False,
                    },
                )
        finally:
            predict.get_rinalmo_model = original_model
            predict.load_task_head = original_head
        self.assertEqual(result["metadata"]["thresholds"], [0.06])
        self.assertIn("Average contacts (p>0.06)", output.getvalue())
        self.assertNotIn("Average contacts (p>0.06): 0.0", output.getvalue())

    def test_result_metrics_have_real_meaning(self):
        sys.path.insert(0, str(SCRIPTS))
        from predict_rna_secondary_structure import (
            run_predict_rna_secondary_structure,
        )

        result = run_predict_rna_secondary_structure(
            sequences=["ACUUUGGCCA", "CCCGGU"],
            config={
                "use_mock": True,
                "batch_size": 2,
                "device": "cpu",
                "thresholds": [0.5, 0.7],
            },
        )
        self.assertGreater(result["processing_time"], 0)
        self.assertIsInstance(result["total_base_pairs"], int)
        self.assertGreaterEqual(result["total_base_pairs"], 0)


class ConfigAndPathTests(unittest.TestCase):
    def test_nested_config_is_mapped_and_cli_precedence_is_explicit(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib.config_utils import build_config

        config = build_config(
            None,
            defaults={"model_name": "giga-v1", "device": "auto", "batch_size": 8},
            env={"RINALMO_DEVICE": "cpu", "RINALMO_BATCH_SIZE": "3"},
            explicit={"batch_size": 2},
        )
        self.assertEqual(config["device"], "cpu")
        self.assertEqual(config["batch_size"], 2)
        self.assertEqual(config["model_name"], "giga-v1")

    def test_nested_template_changes_are_applied(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib.config_utils import load_config

        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        path = TEST_ROOT / "config.json"
        path.write_text(
            json.dumps(
                {
                    "model": {"name": "custom", "device": "cpu"},
                    "processing": {"batch_size": 1},
                    "output": {"format": "json"},
                }
            )
        )
        config = load_config(path)
        self.assertEqual(config["model_name"], "custom")
        self.assertEqual(config["device"], "cpu")
        self.assertEqual(config["batch_size"], 1)
        self.assertEqual(config["output_format"], "json")

    def test_batch_template_settings_are_applied(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib.config_utils import load_config

        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        path = TEST_ROOT / "batch-config.json"
        path.write_text(
            json.dumps(
                {
                    "model": {"name": "custom", "device": "cpu"},
                    "processing": {
                        "batch_size": 2,
                        "max_sequences_per_file": 7,
                    },
                    "analysis": {"similarity_analysis": False},
                    "tasks": {
                        "embeddings": True,
                        "secondary_structure": True,
                        "ncrna": False,
                    },
                    "output": {"format": "json"},
                }
            )
        )
        config = load_config(path)
        self.assertEqual(config["batch_size"], 2)
        self.assertEqual(config["max_sequences_per_file"], 7)
        self.assertFalse(config["similarity_analysis"])
        self.assertEqual(config["tasks"], ["embeddings", "secondary_structure"])
        self.assertEqual(config["output_format"], "json")

    def test_checkpoint_configuration_is_not_ignored(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib.config_utils import build_config, load_config

        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        path = TEST_ROOT / "checkpoint-config.json"
        path.write_text(
            json.dumps(
                {
                    "checkpoint_path": "/data1024/checkpoint.pt",
                    "splice_site_type": "acceptor",
                    "class_map_file": "/data1024/classes.json",
                }
            )
        )
        config = load_config(path)
        self.assertEqual(config["checkpoint_path"], "/data1024/checkpoint.pt")
        self.assertEqual(config["splice_site_type"], "acceptor")
        self.assertEqual(config["class_map_file"], "/data1024/classes.json")
        self.assertNotIn("_ignored_config_keys", config)
        env_config = build_config(
            env={
                "RINALMO_CHECKPOINT": "/data1024/env-checkpoint.pt",
                "RINALMO_SPLICE_SITE_TYPE": "donor",
                "RINALMO_CLASS_MAP_FILE": "/data1024/env-classes.json",
            }
        )
        self.assertEqual(env_config["checkpoint_path"], "/data1024/env-checkpoint.pt")
        self.assertEqual(env_config["splice_site_type"], "donor")
        self.assertEqual(env_config["class_map_file"], "/data1024/env-classes.json")

    def test_output_paths_are_confined_to_allowed_roots(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib.path_utils import resolve_allowed_path

        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        allowed = resolve_allowed_path(
            TEST_ROOT / "ok.npz", roots=[str(TEST_ROOT)], must_exist=False
        )
        self.assertEqual(allowed.name, "ok.npz")
        with self.assertRaises(ValueError):
            resolve_allowed_path("/etc/passwd", roots=["/data1024/macromnex"])
        with self.assertRaises(ValueError):
            resolve_allowed_path(
                TEST_ROOT / ".." / ".." / "escape.npz",
                roots=[str(TEST_ROOT)],
                must_exist=False,
            )

    def test_output_directory_creation_cannot_follow_symlink_outside_root(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib.path_utils import resolve_allowed_directory

        base = TEST_ROOT / f"symlink-containment-{time.time_ns()}"
        allowed = base / "allowed"
        outside = base / "outside"
        allowed.mkdir(parents=True)
        outside.mkdir(parents=True)
        (allowed / "link").symlink_to(outside, target_is_directory=True)
        target = allowed / "link" / "created"
        with self.assertRaises(ValueError):
            resolve_allowed_directory(target, roots=[allowed], create=True)
        self.assertFalse((outside / "created").exists())


class JobContractTests(unittest.TestCase):
    def _manager(self, name: str):
        sys.path.insert(0, str(SRC))
        sys.path.insert(0, str(SCRIPTS))
        from jobs.manager import JobManager

        base = TEST_ROOT / f"{name}-{time.time_ns()}"
        base.mkdir(parents=True, exist_ok=False)
        (base / "env" / "bin").mkdir(parents=True, exist_ok=True)
        python_link = base / "env" / "bin" / "python"
        if not python_link.exists():
            python_link.symlink_to(PYTHON)
        scripts = base / "scripts"
        scripts.mkdir(exist_ok=True)
        manager = JobManager(jobs_dir=base / "jobs")
        manager.script_root = base
        manager.scripts_dir = scripts
        return manager, base

    def test_job_without_artifacts_is_not_completed_successfully(self):
        manager, base = self._manager("no-artifacts")
        (base / "scripts" / "noop.py").write_text(
            "import argparse\n"
            "parser = argparse.ArgumentParser()\n"
            "parser.add_argument('--output')\n"
            "parser.parse_args()\n"
        )
        submitted = manager.submit_job("noop.py", {})
        job_id = submitted["job_id"]
        for _ in range(100):
            status = manager.get_job_status(job_id)
            if status["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.1)
        self.assertEqual(status["status"], "failed")
        self.assertIn("output", status.get("error", "").lower())

    def test_custom_output_directory_is_discovered(self):
        manager, base = self._manager("custom-output")
        output_dir = base / "external-output"
        (base / "scripts" / "write.py").write_text(
            "import argparse, numpy as np\n"
            "parser = argparse.ArgumentParser()\n"
            "parser.add_argument('--output', required=True)\n"
            "args = parser.parse_args()\n"
            "np.savez(args.output, value=np.array([1]))\n"
        )
        submitted = manager.submit_job(
            "write.py", {"output_dir": str(output_dir)}
        )
        job_id = submitted["job_id"]
        for _ in range(100):
            status = manager.get_job_status(job_id)
            if status["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.1)
        self.assertEqual(status["status"], "completed", status)
        self.assertTrue(status["output_files"])
        self.assertTrue(Path(status["output_files"][0]).is_file())

    def test_custom_output_directory_does_not_report_stale_artifacts(self):
        manager, base = self._manager("stale-output")
        output_dir = base / "external.output"
        output_dir.mkdir()
        (output_dir / "old.npz").write_bytes(b"stale")
        (base / "scripts" / "write.py").write_text(
            "import argparse, numpy as np\n"
            "parser = argparse.ArgumentParser()\n"
            "parser.add_argument('--output', required=True)\n"
            "args = parser.parse_args()\n"
            "np.savez(args.output, value=np.array([1]))\n"
        )
        submitted = manager.submit_job(
            "write.py", {"output_dir": str(output_dir)}
        )
        job_id = submitted["job_id"]
        for _ in range(100):
            status = manager.get_job_status(job_id)
            if status["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.1)
        self.assertEqual(status["status"], "completed", status)
        self.assertEqual(
            [Path(path).name for path in status["output_files"]], ["write.npz"]
        )

    def test_custom_output_directory_with_dot_is_treated_as_directory(self):
        manager, base = self._manager("dotted-output")
        output_dir = base / "results.v1"
        (base / "scripts" / "write.py").write_text(
            "import argparse, numpy as np\n"
            "parser = argparse.ArgumentParser()\n"
            "parser.add_argument('--output', required=True)\n"
            "args = parser.parse_args()\n"
            "np.savez(args.output, value=np.array([1]))\n"
        )
        submitted = manager.submit_job(
            "write.py", {"output_dir": str(output_dir)}
        )
        job_id = submitted["job_id"]
        for _ in range(100):
            status = manager.get_job_status(job_id)
            if status["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.1)
        self.assertEqual(status["status"], "completed", status)
        self.assertTrue((output_dir / "write.npz").is_file())

    def test_async_command_maps_config_and_output_once(self):
        manager, base = self._manager("command-map")
        command = manager._command_for(
            ROOT / "scripts" / "extract_rna_embeddings.py",
            {
                "input_file": str(ROOT / "examples/data/demo_sequences.fasta"),
                "output_dir": str(base / "out"),
                "config_file": str(ROOT / "configs/cpu_config.json"),
                "use_mock": True,
            },
            base / "jobs" / "abcd1234",
        )
        self.assertEqual(command.count("--config"), 1)
        self.assertEqual(command.count("--output"), 1)
        self.assertEqual(command.count("--use-mock"), 1)
        self.assertIn("--input", command)

    def test_job_id_cannot_escape_jobs_root(self):
        manager, base = self._manager("job-id")
        outside = base / "outside"
        outside.mkdir()
        (outside / "metadata.json").write_text(
            json.dumps(
                {
                    "job_id": "outside",
                    "job_name": "outside",
                    "status": "completed",
                    "submitted_at": "2026-01-01T00:00:00",
                    "started_at": "2026-01-01T00:00:00",
                    "completed_at": "2026-01-01T00:00:01",
                    "output_files": [],
                }
            )
        )
        status = manager.get_job_status("../outside")
        self.assertEqual(status["status"], "error")

    def test_cancel_state_is_sticky(self):
        manager, base = self._manager("cancel")
        script = base / "scripts" / "wait.py"
        script.write_text(
            "import argparse, time\n"
            "parser = argparse.ArgumentParser()\n"
            "parser.add_argument('--output')\n"
            "parser.parse_args()\n"
            "time.sleep(30)\n"
        )
        submitted = manager.submit_job("wait.py", {})
        time.sleep(0.1)
        self.assertEqual(manager.cancel_job(submitted["job_id"])["status"], "success")
        time.sleep(0.4)
        self.assertEqual(manager.get_job_status(submitted["job_id"])["status"], "cancelled")

    def test_immediate_cancel_prevents_job_from_starting(self):
        manager, base = self._manager("cancel-immediate")
        marker = base / "started.marker"
        (base / "scripts" / "wait.py").write_text(
            "import argparse, pathlib, time\n"
            "parser = argparse.ArgumentParser()\n"
            "parser.add_argument('--output')\n"
            "args = parser.parse_args()\n"
            f"pathlib.Path({str(marker)!r}).write_text('started')\n"
            "time.sleep(2)\n"
        )
        submitted = manager.submit_job("wait.py", {})
        self.assertEqual(
            manager.cancel_job(submitted["job_id"])["status"], "success"
        )
        time.sleep(0.5)
        self.assertEqual(
            manager.get_job_status(submitted["job_id"])["status"], "cancelled"
        )
        self.assertFalse(marker.exists())

    def test_restart_keeps_live_job_running_and_reconciles_completion(self):
        base = TEST_ROOT / f"restart-live-{time.time_ns()}"
        base.mkdir(parents=True, exist_ok=False)
        jobs_dir = base / "jobs"
        results_dir = base / "results"
        script = base / "delayed_write.py"
        script.write_text(
            "import argparse, pathlib, time\n"
            "import numpy as np\n"
            "parser = argparse.ArgumentParser()\n"
            "parser.add_argument('--output', required=True)\n"
            "args = parser.parse_args()\n"
            "time.sleep(2)\n"
            "np.savez(args.output, value=np.array([1]))\n"
        )
        env = dict(os.environ)
        env.update(
            {
                "PYTHONPATH": f"{SRC}:{SCRIPTS}",
                "RINALMO_ALLOWED_ROOTS": os.pathsep.join(
                    [
                        "/data1024/macromnex",
                        "/data1030/macromnex",
                        str(ROOT),
                        str(TEST_ROOT),
                    ]
                ),
                "RINALMO_PYTHON": str(PYTHON),
            }
        )
        launcher = (
            "import json, sys, time\n"
            "from pathlib import Path\n"
            "from jobs.manager import JobManager\n"
            "jobs_dir = Path(sys.argv[1])\n"
            "script = Path(sys.argv[2])\n"
            "project = Path(sys.argv[3])\n"
            "manager = JobManager(jobs_dir=jobs_dir)\n"
            "manager.script_root = project\n"
            "manager.scripts_dir = project / 'scripts'\n"
            "job_id = manager.submit_job(\n"
            "    str(script), {'output_dir': 'results/restart-output'}\n"
            ")['job_id']\n"
            "deadline = time.monotonic() + 10\n"
            "while time.monotonic() < deadline:\n"
            "    metadata_path = jobs_dir / job_id / 'metadata.json'\n"
            "    if metadata_path.is_file():\n"
            "        metadata = json.loads(metadata_path.read_text())\n"
            "        if metadata.get('pid'):\n"
            "            print(job_id, flush=True)\n"
            "            break\n"
            "    time.sleep(0.05)\n"
            "else:\n"
            "    raise SystemExit('job did not start')\n"
        )
        launched = subprocess.run(
            [
                str(PYTHON),
                "-c",
                launcher,
                str(jobs_dir),
                str(script),
                str(base),
            ],
            cwd=base,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(launched.returncode, 0, launched.stdout + launched.stderr)
        job_id = launched.stdout.strip()

        sys.path.insert(0, str(SRC))
        from jobs.manager import JobManager

        restarted = JobManager(jobs_dir=jobs_dir)
        restarted.script_root = base
        restarted.scripts_dir = base / "scripts"
        status = restarted.get_job_status(job_id)
        self.assertEqual(status["status"], "running", status)

        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            status = restarted.get_job_status(job_id)
            if status["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.1)
        self.assertEqual(status["status"], "completed", status)
        self.assertTrue(status["output_files"])
        self.assertTrue(
            (results_dir / "restart-output" / "delayed_write.npz").is_file()
        )

    def test_job_log_reports_compatibility_fields_and_full_line_count(self):
        manager, base = self._manager("log-fields")
        job_dir = base / "jobs" / "abcd1234"
        job_dir.mkdir(parents=True)
        (job_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "job_id": "abcd1234",
                    "job_name": "log",
                    "status": "completed",
                    "submitted_at": "2026-01-01T00:00:00",
                    "started_at": "2026-01-01T00:00:00",
                    "completed_at": "2026-01-01T00:00:01",
                    "output_files": [],
                }
            )
        )
        (job_dir / "job.log").write_text("a\nb\nc\nd\ne\n")
        result = manager.get_job_log("abcd1234", tail=2)
        self.assertEqual(result["logs"], ["d\n", "e\n"])
        self.assertEqual(result["log_lines"], ["d\n", "e\n"])
        self.assertEqual(result["total_lines"], 5)

    def test_untrusted_object_npz_is_not_deserialized(self):
        manager, base = self._manager("pickle-npz")
        import numpy as np

        job_id = "abcd1234"
        job_dir = base / "jobs" / job_id
        outputs = job_dir / "outputs"
        outputs.mkdir(parents=True)
        (job_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "job_id": job_id,
                    "job_name": "pickle",
                    "status": "completed",
                    "submitted_at": "2026-01-01T00:00:00",
                    "started_at": "2026-01-01T00:00:00",
                    "completed_at": "2026-01-01T00:00:01",
                    "output_files": [str(outputs / "result.npz")],
                }
            )
        )
        np.savez(outputs / "result.npz", payload=np.array([object()], dtype=object))
        result = manager.get_job_result(job_id)
        self.assertEqual(result["status"], "error")
        self.assertIn("safe parsing", result["error"])


class CliContractTests(unittest.TestCase):
    def test_use_mock_cli_and_embeddings_exit_zero(self):
        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        output = TEST_ROOT / "cli-embeddings.npz"
        command = [
            str(PYTHON),
            str(SCRIPTS / "extract_rna_embeddings.py"),
            "--input",
            str(ROOT / "examples/data/demo_sequences.fasta"),
            "--output",
            str(output),
            "--use-mock",
            "--batch-size",
            "2",
        ]
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=_env(),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertTrue(output.is_file())
        self.assertGreater(output.stat().st_size, 0)

    def test_save_results_rejects_directory_output_file(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib.io_utils import save_results
        import numpy as np

        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        output_dir = TEST_ROOT / f"output-as-directory-{time.time_ns()}"
        output_dir.mkdir()
        with self.assertRaises(ValueError):
            save_results({"value": np.array([1])}, output_dir)
        self.assertFalse(output_dir.with_suffix(".npz").exists())

    def test_npz_serialization_is_pickle_free_for_none_and_scalars(self):
        sys.path.insert(0, str(SCRIPTS))
        from lib.io_utils import save_results
        import numpy as np

        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        output = TEST_ROOT / f"pickle-free-{time.time_ns()}.npz"
        save_results(
            {
                "none_value": None,
                "scalar_value": np.float32(1.5),
                "dict_value": {"key": "value"},
            },
            output,
        )
        with np.load(output, allow_pickle=False) as data:
            self.assertEqual(set(data.keys()), {"none_value", "scalar_value", "dict_value"})
            self.assertEqual(float(data["scalar_value"]), 1.5)
            self.assertIn("key", str(data["dict_value"]))

    def test_secondary_structure_variable_lengths_save_successfully(self):
        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        output = TEST_ROOT / "cli-structures-variable.npz"
        command = [
            str(PYTHON),
            str(SCRIPTS / "predict_rna_secondary_structure.py"),
            "--sequences",
            "ACUUUGGCCA,CCCGGU",
            "--output",
            str(output),
            "--use-mock",
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--thresholds",
            "0.5",
        ]
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=_env(),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertTrue(output.is_file())
        self.assertGreater(output.stat().st_size, 0)

    def test_docs_reference_existing_paths_and_current_flags(self):
        docs = "\n".join(
            (ROOT / name).read_text(encoding="utf-8")
            for name in [
                "README.md",
                "INSTALLATION.md",
                "scripts/README.md",
                "configs/README.md",
                "examples/README.md",
            ]
        )
        forbidden = [
            "ml4bio/RiNALMo",
            "conda activate ./env",
            "mamba env create",
            "python test_final.py",
            "python test_tools_working.py",
            "python src/server.py --test",
            "mcp._tools",
            "Production Ready (90%",
            "Ready for Production Use",
        ]
        for pattern in forbidden:
            with self.subTest(pattern=pattern):
                self.assertNotIn(pattern, docs)
        self.assertTrue((ROOT / "configs/cpu_config.json").is_file())
        self.assertTrue((ROOT / "requirements.txt").is_file())

    def test_docs_use_absolute_python_and_targeted_test_discovery(self):
        docs = "\n".join(
            (ROOT / name).read_text(encoding="utf-8")
            for name in [
                "README.md",
                "INSTALLATION.md",
                "scripts/README.md",
                "configs/README.md",
                "examples/README.md",
            ]
        )
        bare_python = re.compile(
            r"(?m)^\s*python(?:3)?\s+(?:-c|scripts/)"
        )
        self.assertIsNone(bare_python.search(docs))
        self.assertNotIn("./env/bin/python -m unittest discover -s tests -v", docs)

    def test_readme_commands_match_verified_runtime_contract(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(
            "export RINALMO_MODEL_CACHE_DIR=/data1024/macromnex/cache/rinalmo_mcp/pretrained",
            readme,
        )
        self.assertNotIn(
            "export RINALMO_MODEL_CACHE_DIR=/data1024/macromnex/cache/rinalmo_mcp\n",
            readme,
        )
        self.assertIn(
            "fastmcp install claude-code src/server.py --name RiNALMo",
            readme,
        )
        self.assertNotIn("fastmcp install src/server.py --name RiNALMo", readme)
        self.assertIn("GEMINI_CLI_TRUST_WORKSPACE=true", readme)
        self.assertNotIn("/home/xux/", readme)
        self.assertIn("<ABSOLUTE_PROJECT_PATH>", readme)
        self.assertIn("Probability matrices [8, 88]", readme)
        self.assertIn('PYTHONPATH="$PWD/repo/RiNALMo"', readme)
        self.assertIn(
            "save results to results/example1.npz with use_mock true",
            readme,
        )
        self.assertNotIn(
            "save results to results/example1/ with use_mock true",
            readme,
        )
        self.assertIn(
            "Submit batch RNA analysis with submit_batch_rna_analysis",
            readme,
        )
        for path in (
            "@examples/data/demo_sequences.fasta",
            "@examples/data/ncrna_demo.csv",
            "@examples/data/splice_sites_demo.csv",
            "@examples/data/expression_demo.csv",
            "@examples/data/ribosome_loading_demo.csv",
        ):
            self.assertIn(path, readme)

    def test_historical_reports_do_not_claim_production_readiness(self):
        reports = "\n".join(
            path.read_text(encoding="utf-8")
            for path in sorted((ROOT / "reports").glob("*.md"))
        )
        lowered = reports.lower()
        self.assertNotIn("ready for production use", lowered)
        self.assertNotIn("production-ready api", lowered)

    def test_batch_reports_partial_failure_as_nonzero(self):
        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        output_dir = TEST_ROOT / f"partial-batch-{time.time_ns()}"
        command = [
            str(PYTHON),
            str(SCRIPTS / "analyze_rna_batch.py"),
            "--input-files",
            f"{ROOT / 'examples/data/demo_sequences.fasta'},{TEST_ROOT / 'missing.fasta'}",
            "--analysis-type",
            "embeddings",
            "--output",
            str(output_dir),
            "--use-mock",
            "--device",
            "cpu",
        ]
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=_env(),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertNotEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("fail", (completed.stdout + completed.stderr).lower())

    def test_gitignore_does_not_hide_nested_source_directories(self):
        completed = subprocess.run(
            ["git", "check-ignore", "--no-index", "nested/example_mcp/source.py"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(completed.returncode, 0, completed.stdout)

    def test_gitignore_hides_env_symlink(self):
        completed = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertNotIn("?? env", completed.stdout)


class PublicSchemaTests(unittest.TestCase):
    def test_removed_parameters_are_not_exposed(self):
        sys.path.insert(0, str(SRC))
        sys.path.insert(0, str(SCRIPTS))
        from server import mcp

        async def schemas():
            tools = await mcp.get_tools()
            return {tool.name: tool.parameters for tool in tools.values()}

        values = asyncio.run(schemas())
        self.assertEqual(len(values), 12)
        self.assertNotIn(
            "formats", values["predict_secondary_structure"]["properties"]
        )
        self.assertNotIn(
            "formats", values["submit_secondary_structure"]["properties"]
        )
        for name in ["classify_rna_sequences"]:
            self.assertNotIn("num_clusters", values[name]["properties"])
            self.assertNotIn("pca_components", values[name]["properties"])


class ServerAsyncTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["RINALMO_PYTHON"] = str(PYTHON)
        os.environ["RINALMO_ALLOWED_ROOTS"] = os.pathsep.join(
            [
                "/data1024/macromnex",
                "/data1030/macromnex",
                str(ROOT),
                str(TEST_ROOT),
            ]
        )
        os.environ["RINALMO_MOCK_SEED"] = "7"
        sys.path.insert(0, str(SRC))
        sys.path.insert(0, str(SCRIPTS))

    def _call(self, name: str, arguments: dict):
        from server import mcp

        async def invoke():
            tool = await mcp.get_tool(name)
            return await tool.run(arguments)

        result = asyncio.run(invoke())
        self.assertIsNotNone(result.structured_content)
        return result.structured_content

    def _wait(self, job_id: str, timeout: float = 45.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            payload = self._call("get_job_status", {"job_id": job_id})
            if payload.get("status") in {"completed", "failed", "cancelled"}:
                return payload
            time.sleep(0.2)
        self.assertEqual("completed", "timeout")

    def test_submit_embeddings_preserves_mock_and_artifacts(self):
        demo = str(ROOT / "examples/data/demo_sequences.fasta")
        submitted = self._call(
            "submit_rna_embeddings",
            {"input_file": demo, "use_mock": True, "job_name": "regression-embeddings"},
        )
        self.assertEqual(submitted["status"], "submitted")
        status = self._wait(submitted["job_id"])
        self.assertEqual(status["status"], "completed", status)
        self.assertTrue(status["output_files"])
        result = self._call("get_job_result", {"job_id": submitted["job_id"]})
        self.assertEqual(result["status"], "success", result)
        self.assertTrue(result["output_files"])

    def test_submit_batch_maps_arguments(self):
        demo = str(ROOT / "examples/data/demo_sequences.fasta")
        submitted = self._call(
            "submit_batch_rna_analysis",
            {
                "input_files": [demo],
                "analysis_type": "embeddings",
                "use_mock": True,
                "job_name": "regression-batch",
            },
        )
        self.assertEqual(submitted["status"], "submitted")
        status = self._wait(submitted["job_id"])
        self.assertEqual(status["status"], "completed", status)
        self.assertTrue(status["output_files"])


class BatchTaskTests(unittest.TestCase):
    def test_batch_similarity_handles_variable_sequence_lengths(self):
        sys.path.insert(0, str(SCRIPTS))
        from analyze_rna_batch import run_analyze_rna_batch

        result = run_analyze_rna_batch(
            input_dir=None,
            input_files=[
                ROOT / "examples/data/demo_sequences.fasta",
                ROOT / "examples/data/ribosome_loading_demo.csv",
            ],
            config={
                "tasks": ["embeddings"],
                "use_mock": True,
                "device": "cpu",
                "batch_size": 2,
                "max_sequences_per_file": 2,
            },
        )
        similarity = result["similarity_analysis"]
        self.assertIsNotNone(similarity)
        self.assertEqual(similarity["similarity_matrix"].shape, (4, 4))

    def test_batch_runs_ribosome_loading_task(self):
        sys.path.insert(0, str(SCRIPTS))
        from analyze_rna_batch import run_analyze_rna_batch

        result = run_analyze_rna_batch(
            input_dir=None,
            input_files=[ROOT / "examples/data/demo_sequences.fasta"],
            config={
                "tasks": ["ribosome_loading"],
                "use_mock": True,
                "device": "cpu",
                "batch_size": 2,
            },
        )
        self.assertIn("demo_sequences.fasta", result["results"])
        self.assertIn(
            "embeddings", result["results"]["demo_sequences.fasta"]
        )
        file_result = result["results"]["demo_sequences.fasta"]
        self.assertIn("ribosome_loading", file_result)


if __name__ == "__main__":
    unittest.main()
