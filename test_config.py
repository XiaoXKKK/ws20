"""Training settings must survive a restart without implicit CLI defaults."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import yaml

from ws20.config import resolve_config
from ws20.train import argument_parser


class TrainingConfigTests(unittest.TestCase):
    def setUp(self):
        self.parser = argument_parser()
        self.matrix = str(Path(__file__).with_name("ablations.yaml"))
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "config.yaml"

    def resolve(self, *extra, state=None):
        args = ["--output", self.temp.name, *extra]
        if state is not None:
            args.append("--resume")
        return resolve_config(self.parser, args, self.parser.parse_args(args), state)

    def rejected(self, message, *args, state=None):
        error = io.StringIO()
        with redirect_stderr(error), self.assertRaises(SystemExit):
            self.resolve(*args, state=state)
        self.assertIn(message, error.getvalue())

    def test_only_one_variable_per_group(self):
        def group(name):
            return self.resolve("--config", self.matrix, "--experiment", name)[1]

        base = group("A0")
        self.assertEqual(group("A1"), dict(base, split_actor_weights=True))
        self.assertEqual(group("A2"), dict(base, aux_heads=True))
        self.assertFalse(any(base[k] for k in ("mask_loops", "mask_detours",
                                              "split_actor_weights", "aux_heads")))

    def test_yaml_and_cli_precedence_and_roundtrip(self):
        args, config = self.resolve("--config", self.matrix, "--experiment", "A2",
                                    "--no-aux-heads", "--lr", "0.00001", "--max-batches", "7")
        self.assertFalse(args.aux_heads)
        self.assertEqual(config["lr"], 1e-5)
        self.assertEqual(args.max_batches, 7)
        self.assertNotIn("max_batches", config)
        self.path.write_text(yaml.safe_dump(config))
        self.assertEqual(self.resolve("--config", str(self.path))[1], config)
        saved = {"training_config": config, "completed": 7}
        resumed, restored = self.resolve(state=saved)
        self.assertEqual(config, restored)
        self.assertEqual(resumed.max_batches, 113)
        self.assertEqual(self.resolve("--max-batches", "3", state=saved)[0].max_batches, 3)
        self.rejected("remaining", "--max-batches", "114", state=saved)

    def test_refuse_drift(self):
        _, config = self.resolve("--config", self.matrix, "--experiment", "A2")
        saved = {"training_config": config, "completed": 11}
        for flag in ("--no-aux-heads", "--split-actor-weights", "--mask-detours", "--bf16",
                     "--no-audit-masks", "--epochs 2", "--target-kl 0.01", "--critic-warmup 0",
                     "--batch-size 512", "--schedule-batches 130", "--ema-decay 0.1",
                     "--min-lr-ratio 0.5", "--seed 0", "--lr 0.01", "--eval-games 64",
                     "--policy-temperature 0.65"):
            with self.subTest(flag=flag):
                self.rejected("changed training configuration", *flag.split(), state=saved)
        self.rejected("aux_heads", "--config", self.matrix, "--experiment", "A0", state=saved)
        self.rejected("lacks a complete training_config", state={"completed": 1})

    def test_bad_yaml_fails_closed(self):
        self.rejected("select --experiment", "--config", self.matrix)
        for value, message in (("epoch: 3", "unknown"), ("epochs: true", "expects int"),
                               ("bf16: 'false'", "expects bool"), ("lr: .nan", "expects float"),
                               ("epochs: 2\nepochs: 3", "duplicate"), ("resume: true", "unknown"),
                               ("ref_kl_mode: unknown", "must be one of")):
            with self.subTest(value=value):
                self.path.write_text(value)
                self.rejected(message, "--config", str(self.path))


if __name__ == "__main__":
    unittest.main()
