from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from rankbounds_nvme.corpus import (
    assert_training_only,
    load_screening_corpus,
    validate_split_config,
)


class CorpusTests(unittest.TestCase):
    def _write(self, root: Path) -> Path:
        rows = [
            {
                "sequence_id": "a",
                "prompt_domain": "x",
                "prompt_text": "p",
                "continuation_text": "c",
                "split": "train",
            },
            {
                "sequence_id": "b",
                "prompt_domain": "x",
                "prompt_text": "p",
                "continuation_text": "c",
                "split": "validation",
            },
            {
                "sequence_id": "c",
                "prompt_domain": "x",
                "prompt_text": "p",
                "continuation_text": "c",
                "split": "test",
            },
        ]
        path = root / "corpus.jsonl"
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )
        return path

    def test_whole_sequence_split_contract_and_training_guard(self):
        with tempfile.TemporaryDirectory() as raw:
            records = load_screening_corpus(self._write(Path(raw)))
            validate_split_config(
                records,
                {"train": ["a"], "validation": ["b"], "test": ["c"]},
            )
            assert_training_only(["a"], records)
            with self.assertRaisesRegex(ValueError, "leakage"):
                assert_training_only(["a", "c"], records)

    def test_duplicate_sequence_rejected(self):
        with tempfile.TemporaryDirectory() as raw:
            path = self._write(Path(raw))
            first = path.read_text(encoding="utf-8").splitlines()[0]
            with path.open("a", encoding="utf-8") as stream:
                stream.write(first + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_screening_corpus(path)


if __name__ == "__main__":
    unittest.main()

