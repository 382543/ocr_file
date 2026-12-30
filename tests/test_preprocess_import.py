from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path


class PreprocessingImportTests(unittest.TestCase):
    def test_preprocessing_module_imports_successfully(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "-c", "import src.ocr.preprocess"],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
