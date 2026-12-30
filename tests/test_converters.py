from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.ocr.converters import DocumentConversionError, convert_document_bytes


_REAL_TEMPORARY_DIRECTORY = tempfile.TemporaryDirectory


class DocumentConverterTests(unittest.TestCase):
    def test_invalid_suffixes_are_rejected(self) -> None:
        for source_suffix, output_suffix in (
            ("..\\outside", ".pdf"),
            (".doc", ".pdf;--headless"),
        ):
            with self.subTest(source_suffix=source_suffix, output_suffix=output_suffix):
                with self.assertRaisesRegex(DocumentConversionError, "Invalid"):
                    convert_document_bytes(
                        b"document",
                        source_suffix=source_suffix,
                        output_suffix=output_suffix,
                        converter="libreoffice",
                    )

    def test_windows_converter_discovery_without_path_changes(self) -> None:
        from src.ocr import converters

        with tempfile.TemporaryDirectory() as folder, patch.dict(
            os.environ, {"ProgramFiles": folder, "PATH": ""}
        ), patch.object(converters.sys, "platform", "win32"):
            for tool, location in (
                ("soffice", "LibreOffice/program/soffice.exe"),
                ("ebook-convert", "Calibre2/ebook-convert.exe"),
            ):
                with self.subTest(tool=tool):
                    executable = Path(folder) / location
                    executable.parent.mkdir(parents=True)
                    executable.touch()
                    self.assertEqual(converters.find_converter(tool), str(executable))

    @patch("src.ocr.converters.find_converter", return_value=None)
    def test_missing_converter_names_required_application_and_source_format(
        self, _which: object
    ) -> None:
        with self.assertRaisesRegex(DocumentConversionError, "LibreOffice.*\\.doc"):
            convert_document_bytes(
                b"document",
                source_suffix=".doc",
                output_suffix=".pdf",
                converter="libreoffice",
            )

    def _track_temporary_directories(self) -> list[Path]:
        directories: list[Path] = []

        def create_temporary_directory() -> tempfile.TemporaryDirectory:
            directory = _REAL_TEMPORARY_DIRECTORY()
            directories.append(Path(directory.name))
            return directory

        temporary_directory_patch = patch(
            "src.ocr.converters.tempfile.TemporaryDirectory",
            side_effect=create_temporary_directory,
        )
        temporary_directory_patch.start()
        self.addCleanup(temporary_directory_patch.stop)
        return directories

    def test_libreoffice_uses_safe_argument_list_and_returns_output_bytes(self) -> None:
        temporary_directories = self._track_temporary_directories()

        def run_converter(arguments: list[str], **kwargs: object) -> subprocess.CompletedProcess:
            input_path = Path(arguments[-1])
            self.assertEqual(input_path.name, "input.doc")
            self.assertEqual(input_path.read_bytes(), b"document")
            self.assertEqual(arguments[:4], ["C:\\tools\\soffice.exe", "--headless", "--convert-to", "pdf"])
            self.assertEqual(arguments[4], "--outdir")
            output_path = Path(arguments[5]) / "input.pdf"
            self.assertTrue(output_path.parent.is_dir())
            output_path.write_bytes(b"converted")
            return subprocess.CompletedProcess(arguments, 0, stdout="", stderr="")

        with patch(
            "src.ocr.converters.shutil.which", return_value="C:\\tools\\soffice.exe"
        ), patch("src.ocr.converters.subprocess.run", side_effect=run_converter) as run:
            converted = convert_document_bytes(
                b"document",
                source_suffix=".doc",
                output_suffix=".pdf",
                converter="libreoffice",
                timeout_seconds=37,
            )

        self.assertEqual(converted, b"converted")
        arguments, kwargs = run.call_args
        self.assertEqual(
            arguments[0],
            [
                "C:\\tools\\soffice.exe",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(temporary_directories[0]),
                "-env:UserInstallation=" + (temporary_directories[0] / "profile").as_uri(),
                str(temporary_directories[0] / "input.doc"),
            ],
        )
        self.assertEqual(kwargs, {
            "shell": False,
            "check": False,
            "capture_output": True,
            "text": True,
            "timeout": 37,
        })
        self.assertFalse(temporary_directories[0].exists())

    def test_calibre_uses_input_and_output_paths(self) -> None:
        temporary_directories = self._track_temporary_directories()

        def run_converter(arguments: list[str], **kwargs: object) -> subprocess.CompletedProcess:
            input_path = Path(arguments[1])
            output_path = Path(arguments[2])
            self.assertEqual(input_path.name, "input.mobi")
            self.assertEqual(input_path.read_bytes(), b"book")
            self.assertEqual(output_path, input_path.with_suffix(".epub"))
            output_path.write_bytes(b"epub")
            return subprocess.CompletedProcess(arguments, 0, stdout="", stderr="")

        with patch(
            "src.ocr.converters.shutil.which", return_value="C:\\tools\\ebook-convert.exe"
        ), patch("src.ocr.converters.subprocess.run", side_effect=run_converter) as run:
            converted = convert_document_bytes(
                b"book",
                source_suffix=".mobi",
                output_suffix=".epub",
                converter="calibre",
            )

        self.assertEqual(converted, b"epub")
        arguments, kwargs = run.call_args
        self.assertEqual(
            arguments[0],
            [
                "C:\\tools\\ebook-convert.exe",
                str(temporary_directories[0] / "input.mobi"),
                str(temporary_directories[0] / "input.epub"),
            ],
        )
        self.assertEqual(
            kwargs,
            {
                "shell": False,
                "check": False,
                "capture_output": True,
                "text": True,
                "timeout": 120,
            },
        )
        self.assertFalse(temporary_directories[0].exists())

    def test_timeout_raises_conversion_error_and_removes_temporary_directory(self) -> None:
        temporary_directories = self._track_temporary_directories()
        timeout = subprocess.TimeoutExpired(cmd="converter", timeout=5)

        with patch(
            "src.ocr.converters.shutil.which", return_value="soffice"
        ), patch("src.ocr.converters.subprocess.run", side_effect=timeout):
            with self.assertRaisesRegex(DocumentConversionError, "timed out"):
                convert_document_bytes(
                    b"document",
                    source_suffix=".rtf",
                    output_suffix=".pdf",
                    converter="libreoffice",
                    timeout_seconds=5,
                )

        self.assertFalse(temporary_directories[0].exists())

    def test_nonzero_exit_raises_conversion_error_and_removes_temporary_directory(self) -> None:
        temporary_directories = self._track_temporary_directories()

        with patch(
            "src.ocr.converters.shutil.which", return_value="soffice"
        ), patch(
            "src.ocr.converters.subprocess.run",
            return_value=subprocess.CompletedProcess(
                ["soffice"], 1, stdout="", stderr="conversion failed"
            ),
        ):
            with self.assertRaisesRegex(DocumentConversionError, "conversion failed"):
                convert_document_bytes(
                    b"document",
                    source_suffix=".doc",
                    output_suffix=".pdf",
                    converter="libreoffice",
                )

        self.assertFalse(temporary_directories[0].exists())

    def test_missing_output_raises_conversion_error_and_removes_temporary_directory(self) -> None:
        temporary_directories = self._track_temporary_directories()

        with patch(
            "src.ocr.converters.shutil.which", return_value="ebook-convert"
        ), patch(
            "src.ocr.converters.subprocess.run",
            return_value=subprocess.CompletedProcess(
                ["ebook-convert"], 0, stdout="", stderr=""
            ),
        ):
            with self.assertRaisesRegex(DocumentConversionError, "did not create"):
                convert_document_bytes(
                    b"book",
                    source_suffix=".mobi",
                    output_suffix=".epub",
                    converter="calibre",
                )

        self.assertFalse(temporary_directories[0].exists())

    def test_empty_output_raises_conversion_error(self) -> None:
        temporary_directories = self._track_temporary_directories()

        def run_converter(arguments: list[str], **kwargs: object) -> subprocess.CompletedProcess:
            Path(arguments[2]).write_bytes(b"")
            return subprocess.CompletedProcess(arguments, 0, stdout="", stderr="")

        with patch(
            "src.ocr.converters.shutil.which", return_value="ebook-convert"
        ), patch("src.ocr.converters.subprocess.run", side_effect=run_converter):
            with self.assertRaisesRegex(DocumentConversionError, "empty"):
                convert_document_bytes(
                    b"book",
                    source_suffix=".mobi",
                    output_suffix=".epub",
                    converter="calibre",
                )

        self.assertFalse(temporary_directories[0].exists())

    def test_os_error_raises_conversion_error(self) -> None:
        with patch(
            "src.ocr.converters.shutil.which", return_value="soffice"
        ), patch(
            "src.ocr.converters.subprocess.run", side_effect=OSError("cannot execute")
        ):
            with self.assertRaisesRegex(DocumentConversionError, "cannot execute"):
                convert_document_bytes(
                    b"document",
                    source_suffix=".doc",
                    output_suffix=".pdf",
                    converter="libreoffice",
                )


if __name__ == "__main__":
    unittest.main()
