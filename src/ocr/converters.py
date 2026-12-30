from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Literal


class DocumentConversionError(ValueError):
    """Raised when a local document conversion cannot be completed."""


class ConverterUnavailableError(DocumentConversionError):
    """The required converter is not installed or cannot be found."""


def find_converter(name: Literal["soffice", "ebook-convert"]) -> str | None:
    """Find a converter even when its Windows installer did not update PATH."""
    executable = shutil.which(name)
    if executable or sys.platform != "win32":
        return executable
    relative_path = {
        "soffice": "LibreOffice/program/soffice.exe",
        "ebook-convert": "Calibre2/ebook-convert.exe",
    }[name]
    for variable in ("ProgramFiles", "ProgramFiles(x86)"):
        folder = os.environ.get(variable)
        if folder:
            path = Path(folder) / relative_path
            if path.is_file():
                return str(path)
    return None


def _validated_suffix(suffix: str, *, name: str) -> str:
    if not re.fullmatch(r"\.[A-Za-z0-9]+", suffix):
        raise DocumentConversionError(
            f"Invalid {name} {suffix!r}; expected a dot followed by an extension."
        )
    return suffix


def convert_document_bytes(
    raw_bytes: bytes,
    *,
    source_suffix: str,
    output_suffix: str,
    converter: Literal["libreoffice", "calibre"],
    timeout_seconds: int = 120,
) -> bytes:
    source_suffix = _validated_suffix(source_suffix, name="source suffix")
    output_suffix = _validated_suffix(output_suffix, name="output suffix")

    if converter == "libreoffice":
        executable_name = "soffice"
        application = "LibreOffice"
    elif converter == "calibre":
        executable_name = "ebook-convert"
        application = "Calibre"
    else:
        raise DocumentConversionError(f"Unsupported document converter: {converter!r}")

    executable = find_converter(executable_name)
    if executable is None:
        raise ConverterUnavailableError(
            f"{application} is required to convert {source_suffix} documents "
            f"({executable_name} was not found)."
        )

    try:
        with tempfile.TemporaryDirectory() as temporary_directory:
            input_path = Path(temporary_directory) / f"input{source_suffix}"
            output_path = Path(temporary_directory) / f"input{output_suffix}"
            input_path.write_bytes(raw_bytes)

            if converter == "libreoffice":
                # Keep uploads separate from the user's open windows and other conversions.
                profile = (Path(temporary_directory) / "profile").as_uri()
                arguments = [
                    executable,
                    "--headless",
                    "--convert-to",
                    output_suffix[1:],
                    "--outdir",
                    temporary_directory,
                    f"-env:UserInstallation={profile}",
                    str(input_path),
                ]
            else:
                arguments = [executable, str(input_path), str(output_path)]

            try:
                result = subprocess.run(
                    arguments,
                    shell=False,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                )
            except subprocess.TimeoutExpired as error:
                raise DocumentConversionError(
                    f"{application} conversion of {source_suffix} timed out "
                    f"after {timeout_seconds} seconds."
                ) from error

            if result.returncode != 0:
                details = (result.stderr or result.stdout or "").strip()
                message = (
                    f"{application} failed to convert {source_suffix} "
                    f"(exit status {result.returncode})"
                )
                if details:
                    message = f"{message}: {details}"
                raise DocumentConversionError(message)

            if not output_path.is_file():
                raise DocumentConversionError(
                    f"{application} did not create the expected {output_suffix} output "
                    f"for {source_suffix}."
                )

            converted_bytes = output_path.read_bytes()
            if not converted_bytes:
                raise DocumentConversionError(
                    f"{application} created an empty {output_suffix} output "
                    f"for {source_suffix}."
                )

            return converted_bytes
    except OSError as error:
        raise DocumentConversionError(
            f"{application} could not convert {source_suffix}: {error}"
        ) from error
