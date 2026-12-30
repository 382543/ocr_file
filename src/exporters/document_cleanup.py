"""Remove one document from generated exports, restoring them if deletion fails."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import openpyxl


@contextmanager
def _move_aside(path: Path) -> Iterator[None]:
    # Keep the original on the same volume until the database commit succeeds.
    with TemporaryDirectory(dir=path.parent, prefix=".delete-") as folder:
        backup = path.replace(Path(folder) / path.name)
        try:
            yield
        except BaseException:
            backup.replace(path)
            raise


@contextmanager
def remove_document_exports(
    file_hash: str, workbook_path: Path, files_dir: Path
) -> Iterator[None]:
    """Match the full hash even when two uploads have the same filename."""
    with ExitStack() as originals:
        if workbook_path.is_file():
            workbook = openpyxl.load_workbook(workbook_path)
            try:
                changed = False
                for sheet in workbook:
                    headers = [cell.value for cell in sheet[1]]
                    if "file_hash" not in headers:
                        continue
                    column = headers.index("file_hash") + 1
                    for row in range(sheet.max_row, 1, -1):
                        if sheet.cell(row, column).value == file_hash:
                            sheet.delete_rows(row)
                            changed = True
                if changed:
                    originals.enter_context(_move_aside(workbook_path))
                    workbook.save(workbook_path)
            finally:
                workbook.close()

        for path in files_dir.glob("*.csv"):
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.reader(stream))
            if not rows or "file_hash" not in rows[0]:
                continue
            column = rows[0].index("file_hash")
            kept = [row for row in rows if len(row) <= column or row[column] != file_hash]
            if len(kept) != len(rows):
                originals.enter_context(_move_aside(path))
                with path.open("w", encoding="utf-8", newline="") as stream:
                    csv.writer(stream).writerows(kept)

        for path in files_dir.glob(f"*/*_{file_hash[:8]}.json"):
            if json.loads(path.read_text(encoding="utf-8")).get("file_hash") == file_hash:
                originals.enter_context(_move_aside(path))

        yield
