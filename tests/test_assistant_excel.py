from __future__ import annotations

import io
import shutil
import tempfile
import unittest
from pathlib import Path

import openpyxl

from src.excel_ai.store import ExcelStore


class AssistantExcelIteratorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="assistant_excel_"))
        self.store = ExcelStore(self.tmp_dir / "store")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_xlsx_iterator_reads_all_rows_with_original_coordinates(self) -> None:
        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.title = "Data"
        sheet.append(["Month", "Usage"])
        for index in range(501):
            if index == 2:
                sheet.append([None, None])
            sheet.append([f"M{index}", index])
        buffer = io.BytesIO()
        workbook.save(buffer)
        workbook.close()
        stored = self.store.save_upload(buffer.getvalue(), "large.xlsx")

        rows = list(self.store.iter_sheet_rows(stored))

        self.assertEqual(len(rows), 501)
        self.assertEqual(rows[0], ("Data", 2, {"Month": "M0", "Usage": 0}))
        self.assertEqual(rows[2][1], 5)
        self.assertEqual(rows[-1][1], 503)

    def test_csv_iterator_preserves_record_numbers_and_skips_empty_records(self) -> None:
        data = "Month,Usage\nM0,0\n,\nM2,2\n"
        stored = self.store.save_upload(data.encode("utf-8"), "usage.csv")

        rows = list(self.store.iter_sheet_rows(stored))

        self.assertEqual(
            rows,
            [
                ("Sheet1", 2, {"Month": "M0", "Usage": "0"}),
                ("Sheet1", 4, {"Month": "M2", "Usage": "2"}),
            ],
        )

    def test_xlsx_iterator_uses_each_sheet_name(self) -> None:
        workbook = openpyxl.Workbook()
        first = workbook.active
        first.title = "January"
        first.append(["Usage"])
        first.append([12])
        second = workbook.create_sheet("February")
        second.append(["Usage"])
        second.append([18])
        buffer = io.BytesIO()
        workbook.save(buffer)
        workbook.close()
        stored = self.store.save_upload(buffer.getvalue(), "months.xlsx")

        rows = list(self.store.iter_sheet_rows(stored))

        self.assertEqual([row[0] for row in rows], ["January", "February"])
        self.assertEqual([row[2]["Usage"] for row in rows], [12, 18])

    def test_duplicate_headers_keep_each_column_value_for_csv_and_xlsx(self) -> None:
        csv_file = self.store.save_upload(
            b"Usage,Usage\n12,18\n",
            "duplicate.csv",
        )
        csv_row = list(self.store.iter_sheet_rows(csv_file))[0][2]

        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.append(["Usage", "Usage"])
        sheet.append([12, 18])
        buffer = io.BytesIO()
        workbook.save(buffer)
        workbook.close()
        xlsx_file = self.store.save_upload(buffer.getvalue(), "duplicate.xlsx")
        xlsx_row = list(self.store.iter_sheet_rows(xlsx_file))[0][2]

        expected = {"Usage (column 1)": 12, "Usage (column 2)": 18}
        self.assertEqual(csv_row, {"Usage (column 1)": "12", "Usage (column 2)": "18"})
        self.assertEqual(xlsx_row, expected)


if __name__ == "__main__":
    unittest.main()
