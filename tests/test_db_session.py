from __future__ import annotations

import os
import unittest

from sqlalchemy import inspect
from sqlalchemy.dialects import mysql
from sqlalchemy.schema import CreateTable

from src.db.orm import Base
from src.db.session import create_db_engine, init_db

MYSQL_TEST_DATABASE_URL = os.getenv("MYSQL_TEST_DATABASE_URL")


class DatabaseDialectTests(unittest.TestCase):
    def test_mysql_url_creates_mysql_engine_without_connecting(self) -> None:
        engine = create_db_engine(
            "mysql+pymysql://test_user:test_password@127.0.0.1:3306/test_db"
        )
        try:
            self.assertEqual(engine.dialect.name, "mysql")
            self.assertEqual(engine.dialect.driver, "pymysql")
        finally:
            engine.dispose()

    def test_all_orm_tables_compile_for_mysql(self) -> None:
        dialect = mysql.dialect()
        for table in Base.metadata.sorted_tables:
            with self.subTest(table=table.name):
                str(CreateTable(table).compile(dialect=dialect))

    @unittest.skipUnless(
        MYSQL_TEST_DATABASE_URL,
        "Set MYSQL_TEST_DATABASE_URL to run the live MySQL integration check.",
    )
    def test_mysql_connection_and_schema_creation(self) -> None:
        url = MYSQL_TEST_DATABASE_URL
        if not url:
            self.skipTest("MYSQL_TEST_DATABASE_URL is not configured.")
        engine = create_db_engine(url)
        try:
            init_db(engine)
            with engine.connect() as connection:
                self.assertEqual(connection.exec_driver_sql("SELECT 1").scalar_one(), 1)
            self.assertIn("documents", inspect(engine).get_table_names())
        finally:
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
