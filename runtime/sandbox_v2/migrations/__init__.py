"""Physical SQLite migrations for the V5 memory store."""

import sqlite3

from .._contracts.sqlite_migrations_py import SqliteMigrationError


def execute_all(conn, statements, parameters=(), *, many=False):
    """Keep each conditional upgrade and parameterized backfill atomic."""
    if not isinstance(statements, tuple):
        raise SqliteMigrationError("INVALID_STATEMENTS")
    for statement in statements:
        if not sqlite3.complete_statement(statement):
            raise SqliteMigrationError("INCOMPLETE_STATEMENT")
        if many:
            conn.executemany(statement, parameters)
        else:
            conn.execute(statement, parameters)
