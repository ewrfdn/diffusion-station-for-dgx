"""Merge unexpired per-IP failures for the workbench's single administrator."""

from time import time


def up(migrator, db):
    if not db.table_exists("login_limits"):
        return
    if not any(column.name == "client_ip" for column in db.get_columns("login_limits")):
        return

    db.execute_sql("ALTER TABLE login_limits RENAME COLUMN client_ip TO account_id")
    db.execute_sql(
        """INSERT INTO login_limits (account_id, failures, locked_until, expires_at)
           SELECT 'admin', SUM(failures), MAX(locked_until), MAX(expires_at)
           FROM login_limits WHERE expires_at > ?
           HAVING COUNT(*) > 0""",
        (time(),),
    )
    db.execute_sql("DELETE FROM login_limits WHERE account_id <> 'admin'")
