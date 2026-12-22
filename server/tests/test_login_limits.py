import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event
from time import time
from unittest.mock import patch

from fastapi.testclient import TestClient

from server.app.main import create_app
from server.app.migrations import run_migrations
from server.tests.test_caption_soft_delete import _make_settings

LOGIN = "/api/auth/login"
WRONG = {"password": "incorrect"}


class LoginLimitsTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.settings = _make_settings(root)
        self.correct = {"password": self.settings.password}
        self.enterContext(patch("server.app.main.TaskWorker", autospec=True))
        self.clock = self.enterContext(patch("server.app.services.login_limits.time", return_value=1_800_000_000.0))

    def client(self, port=50000):
        return TestClient(create_app(self.settings), client=("192.0.2.1", port))

    def assert_limited(self, response, seconds):
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers["Retry-After"], str(seconds))
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertNotIn("set-cookie", response.headers)

    def fail_twice(self, client):
        for _ in range(2):
            self.assertEqual(client.post(LOGIN, json=WRONG).status_code, 401)

    def test_escalates_every_three_failures_and_blocked_requests_do_not_extend_lock(self):
        with self.client() as client:
            for duration in (300, 1800, 18000, 86400, 86400):
                self.fail_twice(client)
                self.assert_limited(client.post(LOGIN, json=WRONG), duration)
                self.clock.return_value += duration - 1
                self.assert_limited(client.post(LOGIN, json=self.correct), 1)
                self.clock.return_value += 1
            self.assertEqual(client.post(LOGIN, json=self.correct).status_code, 200)

    def test_restart_preserves_failures_and_lock_until_success_resets_both_count_and_level(self):
        with self.client() as client:
            self.fail_twice(client)
        with self.client(port=50001) as client:
            self.assert_limited(client.post(LOGIN, json=WRONG), 300)
        self.clock.return_value += 60
        with self.client(port=50002) as client:
            self.assert_limited(client.post(LOGIN, json=self.correct), 240)
            self.clock.return_value += 240
            self.fail_twice(client)
            self.assertEqual(client.post(LOGIN, json=self.correct).status_code, 200)
            self.fail_twice(client)
            self.assert_limited(client.post(LOGIN, json=WRONG), 300)

    def test_account_shares_failures_lock_and_reset_across_ips_and_keeps_existing_sessions(self):
        with self.client() as first, closing(TestClient(first.app, client=("192.0.2.2", 50000))) as second:
            for device in (first, second):
                self.assertEqual(device.post(LOGIN, json=self.correct).status_code, 200)
            self.fail_twice(first)
            self.assert_limited(second.post(LOGIN, json=WRONG), 300)
            for device in (first, second):
                self.assert_limited(device.post(LOGIN, json=self.correct), 300)
                self.assertEqual(device.get("/api/auth/me").status_code, 200)
            self.clock.return_value += 300
            self.fail_twice(first)
            self.assertEqual(second.post(LOGIN, json=self.correct).status_code, 200)
            self.fail_twice(first)
            self.assert_limited(first.post(LOGIN, json=WRONG), 300)

    def test_limit_service_keeps_different_account_ids_separate(self):
        with self.client() as client:
            limits = client.app.state.login_limits
            self.fail_twice(client)
            self.assert_limited(client.post(LOGIN, json=WRONG), 300)
            self.assertTrue(limits.verify("other-account", lambda: True).authenticated)
            self.assert_limited(client.post(LOGIN, json=self.correct), 300)

    def test_simultaneous_submissions_are_rejected_without_counting_or_checking_them(self):
        entered, release = Event(), Event()

        def pause_check(*_):
            entered.set()
            self.assertTrue(release.wait(10))
            return False

        with self.client() as first, closing(TestClient(first.app, client=("192.0.2.2", 50001))) as second:
            with ThreadPoolExecutor(max_workers=1) as pool, patch(
                "server.app.controllers.auth.secret_matches", side_effect=pause_check
            ) as check:
                pending = pool.submit(first.post, LOGIN, json=WRONG)
                try:
                    self.assertTrue(entered.wait(5))
                    for device in (first, second):
                        self.assert_limited(device.post(LOGIN, json=self.correct), 1)
                finally:
                    release.set()
                self.assertEqual(pending.result().status_code, 401)
                check.assert_called_once()
            self.assertEqual(first.post(LOGIN, json=WRONG).status_code, 401)
            self.assert_limited(first.post(LOGIN, json=WRONG), 300)
            self.assert_limited(second.post(LOGIN, json=self.correct), 300)

    def test_idle_reset_is_measured_from_unlock(self):
        with self.client() as client:
            self.fail_twice(client)
            self.assert_limited(client.post(LOGIN, json=WRONG), 300)
            self.clock.return_value += 300 + 86400
            self.fail_twice(client)
            self.assert_limited(client.post(LOGIN, json=WRONG), 300)

    def test_upgrade_merges_live_failures_and_preserves_the_longest_existing_lock(self):
        now = self.clock.return_value = int(time())
        run_migrations(self.settings.db_path)
        with closing(sqlite3.connect(self.settings.db_path)) as db, db:
            db.execute("DELETE FROM schema_migration WHERE name = '0010_login_limit_accounts'")
            db.execute("""CREATE TABLE login_limits (
                client_ip TEXT PRIMARY KEY, failures INTEGER, locked_until REAL, expires_at REAL
            )""")
            db.executemany("INSERT INTO login_limits VALUES (?, ?, ?, ?)", [
                ("192.0.2.3", 3, now + 60, now + 86460),
                ("192.0.2.4", 3, now + 120, now + 86520),
                ("192.0.2.5", 6, now - 90000, now - 3600),
            ])
        with self.client() as client:
            self.assert_limited(client.post(LOGIN, json=self.correct), 120)
        with self.client() as client:
            self.clock.return_value += 120
            self.fail_twice(client)
            self.assert_limited(client.post(LOGIN, json=WRONG), 18000)
        with closing(sqlite3.connect(self.settings.db_path)) as db:
            self.assertEqual(db.execute("SELECT account_id, failures FROM login_limits").fetchall(), [("admin", 9)])

    def test_failed_store_does_not_allow_login_or_leave_verification_busy(self):
        with self.client() as client:
            with patch.object(client.app.state.login_limits, "_database", side_effect=sqlite3.OperationalError):
                response = client.post(LOGIN, json=self.correct)
                self.assertEqual(response.status_code, 503)
                self.assertNotIn("set-cookie", response.headers)
            self.assertEqual(client.post(LOGIN, json=self.correct).status_code, 200)

    def test_locked_account_is_rejected_without_checking_password_or_taking_a_write_lock(self):
        with self.client() as client, closing(sqlite3.connect(self.settings.db_path)) as writer:
            self.fail_twice(client)
            self.assert_limited(client.post(LOGIN, json=WRONG), 300)
            self.clock.return_value += 0.75
            writer.execute("BEGIN IMMEDIATE")
            client.app.state.login_limits.timeout = 0
            with patch("server.app.controllers.auth.secret_matches") as check:
                self.assert_limited(client.post(LOGIN, json=self.correct), 300)
                check.assert_not_called()
