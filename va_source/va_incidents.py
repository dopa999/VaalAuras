"""Bounded, local reports for observable runtime failures."""

from contextlib import suppress
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import threading
import time
from uuid import uuid4

if os.name == "nt":
    import msvcrt
else:
    import fcntl


def _lock_session_file(file, *, wait):
    if os.name == "nt":
        msvcrt.locking(file.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
    else:
        fcntl.flock(file, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)


class IncidentLog:
    def __init__(self, log_dir, app_version):
        self._root = Path(log_dir) / "incidents"
        self._session_name = datetime.now().strftime("session-%H%M-%d%m%Y")
        self.directory = None
        self._owner_file = None
        self._closed = False
        try:
            self.directory = self._create_session_directory()
        except OSError:
            pass
        self.app_version = app_version
        self.session = uuid4().hex
        self._lock = threading.Lock()
        self._last_report = {}
        self._overlay_since = {}
        self.next_overlay_check = 0.0

    def _create_session_directory(self):
        locks = self._root / ".locks"
        locks.mkdir(parents=True, exist_ok=True)
        # Serialize folder reuse while each launch holds its own lock until exit.
        with (locks / "startup.lock").open("a+b") as startup:
            _lock_session_file(startup, wait=True)
            for previous in self._root.glob("session-*"):
                if (not re.fullmatch(r"session-\d{4}-\d{8}(?:-\d+)?", previous.name)
                        or previous.is_symlink() or previous.is_junction()):
                    continue
                owner_path = locks / previous.name
                try:
                    with owner_path.open("r+b") as owner:
                        _lock_session_file(owner, wait=False)
                except FileNotFoundError:
                    pass
                except OSError:
                    continue
                with suppress(OSError):
                    previous.rmdir()
                with suppress(OSError):
                    owner_path.unlink(missing_ok=True)

            directory = self._root / self._session_name
            suffix = 2
            while directory.exists() or directory.is_symlink():
                directory = self._root / f"{self._session_name}-{suffix}"
                suffix += 1
            owner = (locks / directory.name).open("a+b")
            try:
                _lock_session_file(owner, wait=False)
                directory.mkdir()
            except OSError:
                owner.close()
                raise
            self._owner_file = owner
            return directory

    def close(self):
        with self._lock:
            self._closed = True
            if self._owner_file is not None:
                self._owner_file.close()
                self._owner_file = None

    def record(self, kind, *, target=None, **details):
        with self._lock:
            if self._closed:
                return
            key = kind, target
            now = time.monotonic()
            if now - self._last_report.get(key, float("-inf")) < 60:
                return
            utc = datetime.now(timezone.utc)
            record = {"kind": kind, "utc": utc.isoformat(), "app_version": self.app_version,
                      "session": self.session, "target": target, "details": details}
            temp_path = None
            try:
                if self.directory is None:
                    self.directory = self._create_session_directory()
                path = self.directory / f"incident-{utc:%Y%m%dT%H%M%S%f}-{uuid4().hex}.json"
                with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.directory,
                                        suffix=".tmp", delete=False) as output:
                    temp_path = Path(output.name)
                    json.dump(record, output, indent=2)
                    output.write("\n")
                temp_path.replace(path)
                temp_path = None
                self._last_report[key] = now
                reports = list(self._root.glob("incident-*.json"))
                reports.extend(self._root.glob("session-*/incident-*.json"))
                for old in sorted(reports, key=lambda report: report.name, reverse=True)[50:]:
                    old.unlink(missing_ok=True)
            except OSError:
                pass
            finally:
                if temp_path is not None:
                    with suppress(OSError):
                        temp_path.unlink(missing_ok=True)

    def observe_overlay(self, now, missing):
        self._overlay_since = {
            issue: self._overlay_since.get(issue, now) for issue in missing
        }
        for (kind, target), since in self._overlay_since.items():
            if since is not None and now - since >= 1.0:
                self.record(kind, target=target, duration_s=round(now - since, 2))
                self._overlay_since[kind, target] = None


class ResourceOcrIncidents:
    """Require repeated failed reads in consecutive five-second samples."""

    def __init__(self):
        self.reset()

    def reset(self, now=float("-inf")):
        self.previous = {}
        self.reported = set()
        self.reset_at = now

    def observe(self, now, outcomes):
        if now - self.reset_at < 5.0:
            return {}
        bad = {}
        for name, counts in outcomes.items():
            failed = counts.get("no_valid_pair", 0)
            total = (failed + counts.get("accepted", 0) + counts.get("pending_confirmation", 0)
                     + counts.get("reused", 0))
            if failed >= 5 and failed * 5 >= total * 4:
                bad[name] = failed, total
        self.reported.intersection_update(bad)
        reports = {}
        for name in (bad.keys() & self.previous.keys()) - self.reported:
            failed, total = bad[name]
            previous_failed, previous_total = self.previous[name]
            reports[name] = failed + previous_failed, total + previous_total
        self.reported.update(reports)
        self.previous = bad
        return reports
