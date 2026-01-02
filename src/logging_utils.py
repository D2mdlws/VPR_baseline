"""
Lightweight run logging helpers.

Goal: when running long scripts over SSH, always persist a readable log file
under the repo's `logs/` directory, while still printing to the console.

We intentionally avoid tee-ing stderr by default to prevent massive tqdm progress
bars from flooding log files (tqdm writes to stderr by default).
"""

from __future__ import annotations

import atexit
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, TextIO


@dataclass(frozen=True)
class RunLog:
    path: Path


class TeeStream:
    def __init__(self, stream: TextIO, log_file: TextIO):
        self._stream = stream
        self._log_file = log_file

    def write(self, data: str) -> int:
        written = self._stream.write(data)
        self._log_file.write(data)
        return written

    def flush(self) -> None:
        self._stream.flush()
        try:
            self._log_file.flush()
        except ValueError:
            # Can happen at interpreter shutdown if the atexit hook closed the file
            # but Python still tries to flush sys.stdout/sys.stderr.
            pass

    def isatty(self) -> bool:
        try:
            return bool(self._stream.isatty())
        except Exception:
            return False

    @property
    def encoding(self) -> str:
        return getattr(self._stream, "encoding", "utf-8")


_ACTIVE_LOG: Optional[RunLog] = None


def setup_stdout_logging(
    *,
    log_dir: Path,
    run_name: str,
    timestamp: Optional[str] = None,
    tee_stderr: bool = False,
) -> RunLog:
    """
    Tee stdout (and optionally stderr) into a timestamped log file under log_dir.
    Returns the created log file path.
    """
    global _ACTIVE_LOG
    if _ACTIVE_LOG is not None:
        return _ACTIVE_LOG

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    if timestamp is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in run_name)
    log_path = log_dir / f"{safe_name}_{timestamp}.log"
    log_fp = open(log_path, "a", encoding="utf-8", buffering=1)

    original_stdout = sys.stdout
    sys.stdout = TeeStream(original_stdout, log_fp)

    original_stderr = sys.stderr
    if tee_stderr:
        sys.stderr = TeeStream(original_stderr, log_fp)

    def _close() -> None:
        # Restore streams first, otherwise Python may try to flush the TeeStream
        # after the file has been closed (and raise ValueError).
        try:
            sys.stdout = original_stdout
            if tee_stderr:
                sys.stderr = original_stderr
        except Exception:
            pass

        try:
            log_fp.flush()
        finally:
            log_fp.close()

    atexit.register(_close)

    def _excepthook(exc_type, exc, tb) -> None:
        try:
            log_fp.write("".join(traceback.format_exception(exc_type, exc, tb)))
            log_fp.flush()
        finally:
            sys.__excepthook__(exc_type, exc, tb)

    sys.excepthook = _excepthook

    _ACTIVE_LOG = RunLog(path=log_path)
    return _ACTIVE_LOG
