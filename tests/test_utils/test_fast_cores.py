"""Pipeline processes opt out of Windows' efficiency mode (2026-12-25: three workers shared the four slow cores, the fast ones idle)."""
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from src.utils.fast_cores import throttling, use_fast_cores

ROOT = Path(__file__).resolve().parents[2]
windows = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")


@windows
def test_a_process_opts_out_of_efficiency_mode():
    assert use_fast_cores() is True
    assert throttling() == (1, 0)      # speed throttling is under our control, and off


@windows
def test_a_worker_opts_out_when_it_starts():
    with ProcessPoolExecutor(1, initializer=use_fast_cores) as pool:
        assert pool.submit(throttling).result() == (1, 0)


@windows
def test_a_started_program_can_be_opted_out():
    proc = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    try:
        assert use_fast_cores(proc.pid) is True and throttling(proc.pid) == (1, 0)
    finally:
        proc.communicate(b"\n")


def test_a_process_that_is_gone_is_no_error():
    assert use_fast_cores(2 ** 31 - 4) is False


@pytest.mark.parametrize("path", ["src/data_collection/stream_extract.py", "scripts/extract_states.py",
                                  "scripts/clean_states.py", "scripts/read_units.py", "scripts/infer_unit_labels.py"])
def test_every_worker_pool_of_the_pipeline_opts_out(path):
    text = (ROOT / path).read_text(encoding="utf-8")
    pools = re.findall(r"ProcessPoolExecutor\(.*", text)
    assert pools and all("initializer=use_fast_cores" in p for p in pools)
