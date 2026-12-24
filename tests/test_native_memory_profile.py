"""RSS evidence checks use actual worker reports, never launcher sampling."""

import os
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import profile_native_memory as memory  # noqa: E402 - import after tool-path/optional-dependency setup


def test_worker_self_report_peak_and_phase_pid_are_consistent():
    pid = os.getpid() + 1000
    worker = {
        "pid": pid,
        "full_source_nifti_loaded": False,
        "snapshots": [{"pid": pid, "rss_bytes": 20, "lifetime_peak_rss_bytes": 30}],
    }
    footer = {"pid": pid, "rss_bytes": 25, "lifetime_peak_rss_bytes": 35}
    assert memory.validate_worker(worker, footer) == 35
    footer["pid"] = pid + 1
    with pytest.raises(ValueError, match="PID mismatch"):
        memory.validate_worker(worker, footer)


def test_setup_or_invalid_peak_cannot_be_misrepresented_as_phase_evidence():
    pid = os.getpid() + 1000
    worker = {
        "pid": pid,
        "full_source_nifti_loaded": True,
        "snapshots": [{"pid": pid, "rss_bytes": 20, "lifetime_peak_rss_bytes": 30}],
    }
    footer = {"pid": pid, "rss_bytes": 25, "lifetime_peak_rss_bytes": 35}
    with pytest.raises(ValueError, match="Full-volume"):
        memory.validate_worker(worker, footer)
    worker["full_source_nifti_loaded"] = False
    footer["lifetime_peak_rss_bytes"] = 10
    with pytest.raises(ValueError, match="Invalid own-process"):
        memory.validate_worker(worker, footer)


def test_mac_kernel_word_count_and_byte_units_are_preserved():
    def task_info(port, flavor, info, count):
        assert (port, flavor, count[0]) == (123, 20, 12)
        info.contents.resident_size = 2**33
        info.contents.resident_size_max = 2**34
        return 0

    assert memory._mach_memory(task_info, 123) == (2**33, 2**34)


@pytest.mark.parametrize("status,words", [(1, 12), (0, 4)])
def test_mac_failed_or_truncated_snapshot_is_not_evidence(status, words):
    def task_info(port, flavor, info, count):
        count[0] = words
        return status

    with pytest.raises(OSError, match="task_info"):
        memory._mach_memory(task_info, 123)


def test_live_memory_snapshot_is_this_process():
    snapshot = memory.own_memory("test")
    assert snapshot["pid"] == os.getpid()
    if sys.platform == "darwin":
        assert snapshot["source"] == "own task_info(MACH_TASK_BASIC_INFO)"
    assert snapshot["rss_bytes"] > 0
    assert snapshot["lifetime_peak_rss_bytes"] >= snapshot["rss_bytes"]
