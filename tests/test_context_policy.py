"""Run the same correction sequence under each scheduling policy."""

from scripts.context_policy import measure


def test_policy_controls():
    window = measure("window", 8, 32768)
    assert window["calls"] == window["summary"] == 0
    assert window["hits"] == 80
    forced = measure("forced", 8, 8192)
    assert forced["calls"] == 20 and forced["hits"] == 80
    assert forced["stale"] == forced["stale_calls"] == 0
    auto = measure("auto", 8)
    assert 0 < auto["calls"] < 20
    assert auto["total"] == auto["action"] + auto["summary"]
    assert auto["hits"] == 80


def test_auto_corrections_before_and_during_compaction():
    for size in (4096, 32768):
        result = measure("auto", 8, size)
        assert result["hits"] == 80
        assert result["stale"] == result["stale_calls"] == 0


def test_manual_long_log_does_not_block_the_same_prefix_forever():
    result = measure("forced", 96)
    assert result["calls"] == 20
    assert result["hits"] == 80
    assert result["stale"] == result["stale_calls"] == 0
