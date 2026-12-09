"""The presence prompt sweep compares ids and reports a bounded rate."""
from types import SimpleNamespace

from tools import presence_prompt_sweep as sweep


def test_identical_ids_have_no_divergence():
    assert sweep.compare_ids([1, 2, 3], [1, 2, 3]) == {
        "identical": True, "first_diff": None, "diff_tokens": 0,
        "common_prefix": 3, "zero_len": 3, "presence_len": 3,
    }


def test_a_different_token_reports_its_index_and_count():
    result = sweep.compare_ids([1, 2, 3, 4], [1, 9, 3, 8])

    assert result["identical"] is False
    assert result["first_diff"] == 1
    assert result["diff_tokens"] == 2
    assert result["common_prefix"] == 1


def test_a_length_only_difference_is_a_divergence_at_the_shorter_end():
    result = sweep.compare_ids([1, 2], [1, 2, 3])

    assert result["identical"] is False
    assert result["first_diff"] == 2
    assert result["diff_tokens"] == 1
    assert result["common_prefix"] == 2


def test_summary_counts_pairs_and_prompts():
    pairs = [
        {"prompt": "a", "seed": 1,
         "comparison": {"identical": True, "first_diff": None, "diff_tokens": 0}},
        {"prompt": "a", "seed": 2,
         "comparison": {"identical": False, "first_diff": 3, "diff_tokens": 4}},
        {"prompt": "b", "seed": 1,
         "comparison": {"identical": False, "first_diff": 50, "diff_tokens": 8}},
        {"prompt": "b", "seed": 2,
         "comparison": {"identical": True, "first_diff": None, "diff_tokens": 0}},
    ]

    result = sweep.summarize(pairs, ["a", "b"], [1, 2])

    assert result["pairs"] == 4 and result["changed"] == 2
    assert result["rate"] == 0.5
    assert result["prompts_changed"] == 2
    assert result["first_diff_buckets"] == {
        "same": 2, "0-3": 1, "4-15": 0, "16-47": 0, "48+": 1}
    assert [row["changed"] for row in result["per_prompt"]] == [1, 1]


def test_wilson_interval_stays_in_the_unit_range():
    low, high = sweep.wilson_interval(0, 10)
    assert low is not None and high is not None
    assert low == 0.0 and 0.0 < high < 1.0

    low, high = sweep.wilson_interval(10, 10)
    assert low is not None and high is not None
    assert 0.0 < low < 1.0 and high == 1.0

    assert sweep.wilson_interval(0, 0) == [None, None]


def test_engine_info_reads_the_picked_device_and_context():
    class FakeEngine(object):
        device_name = "Intel(R) Arc(TM) A770 Graphics"
        ctx = 2048

    info = sweep._engine_info(SimpleNamespace(runner=SimpleNamespace(eng=FakeEngine())))

    assert info == {
        "class": "FakeEngine",
        "device_name": "Intel(R) Arc(TM) A770 Graphics",
        "ctx": 2048,
    }


def test_the_prompt_set_is_small_and_named_once():
    names = [name for name, _text in sweep.PROMPTS]

    assert len(names) == len(set(names)) == 10
    assert all(name and text for name, text in sweep.PROMPTS)
