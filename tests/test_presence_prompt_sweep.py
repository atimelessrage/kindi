"""The presence prompt sweep compares ids and reports a bounded rate."""
from types import SimpleNamespace

from tools import presence_arc_ab as ab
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


def test_a_zero_penalty_uses_the_host_path_on_every_arm():
    assert ab.uses_presence_path("zero", 1.5) is False
    assert ab.uses_presence_path("new", 0.0) is False
    assert ab.uses_presence_path("old", 0.0) is False
    assert ab.uses_presence_path("new", 1.5) is True
    assert ab.uses_presence_path("old", 1.5) is True


def test_each_sweep_arm_uses_the_host_path_for_a_zero_penalty():
    assert sweep.arm_penalty("zero", 1.5) == (0.0, False)
    assert sweep.arm_penalty("new", 0.0) == (0.0, False)
    assert sweep.arm_penalty("old", 0.0) == (0.0, False)
    assert sweep.arm_penalty("new", 1.5) == (1.5, True)
    assert sweep.arm_penalty("old", 1.5) == (1.5, True)


def test_the_shared_request_changes_only_the_penalty():
    zero = ab.chat_request("m", "prompt", 7, 16, 0.0)
    presence = ab.chat_request("m", "prompt", 7, 16, 1.5)

    assert {key: value for key, value in zero.items() if key != "presence_penalty"} == {
        key: value for key, value in presence.items() if key != "presence_penalty"
    }
    assert zero["presence_penalty"] == 0.0
    assert presence["presence_penalty"] == 1.5


class _FakeSampler(object):
    def __call__(self, *args, **kwargs):
        return 7

    def _presence_candidates(self, *args, **kwargs):
        return "presence"

    def _host_topk(self, *args, **kwargs):
        return "host"

    def _logits(self):
        return "old"


class _FakeKindi(object):
    def __init__(self):
        self.sampler = _FakeSampler()
        self.sample = self.sampler


def test_sampler_capture_records_and_restores_the_server_hooks():
    kindi = _FakeKindi()
    sampler = kindi.sampler
    original_sample = kindi.sample
    original_presence = _FakeSampler._presence_candidates
    original_host = _FakeSampler._host_topk
    capture = ab.SamplerCapture(kindi)
    capture.install()
    try:
        assert kindi.sample(None, 0.7, 0.8, 20, 0, 0, None, None) == 7
        assert sampler._presence_candidates(0.7, 20, None) == "presence"
        assert capture.current["ids"] == [7]
        assert capture.current["paths"] == ["presence"]
        assert capture.current["args"] == [{
            "temperature": 0.7, "top_p": 0.8, "top_k": 20,
            "min_p": 0.0, "penalty": None,
        }]
        capture.use_old(True)
        assert sampler._presence_candidates(0.7, 20, None) == "old"
    finally:
        capture.restore()
    assert kindi.sample is original_sample
    assert _FakeSampler._presence_candidates is original_presence
    assert _FakeSampler._host_topk is original_host


def test_run_chat_accepts_the_zero_penalty_host_path():
    kindi = _FakeKindi()
    capture = ab.SamplerCapture(kindi)
    capture.install()

    class Response(object):
        status_code = 200

        def json(self):
            return {
                "usage": {"completion_tokens": 1},
                "choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],
            }

    class Client(object):
        def post(self, path, json):
            assert json["presence_penalty"] == 0.0
            kindi.sample(None, 0.7, 0.8, 20, 0, 0, None, None)
            kindi.sampler._host_topk(20)
            return Response()

    try:
        row = ab.run_chat(
            Client(), capture, label="zero", model="m", prompt="prompt",
            seed=7, max_tokens=16, presence_penalty=0.0, expect_presence=False,
        )
    finally:
        capture.restore()
    assert row["ids"] == [7]
    assert row["host_topk_calls"] == 1
    assert row["presence_path_calls"] == 0


def test_run_chat_posts_the_shared_body_and_validates_the_capture():
    kindi = _FakeKindi()
    capture = ab.SamplerCapture(kindi)
    capture.install()

    class Response(object):
        status_code = 200

        def json(self):
            return {
                "usage": {"completion_tokens": 1},
                "timing": {"gen_tok_s": 1.0},
                "choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],
            }

    class Client(object):
        def post(self, path, json):
            assert path == "/v1/chat/completions"
            assert json == ab.chat_request("m", "prompt", 7, 16, 1.5)
            kindi.sample(None, 0.7, 0.8, 20, 0, 0, None, None)
            kindi.sampler._presence_candidates(0.7, 20, None)
            return Response()

    try:
        row = ab.run_chat(
            Client(), capture, label="presence", model="m", prompt="prompt",
            seed=7, max_tokens=16, presence_penalty=1.5, expect_presence=True,
        )
    finally:
        capture.restore()
    assert row["ids"] == [7]
    assert row["presence_path_calls"] == 1
    assert row["content"] == "x"
    assert row["sampler_args"][0]["top_k"] == 20
