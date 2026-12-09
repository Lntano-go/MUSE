from pathlib import Path
import json

import pytest

from ace_framework.agents.generator import Generator
from ace_framework.agents.reflector import Reflector
from ace_framework.agents.skill_generator import SkillGenerator
from ace_framework.config import Config, ExperimentConfig, ModelConfig
from ace_framework.core.ace_framework import ACEFramework
from ace_framework.data.dataset_loader import DatasetLoader
from ace_framework.models.playbook import Playbook
from ace_framework.models.skill_library import SkillLibrary
from ace_framework.utils.llm_client import LLMClient
from ace_framework.utils.metrics import MetricsTracker
from ace_framework.utils.paired_analysis import compare_result_files, exact_mcnemar_p
from run_main_experiments import (
    ablation_methods,
    aggregate_online,
    choose_splits,
    choose_stream,
    latest_checkpoint,
    make_curves,
    run_online_dataset,
    validate_transfer_protocol,
)


def make_config(tmp_path: Path, *, line="skillline", protocol="prequential", interval=2):
    return Config(
        model_config=ModelConfig(
            name="offline-test-model",
            temperature=0,
            max_tokens=128,
            enable_thinking=False,
            api_key="offline-test-key",
        ),
        experiment_config=ExperimentConfig(
            dataset_name="gsm-hard",
            dataset_path=str(tmp_path / "dataset.json"),
            dataset_split="local:test-fixture",
            num_samples=2,
            random_seed=7,
            experiment_rounds=1,
            checkpoint_interval=1,
            line=line,
            skill_update_interval=interval,
            skill_top_k=1,
            batch_parallel_size=2,
            output_dir=str(tmp_path / "out"),
            eval_protocol=protocol,
            retrieval_pool_size=2,
        ),
    )


def test_llm_client_repairs_malformed_json_without_retry():
    content = r'''{
        "final_answer": "4 + 6\i",
        "reasoning": "Use "rotation" and \sqrt{2}",
        "used_skill_ids": []
    }'''

    parsed = LLMClient._parse_json_content(content)

    assert parsed["final_answer"] == r"4 + 6\i"
    assert parsed["_json_repaired"] is True


def test_llm_client_unwraps_json_object_encoded_as_string():
    content = json.dumps(json.dumps({"final_answer": "42", "reasoning": ""}))

    parsed = LLMClient._parse_json_content(content)

    assert parsed["final_answer"] == "42"


def test_llm_client_extracts_object_from_encoded_string_with_prose():
    payload = 'Here is the result: {"final_answer":"42","reasoning":""}'
    content = json.dumps(payload)

    parsed = LLMClient._parse_json_content(content)

    assert parsed["final_answer"] == "42"


def test_llm_client_rejects_json_scalar_response():
    assert LLMClient._parse_json_content("42") is None
    assert LLMClient._parse_json_content("null") is None
    assert LLMClient._parse_json_content("") is None


def test_llm_client_generate_rejects_integer_json_response_without_crashing(monkeypatch):
    client = LLMClient("offline-test-key", model_name="offline-test-model")

    class Message:
        content = "42"

    class Choice:
        message = Message()
        finish_reason = "stop"

    class Response:
        choices = [Choice()]
        usage = None

    class Completions:
        @staticmethod
        def create(**kwargs):
            return Response()

    class Chat:
        completions = Completions()

    monkeypatch.setattr(client, "client", type("FakeClient", (), {"chat": Chat()})())

    assert client.generate("Return JSON") is None


def test_llm_client_can_recover_final_answer_from_broken_response_tail():
    content = r'''{
        "final_answer": "4 + 6\\i",
        "reasoning": [this tail cannot be repaired
    }'''

    parsed = LLMClient._parse_json_content(content)

    assert parsed["final_answer"] == r"4 + 6\i"
    assert parsed["_json_repaired"] is True


def test_skill_generator_accepts_nested_repaired_skill_arrays(tmp_path):
    generator = SkillGenerator(make_config(tmp_path).model)
    response = {
        "skills": [
            [
                {"name": "Valid", "description": "Reusable", "confidence": "bad"},
                "damaged fragment",
            ],
            {"name": "", "description": "missing name"},
        ]
    }

    parsed = generator._parse_response(response)

    assert parsed["skills"] == [{
        "name": "Valid",
        "description": "Reusable",
        "trigger_conditions": [],
        "trigger_keywords": [],
        "steps": [],
        "verification_checks": [],
        "anti_patterns": [],
        "source_bullets": [],
        "confidence": 0.5,
    }]


def test_repeated_rounds_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="Repeated evaluation rounds"):
        ExperimentConfig(
            dataset_name="gsm-hard",
            dataset_path="data.json",
            dataset_split="local",
            num_samples=2,
            random_seed=1,
            experiment_rounds=2,
            checkpoint_interval=1,
            line="skillline",
            skill_update_interval=1,
            skill_top_k=1,
            batch_parallel_size=1,
            output_dir=str(tmp_path / "out"),
        )


def test_unrestricted_reasoning_prompt_removes_length_cap(tmp_path):
    default_generator = Generator(make_config(tmp_path).model)
    default_prompt = default_generator._build_prompt(
        question="What is 2 + 2?",
        context="",
        playbook=Playbook(),
        line="base_llm",
        dataset_name="math",
    )
    assert "at most 3 short sentences" in default_prompt

    config = make_config(tmp_path)
    config.model.unrestricted_reasoning = True
    unrestricted_generator = Generator(config.model)
    unrestricted_prompt = unrestricted_generator._build_prompt(
        question="What is 2 + 2?",
        context="",
        playbook=Playbook(),
        line="base_llm",
        dataset_name="math",
    )
    assert "at most 3 short sentences" not in unrestricted_prompt
    assert "no prescribed sentence or reasoning-length limit" in unrestricted_prompt
    assert '"reasoning": "Reasoning or derivation"' in unrestricted_prompt


def test_skill_distillation_never_receives_gold_or_reflection(tmp_path):
    framework = ACEFramework(make_config(tmp_path))
    seen = []

    def generate(*args, **kwargs):
        sample = args[0]
        return {
            "reasoning": f"reason-{sample}",
            "final_answer": "1",
            "used_bullet_ids": [],
            "used_skill_ids": [],
            "_usage": {},
            "_finish_reason": "stop",
            "_raw_content": "{\"final_answer\": \"1\"}",
        }

    def score_answer_metrics(predicted, gold, metric):
        assert framework.metrics.history[-1]["ground_truth"] == ""
        assert framework.metrics.history[-1]["predicted"] == predicted
        return Reflector.score_answer_metrics(predicted, gold, metric)

    def reflect(question, reasoning, predicted, gold, *args, **kwargs):
        assert gold == "1"
        record = next(row for row in framework.metrics.history if row["question"] == question)
        assert record["ground_truth"] == gold
        assert record["correct"] is True
        return {
            "is_correct": True,
            "key_insight": "label-derived insight must not be retained",
            "skill_tags": [],
            "bullet_tags": [],
        }

    def distill(trajectories, **kwargs):
        seen.extend(trajectories)
        return [{
            "name": "number check",
            "description": "Check numerical operations",
            "confidence": 0.9,
        }]

    framework.generator.generate = generate
    framework.reflector.score_answer_metrics = score_answer_metrics
    framework.reflector.reflect = reflect
    framework.skill_generator.generate_macro_skills = distill
    framework.process_batch([
        {"question": "first", "context": "", "answer": "1", "sample_id": "a", "source_index": 4},
        {"question": "second", "context": "", "answer": "1", "sample_id": "b", "source_index": 9},
    ], verbose=False)

    assert framework.metrics.processed == 2
    assert all(row["exact_match"] for row in framework.metrics.history)
    assert all(row["f1"] is None for row in framework.metrics.history)
    assert [row["sample_id"] for row in framework.metrics.history] == ["a", "b"]
    assert [row["source_index"] for row in framework.metrics.history] == [4, 9]
    assert len(seen) == 2
    trajectory = seen[0]
    assert "answer" not in trajectory["sample"]
    assert "correct" not in trajectory
    assert "reflection" not in trajectory


@pytest.mark.parametrize("freeze_flag_only", [False, True])
def test_frozen_evaluation_does_not_change_transferred_skills(tmp_path, freeze_flag_only):
    framework = ACEFramework(make_config(
        tmp_path,
        protocol="prequential" if freeze_flag_only else "frozen",
        interval=10,
    ))
    framework.config.experiment.freeze_transferred_skills = freeze_flag_only
    skill = framework.skill_library.add_skill(
        "number check", "Check arithmetic", confidence=0.9,
        trigger_keywords=["number"], steps=["recompute"],
    )
    skill_library = framework.skill_library
    before = skill.to_dict().copy()

    def generate(*args, **kwargs):
        candidates = skill_library.retrieve_candidates(
            "number arithmetic", top_k=1,
            update_statistics=kwargs["record_skill_statistics"],
        )
        skill_library.activate_candidates(
            candidates, 1, True, 0.0, 0.0, 0.0,
            record_activation=kwargs["record_skill_statistics"],
        )
        return {
            "reasoning": "checked",
            "final_answer": "1",
            "used_bullet_ids": [],
            "used_skill_ids": [skill.id],
            "_usage": {},
            "_finish_reason": "stop",
        }

    framework.generator.generate = generate
    framework.reflector.reflect = lambda *a, **k: (_ for _ in ()).throw(AssertionError("reflect must not run"))
    framework.process_batch([{"question": "number?", "context": "", "answer": "1"}], verbose=False)

    assert skill.to_dict() == before
    assert framework.reflection_calls == 0
    assert framework.metrics.correct == 1
    assert framework.recent_trajectories == []


def test_answer_format_contract_is_shared_by_base_ace_and_muse(tmp_path):
    generator = Generator(make_config(tmp_path).model)
    common = {
        "question": "Compute 1 + 1",
        "context": "",
        "playbook": Playbook(),
        "dataset_name": "gsm-hard",
    }
    prompts = [
        generator._build_prompt(**common, line=line)
        for line in ("base_llm", "baseline", "skillline")
    ]
    for prompt in prompts:
        assert "GSM-Hard exact-number word-problem protocol" in prompt
        assert "Put only the answer itself in final_answer" in prompt
        assert '"final_answer": "Short direct answer here"' in prompt
        assert prompt.index('"reasoning": "Brief rationale"') < prompt.index(
            '"final_answer": "Short direct answer here"'
        )


def test_generator_normalizes_numeric_json_answer_to_text(tmp_path):
    generator = Generator(make_config(tmp_path).model)

    parsed = generator._parse_response({"final_answer": 42})

    assert parsed["final_answer"] == "42"


@pytest.mark.parametrize(
    ("prediction", "gold", "metric", "expected"),
    [
        ("", "", "hotpotqa", True),
        ("The answer is 17", "17", "gsm-hard", False),
        ("#### 1,000", "1000", "gsm-hard", True),
        (r"\boxed{1/2}", "1/2", "math", True),
        ("Paris", "Paris", "hotpotqa", True),
        ("Paris France", "Paris", "hotpotqa", False),
    ],
)
def test_conservative_dataset_scoring(prediction, gold, metric, expected):
    assert Reflector.score_answer(prediction, gold, metric) is expected


def test_hotpotqa_reports_exact_match_and_token_f1():
    scores = Reflector.score_answer_metrics(
        "The Eiffel Tower", "Eiffel Tower", "hotpotqa"
    )
    assert scores == {"exact_match": True, "f1": 100.0}

    partial = Reflector.score_answer_metrics("Paris France", "Paris", "hotpotqa")
    assert partial["exact_match"] is False
    assert partial["f1"] == pytest.approx(200 / 3)


def test_gate_top_k_and_lifecycle_retention():
    library = SkillLibrary()
    ranked = library.update_library(
        [
            {"name": "number check", "description": "recompute arithmetic", "confidence": 0.9},
            {"name": "entity check", "description": "verify entity evidence", "confidence": 0.8},
        ],
        max_library_size=2,
        retain_threshold=0.2,
        retire_threshold=0.05,
        utility_weights=(0.5, 0.25, 0.05, 0.2),
    )
    assert ranked["retained_count"] == 2

    candidates = library.retrieve_candidates("arithmetic number", top_k=2)
    activated = library.activate_candidates(candidates, 1, False, 0.5, 0.0, 0.0)
    assert len(activated) == 1
    assert activated[0].activated_count == 1

    retired = library.update_library(
        [], max_library_size=2, retain_threshold=0.2, retire_threshold=0.05,
        utility_weights=(0.5, 0.25, 0.05, 0.2),
    )
    assert retired["retained_count"] == 2


def test_metrics_separate_solver_and_reflection_tokens(tmp_path):
    metrics = MetricsTracker()
    metrics.record_result(
        question="q", predicted="a", ground_truth="a", is_correct=True,
        playbook_size=0, usage={"prompt_tokens": 10, "completion_tokens": 4},
        reflection_usage={"prompt_tokens": 5, "completion_tokens": 2},
        raw_completion='{"final_answer":"a"}',
    )
    assert metrics.get_summary()["generator_prompt_tokens"] == 10
    assert metrics.get_summary()["reflection_prompt_tokens"] == 5
    assert metrics.history[0]["total_tokens"] == 21
    assert metrics.history[0]["raw_completion"] == '{"final_answer":"a"}'


def test_metrics_summary_reports_mean_f1_only_for_scored_samples():
    metrics = MetricsTracker()
    metrics.record_f1(100.0)
    metrics.record_f1(50.0)
    assert metrics.get_summary()["mean_f1"] == pytest.approx(75.0)
    assert metrics.get_summary()["f1_scored_samples"] == 2


def test_online_summary_reports_end_to_end_token_breakdown():
    rows = [
        {
            "correct": "true", "f1": "", "parse_failed": "false", "truncated": "false",
            "finish_reason": "stop", "prompt_tokens": "10", "completion_tokens": "4",
        },
        {
            "correct": "false", "f1": "", "parse_failed": "false", "truncated": "false",
            "finish_reason": "stop", "prompt_tokens": "12", "completion_tokens": "5",
        },
    ]
    metadata = {
        "solver_token_totals": {"prompt_tokens": 22, "completion_tokens": 9},
        "reflection_and_curation_usage": {"prompt_tokens": 8, "completion_tokens": 3},
        "distillation_usage": {"prompt_tokens": 6, "completion_tokens": 2},
        "measured_total_token_totals": {"prompt_tokens": 36, "completion_tokens": 14},
    }

    summary = aggregate_online("math", "MUSE", "offline", rows, metadata)

    assert summary["solver_total_tokens"] == 31
    assert summary["reflection_curation_total_tokens"] == 11
    assert summary["distillation_total_tokens"] == 8
    assert summary["total_tokens"] == 50
    assert summary["mean_total_tokens_per_item"] == 25
    assert summary["adaptation_token_share_percent"] == pytest.approx(38.0)


def test_online_summary_reports_parse_truncation_and_activated_skill_rates():
    rows = [
        {
            "correct": "true", "parse_failed": "false", "truncated": "false",
            "finish_reason": "stop", "activated_skill_ids": "['skill-1', 'skill-2']",
        },
        {
            "correct": "false", "parse_failed": "true", "truncated": "true",
            "finish_reason": "length", "activated_skill_ids": "[]",
        },
    ]

    summary = aggregate_online("math", "MUSE", "offline", rows)

    assert summary["parse_failures"] == 1
    assert summary["parse_failure_rate_percent"] == 50.0
    assert summary["truncated_outputs"] == 1
    assert summary["truncated_output_rate_percent"] == 50.0
    assert summary["items_with_activated_skills"] == 1
    assert summary["total_activated_skills"] == 2
    assert summary["mean_activated_skills_per_item"] == 1.0
    assert summary["max_activated_skills_per_item"] == 2


def test_transfer_requires_same_benchmark_and_different_backbone():
    manifest = {"model": "qwen3.5-35b-a3b", "seed": 41}

    validate_transfer_protocol(
        {**manifest, "parameters": {"skill_top_k": 3}},
        source_dataset="math",
        target_dataset="math",
        target_model="qwen-plus",
        skill_top_k=3,
        seed=41,
    )
    with pytest.raises(ValueError, match="source and target datasets must match"):
        validate_transfer_protocol(
            {**manifest, "parameters": {"skill_top_k": 3}},
            source_dataset="math",
            target_dataset="gsm-hard",
            target_model="qwen-plus",
            skill_top_k=3,
            seed=41,
        )
    with pytest.raises(ValueError, match="target model must differ"):
        validate_transfer_protocol(
            {**manifest, "parameters": {"skill_top_k": 3}},
            source_dataset="math",
            target_dataset="math",
            target_model="qwen3.5-35b-a3b",
            skill_top_k=3,
            seed=41,
        )
    validate_transfer_protocol(
        {**manifest, "parameters": {"skill_top_k": 3}},
        source_dataset="math",
        target_dataset="math",
        target_model="qwen-plus",
        skill_top_k=1,
        seed=41,
    )


def test_hotpotqa_em_and_f1_flow_into_run_metrics(tmp_path):
    framework = ACEFramework(make_config(tmp_path, protocol="frozen", line="base_llm"))
    framework.config.experiment.dataset_name = "hotpotqa"

    def generate(*args, **kwargs):
        return {
            "reasoning": "The answer is Paris, France.",
            "final_answer": "Paris France",
            "used_bullet_ids": [],
            "used_skill_ids": [],
            "_usage": {},
            "_finish_reason": "stop",
            "_raw_content": '{"final_answer":"Paris France"}',
        }

    framework.generator.generate = generate
    framework.process_batch([{
        "question": "Which city?",
        "context": "",
        "answer": "Paris",
        "sample_id": "hotpot-1",
    }], verbose=False)

    row = framework.metrics.history[0]
    assert row["exact_match"] is False
    assert row["f1"] == pytest.approx(200 / 3)
    assert framework.metrics.get_summary()["mean_f1"] == pytest.approx(200 / 3)


def test_paired_analysis_uses_matched_ids_and_exact_mcnemar(tmp_path):
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    first.write_text(
        "sample_id,correct,f1\na,true,100\nb,false,20\nc,true,70\nd,false,0\n",
        encoding="utf-8",
    )
    second.write_text(
        "sample_id,correct,f1\na,true,100\nb,true,80\nc,false,40\nd,false,10\n",
        encoding="utf-8",
    )
    report = compare_result_files(first, second, bootstrap_iterations=100, seed=2)
    assert report["n"] == 4
    assert report["first_only_correct"] == 1
    assert report["second_only_correct"] == 1
    assert report["mcnemar_exact_two_sided_p"] == 1.0
    assert exact_mcnemar_p(3, 0) == 0.25
    assert report["paired_f1_difference_second_minus_first"] == pytest.approx(10.0)
    assert len(report["paired_f1_difference_bootstrap_95"]) == 2


def test_save_results_refuses_to_overwrite_existing_files(tmp_path):
    framework = ACEFramework(make_config(tmp_path, protocol="frozen"))
    existing = Path(framework.config.experiment.output_dir) / "keep.txt"
    existing.write_text("preserve", encoding="utf-8")
    with pytest.raises(FileExistsError, match="non-empty experiment results"):
        framework.save_results()
    assert existing.read_text(encoding="utf-8") == "preserve"


def test_online_stream_samples_unique_items_once_and_records_source(tmp_path, monkeypatch):
    source = tmp_path / "stream.jsonl"
    source.write_text(
        ''.join(
            f'{{"question":"q{i}","context":"","answer":"a{i}","_id":"id{i}"}}\n'
            for i in range(5)
        ),
        encoding="utf-8",
    )
    import run_main_experiments as runner
    monkeypatch.setattr(runner, "ROOT", tmp_path)

    samples, info = choose_stream(
        {"name": "hotpotqa", "stream": Path("stream.jsonl"), "source_kind": "fixture"},
        seed=4,
        count=5,
    )

    assert len(samples) == 5
    assert len({sample["sample_id"] for sample in samples}) == 5
    assert len({sample["question"] for sample in samples}) == 5
    assert [entry["source_index"] for entry in info["stream"]] == [sample["source_index"] for sample in samples]


def test_main_splits_online_and_frozen_holdout_without_overlap(tmp_path, monkeypatch):
    source = tmp_path / "stream.jsonl"
    source.write_text(
        ''.join(
            f'{{"question":"q{i}","context":"ctx{i}","answer":"a{i}","_id":"id{i}"}}\n'
            for i in range(12)
        ),
        encoding="utf-8",
    )
    import run_main_experiments as runner
    monkeypatch.setattr(runner, "ROOT", tmp_path)

    online, _, holdout, _ = choose_splits(
        {"name": "hotpotqa", "stream": Path("stream.jsonl"), "source_kind": "fixture"},
        seed=41,
        stream_size=8,
        holdout_size=4,
    )

    assert len(online) == 8
    assert len(holdout) == 4
    assert {sample["source_index"] for sample in online}.isdisjoint(
        sample["source_index"] for sample in holdout
    )
    assert {sample["sample_id"] for sample in online}.isdisjoint(
        sample["sample_id"] for sample in holdout
    )


def test_ablation_methods_change_only_declared_mechanisms():
    methods = ablation_methods()
    assert methods["MUSE_single_trajectory"]["overrides"] == {"trajectory_window_size": 1}
    assert methods["MUSE_no_gate"]["overrides"] == {"use_uncertainty_gate": False}
    assert methods["MUSE_no_lifecycle"]["overrides"] == {"use_lifecycle_management": False}
    assert methods["MUSE"]["line"] == "skillline"


def test_same_question_with_distinct_context_is_not_a_duplicate_task():
    from run_main_experiments import question_hash

    assert question_hash({"question": "Which city?", "context": "Evidence A"}) != question_hash(
        {"question": "Which city?", "context": "Evidence B"}
    )


def test_latest_checkpoint_uses_only_shared_commit_markers(tmp_path):
    dataset_root = tmp_path / "hotpotqa"
    method_root = dataset_root / "ACE"
    old_checkpoint = method_root / "checkpoints" / "step_0020_old"
    uncommitted_checkpoint = method_root / "checkpoints" / "step_0040_partial"
    committed_checkpoint = method_root / "checkpoints" / "step_0020_complete"
    for checkpoint in (old_checkpoint, uncommitted_checkpoint, committed_checkpoint):
        checkpoint.mkdir(parents=True)
        (checkpoint / "online_state.json").write_text("{}", encoding="utf-8")
    shared = dataset_root / "checkpoints"
    shared.mkdir(parents=True)
    (shared / "step_0020.complete.json").write_text(
        '{"method_checkpoints":{"ACE":"ACE/checkpoints/step_0020_complete"}}',
        encoding="utf-8",
    )

    assert latest_checkpoint(method_root) == committed_checkpoint


def test_online_curve_requires_identical_order_and_reports_cumulative_scores(tmp_path):
    first = tmp_path / "base.csv"
    second = tmp_path / "ace.csv"
    header = "sample_id,correct,f1,parse_failed,truncated,finish_reason,prompt_tokens,completion_tokens\n"
    first.write_text(header + "a,true,100,false,false,stop,2,1\nb,false,0,false,false,stop,2,1\n", encoding="utf-8")
    second.write_text(header + "a,false,0,false,false,stop,3,1\nb,true,50,false,false,stop,3,1\n", encoding="utf-8")

    curves = make_curves({"hotpotqa": {"base_llm": first, "ACE": second, "MUSE": second}})

    base = next(row for row in curves if row["method"] == "base_llm")
    ace = next(row for row in curves if row["method"] == "ACE")
    assert base["cumulative_EM_percent"] == 50.0
    assert ace["segment_EM_percent"] == 50.0
    assert ace["cumulative_F1_percent"] == 25.0


def test_online_curve_supports_muse_only_runs(tmp_path):
    result = tmp_path / "muse.csv"
    header = "sample_id,correct,f1,parse_failed,truncated,finish_reason,prompt_tokens,completion_tokens\n"
    result.write_text(
        header + "a,true,,false,false,stop,2,1\nb,false,,false,false,stop,2,1\n",
        encoding="utf-8",
    )

    curves = make_curves({"math": {"MUSE": result}})

    assert len(curves) == 1
    assert curves[0]["method"] == "MUSE"
    assert curves[0]["cumulative_EM_percent"] == 50.0


def test_online_scheduler_runs_methods_per_item_then_checkpoints(tmp_path, monkeypatch):
    import run_main_experiments as runner

    events = []

    class FakeMetrics:
        def __init__(self):
            self.processed = 0
            self.history = []

        def get_accuracy(self):
            return 0.0

    class FakeFramework:
        def __init__(self):
            self.metrics = FakeMetrics()
            self.run_status = "running"
            self.config = type("Config", (), {"experiment": type("Experiment", (), {"output_dir": ""})()})()

        def process_batch(self, samples, verbose=False):
            sample = samples[0]
            result = self.predict_sample(sample)
            self.observe_sample(result)

        def predict_sample(self, sample, verbose=False, index=0):
            events.append((sample["sample_id"], self.method, "predict"))
            return sample

        def observe_sample(self, result, verbose=False):
            sample = result
            events.append((sample["sample_id"], self.method, "feedback"))
            self.metrics.processed += 1
            self.metrics.history.append({"sample_id": sample["sample_id"]})

        def save_checkpoint(self, path, state):
            events.append((state["next_index"], self.method, "checkpoint"))
            return tmp_path / "fixture" / f"{self.method}_step_{state['next_index']}"

    prepared = {}

    def prepare(method_root, method_name, line, args, dataset_key, spec, samples, method_spec=None, frozen=False):
        framework = FakeFramework()
        framework.method = method_name
        prepared[method_name] = framework
        return framework, None, 0, {"next_index": 0, "sample_ids": [s["sample_id"] for s in samples]}

    monkeypatch.setattr(runner, "METHODS", {"base_llm": "base_llm", "ACE": "baseline", "MUSE": "skillline"})
    monkeypatch.setattr(runner, "prepare_online_method", prepare)
    monkeypatch.setattr(runner, "CHECKPOINT_INTERVAL", 2)
    monkeypatch.setattr(
        runner, "checkpoint_path",
        lambda root, step: tmp_path / "fixture" / f"{root.name}_step_{step}",
    )
    monkeypatch.setattr(runner, "finalize_run", lambda framework, root: None)

    result = run_online_dataset(
        "fixture", {}, [{"sample_id": "a"}, {"sample_id": "b"}],
        type("Args", (), {"output_root": tmp_path})(),
    )

    assert events[:3] == [
        ("a", "base_llm", "predict"), ("a", "ACE", "predict"), ("a", "MUSE", "predict"),
    ]
    assert events[3:6] == [
        ("a", "base_llm", "feedback"), ("a", "ACE", "feedback"), ("a", "MUSE", "feedback"),
    ]
    assert events[6:9] == [
        ("b", "ACE", "predict"), ("b", "MUSE", "predict"), ("b", "base_llm", "predict"),
    ]
    assert events[9:12] == [
        ("b", "ACE", "feedback"), ("b", "MUSE", "feedback"), ("b", "base_llm", "feedback"),
    ]
    assert all(path == tmp_path / "fixture" / method / "final" / "results_table.csv" for method, path in result.items())


def test_online_checkpoint_round_trips_adaptive_state(tmp_path):
    framework = ACEFramework(make_config(tmp_path))
    framework.playbook.add_bullet("common_mistakes", "Verify the answer")
    framework.skill_library.add_skill("check", "Verify answers", confidence=0.8)
    framework.reflexion_memory["q"] = "lesson"
    framework.recent_trajectories.append({"sample": {"question": "q"}})
    framework.reflection_calls = 3
    checkpoint = tmp_path / "checkpoint"
    framework.save_checkpoint(str(checkpoint), {"next_index": 0, "sample_ids": []})

    restored_config = make_config(tmp_path)
    restored = ACEFramework(restored_config)
    state = restored.load_checkpoint(str(checkpoint))

    assert state == {"next_index": 0, "sample_ids": []}
    assert len(restored.playbook) == 1
    assert len(restored.skill_library) == 1
    assert restored.reflexion_memory == {"q": "lesson"}
    assert restored.recent_trajectories == [{"sample": {"question": "q"}}]
    assert restored.reflection_calls == 3


def test_dataset_iteration_logs_original_indices(tmp_path):
    path = tmp_path / "tiny.jsonl"
    path.write_text(
        '{"question":"q0","context":"","answer":"a0","_id":"id0"}\n'
        '{"question":"q1","context":"","answer":"a1","_id":"id1"}\n',
        encoding="utf-8",
    )
    loader = DatasetLoader(str(path), "hotpotqa", random_seed=7)
    loader.load()
    samples = list(loader.iterate_samples(1))
    assert len(samples) == 1
    assert samples[0]["sample_id"].startswith("id")
    assert samples[0]["source_index"] in {0, 1}
