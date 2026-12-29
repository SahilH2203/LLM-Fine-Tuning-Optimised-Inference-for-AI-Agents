import json
import sys
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts.phase4_completion import (
    NATIVE_ARMS,
    NATIVE_PREFLIGHT_REVISIONS,
    W4_ARMS,
    check_checkout,
    preflight,
    preflight_path,
    probe_matches_identity,
    replay_probe_batches,
    reviewed_preflight,
)
from src.data.dedup import digest
from src.evaluation.completion import (
    LEGACY_W4_REFERENCES,
    NATIVE_CONSTRAINT,
    ORDER,
    check_serving_reference,
    native_pair,
    overlay_lines,
    serving_pair,
)
from src.evaluation.scoring import score_prediction
from src.evaluation.selection import phase4_config
from src.export.completion import archive_reference, restore_completion
from src.export.runtime import make_transformers_generator, make_vllm_generator
from src.repro import Pending, checksum, write_json
from src.serving.offline import engine_options, schema_identity
from src.serving.quantized import (
    BNB_FORMAT,
    BNB_OPTIONS,
    NO_PREFIX_CACHE,
    RUNTIME_STATISTICS,
    WORKER_EVIDENCE,
    WORKER_MEMORY,
    Phase4WorkerEvidence,
)


def test_native_pair_accepts_only_the_documented_dependency_overlay():
    overlay = overlay_lines(
        [
            "annotated-types==1",
            "ninja==1",
            "pydantic==1",
            "pydantic_core==1",
            "typing-inspection==1",
            "xgrammar==0.1.23",
        ]
    )
    freeze = ["torch==2.7.1+cu126", "transformers==4.55.4"]
    base = {
        "backend": "transformers",
        "mode": "greedy",
        "source": {"step": 800},
        "representation": "fp16-adapter",
        "settings": {"prompts_sha256": "original"},
        "protocol": "phase4-v1",
        "scope": "full-validation",
        "plan_sha256": "plan",
        "environment": {
            "hardware": "T4",
            "package_freeze": freeze,
            "environment_sha256": digest(freeze),
        },
    }
    constrained = deepcopy(base)
    constrained["mode"] = "constrained"
    new_freeze = sorted([*freeze, *overlay])
    constrained["environment"].update(
        package_freeze=new_freeze,
        environment_sha256=digest(new_freeze),
        native_constraint=NATIVE_CONSTRAINT,
    )
    native_pair(base, constrained, overlay)
    other = deepcopy(constrained)
    other["representation"] = "nf4-adapter"
    other["source"] = {"step": 800, "method": "qlora"}
    native_pair(constrained, other, overlay, between_adapters=True)
    for changes in ({"hardware": "A100"}, {"package_freeze": sorted([*new_freeze, "new==1"])}):
        changed = deepcopy(constrained)
        changed["environment"].update(changes)
        changed["environment"]["environment_sha256"] = digest(
            changed["environment"]["package_freeze"]
        )
        with pytest.raises(ValueError, match="environment/GPU differs"):
            native_pair(base, changed, overlay)


def test_w4_requires_a_separate_prefix_cache_disabled_wfp_control():
    config = phase4_config()
    left = {
        "backend": "vllm",
        "mode": "constrained",
        "source": {"export_sha256": "same"},
        "representation": "standalone-fp16",
        "settings": {"sampling": {"max_tokens": 512}},
        "protocol": "phase4-v1",
        "scope": "full-validation",
        "plan_sha256": "plan",
        "environment": {
            "options": engine_options(config, backend="xgrammar"),
            "structured_backend": "xgrammar",
            "schema": schema_identity(ORDER),
            "xgrammar_version": "0.1.23",
            "package_freeze": ["bitsandbytes==0.47.0"],
            "engine_class": "vllm.v1.engine.llm_engine",
        },
    }
    archived = deepcopy(left)
    left["environment"]["options"].update(WORKER_EVIDENCE | NO_PREFIX_CACHE)
    left["environment"].update(resolved_cache=NO_PREFIX_CACHE, memory_measurement=WORKER_MEMORY)
    right = deepcopy(left)
    right["representation"] = "standalone-bnb-nf4"
    right["environment"]["options"].update(BNB_OPTIONS)
    right["environment"]["quantization"] = {
        **BNB_FORMAT,
        "packed_linear_layers": 2,
        "block_sizes": [64],
        "runtime_statistics": RUNTIME_STATISTICS,
    }
    check_serving_reference(archived, right, config, quantized=True)
    check_serving_reference(archived, left, config, quantized=False)
    with pytest.raises(ValueError, match="prefix caching off"):
        serving_pair(archived, right, config)
    bad_cache = deepcopy(right)
    bad_cache["environment"]["resolved_cache"] = {"enable_prefix_caching": True}
    with pytest.raises(ValueError, match="prefix caching off"):
        serving_pair(left, bad_cache, config)
    serving_pair(left, right, config)
    alternate = deepcopy(right)
    alternate["environment"]["engine_class"] = "vllm.engine.llm_engine"
    with pytest.raises(ValueError, match="same vLLM engine"):
        serving_pair(left, alternate, config)
    right["source"]["export_sha256"] = "substitution"
    with pytest.raises(ValueError, match="identical FP16 source"):
        serving_pair(left, right, config)


def test_worker_reports_nf4_and_decompressed_runtime_statistics(monkeypatch):
    method = type("BitsAndBytesLinearMethod", (), {})
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.quantization.bitsandbytes",
        SimpleNamespace(BitsAndBytesLinearMethod=method),
    )
    layer_method = method()
    layer_method.quant_config = SimpleNamespace(load_in_8bit=False)
    state = SimpleNamespace(
        quant_type="nf4",
        nested=False,
        state2=None,
        blocksize=64,
        absmax=SimpleNamespace(dtype="torch.float32"),
    )
    layer = SimpleNamespace(
        quant_method=layer_method,
        weight=SimpleNamespace(dtype="torch.uint8", bnb_quant_state={0: state}),
    )
    worker = SimpleNamespace(get_model=lambda: SimpleNamespace(modules=lambda: [layer]))
    assert Phase4WorkerEvidence.phase4_quantization(worker) == {
        "packed_linear_layers": 1,
        "block_sizes": [64],
        "runtime_statistics": RUNTIME_STATISTICS,
    }
    state.nested = True
    with pytest.raises(RuntimeError, match="decompressed statistics"):
        Phase4WorkerEvidence.phase4_quantization(worker)


def test_archive_reference_ignores_stale_and_compact_copies(tmp_path):
    archive = tmp_path / "phase4.zip"
    with ZipFile(archive, "w") as payload:
        payload.writestr("comparison.json", "old")
        payload.writestr("final/comparison.json", "final")
        payload.writestr("final/winners.json", "{}")
        payload.writestr("final/evidence/comparison/comparison.json", "final")
        payload.writestr("final/evaluation/run/batch-000000.json", "{}")
        payload.writestr("irrelevant/model.safetensors", "weights")
    root = tmp_path / "restored"
    expected = sha256(b"final").hexdigest()
    config = {"phase4": {"completion": {"comparison_sha256": expected}}}
    archive_reference(archive, root, config)
    archive_reference(archive, root, config)
    assert archive_reference(root, tmp_path / "from-directory", config) == expected
    assert (root / "comparison.json").read_text() == "final"
    assert not (root / "model.safetensors").exists()
    (root / "comparison.json").write_text("old")
    with pytest.raises(ValueError, match="Conflicting evidence"):
        archive_reference(archive, root, config)


def test_resume_requires_matching_receipt_and_payload(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    write_json(root / "recovery.json", {"plan": "original"})
    member = "evaluation/w4-vllm-greedy/batch-000000.json"
    archive = tmp_path / "resume.zip"
    with ZipFile(archive, "w") as payload:
        payload.writestr("saved/recovery.json", '{"plan":"original"}')
        payload.writestr(f"saved/{member}", "{}")
        payload.writestr("saved/results-checksums.json", json.dumps({member: "invalid"}))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        restore_completion(archive, root)
    assert not (root / member).exists()
    write_json(root / "recovery.json", {"plan": "different"})
    with pytest.raises(ValueError, match="different frozen"):
        restore_completion(archive, root)


def test_resume_keeps_old_and_cache_disabled_serving_evidence(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    receipt = {"plan": "original"}
    write_json(root / "recovery.json", receipt)
    archive = tmp_path / "resume.zip"
    legacy_arm = next(iter(LEGACY_W4_REFERENCES))
    reports = {
        f"preflight/{legacy_arm}/preflight-cache-replay-v1.json": b"historical",
        preflight_path(root, W4_ARMS[0]).relative_to(root).as_posix(): b"new",
    }
    with ZipFile(archive, "w") as payload:
        payload.writestr("recovery.json", json.dumps(receipt))
        payload.writestr(
            "results-checksums.json",
            json.dumps({path: sha256(contents).hexdigest() for path, contents in reports.items()}),
        )
        for path, contents in reports.items():
            payload.writestr(path, contents)
    restore_completion(archive, root)
    for path, contents in reports.items():
        assert (root / path).read_bytes() == contents


def test_severe_w4_probe_requires_explicit_review(tmp_path):
    config = phase4_config()
    config["phase4"]["completion"]["serving_probe_count"] = 4
    args = SimpleNamespace(arm=W4_ARMS[1], review_sha256=None, accept_degradation=False)
    identity = {
        "git_commit": "published-fix",
        "mode": "greedy",
        "settings": {"batch_size": 4},
        "environment": {"resolved_cache": NO_PREFIX_CACHE},
    }
    target = [{"name": "example", "arguments": {}}]
    rows = [
        {"example_id": str(i), "prompt_tokens": i + 1, "target": {"calls": target}, "tools": []}
        for i in range(4)
    ]
    prompts = [{"prompt_token_ids": list(range(i + 1))} for i in range(4)]
    good = {
        "raw_text": json.dumps({"calls": target}),
        "generated_tokens": 9,
        "finish_reason": "stop",
        "runtime_failure": None,
    }
    broken = {**good, "raw_text": "{", "generated_token_ids": [1]}
    tools = [
        {
            "name": "example",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        }
    ]
    for row in rows:
        row["tools"] = tools
    reference = [
        {**good, "example_id": r["example_id"], **score_prediction(good, target, tools)}
        for r in rows
    ]
    legacy = (
        tmp_path / "preflight" / tuple(LEGACY_W4_REFERENCES)[1] / "preflight-cache-replay-v1.json"
    )
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b'{"status":"PASS"}\n')
    args.review_sha256 = checksum(legacy)
    with pytest.raises(Pending, match="Review"):
        reviewed_preflight(tmp_path, args)

    def infer(batch):
        return [broken] * len(batch), 1, 16

    preflight(
        args,
        tmp_path,
        rows,
        config,
        reference,
        identity,
        prompts,
        infer,
        2,
    )
    assert legacy.read_bytes() == b'{"status":"PASS"}\n'
    path = preflight_path(tmp_path, args.arm)
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["replay"]["output_sha256"][0] == result["replay"]["output_sha256"][1]
    assert result["quality_reference"]["matched"] is False
    args.review_sha256 = checksum(path)
    with pytest.raises(Pending, match="degraded"):
        reviewed_preflight(tmp_path, args, identity)
    args.accept_degradation = True
    assert reviewed_preflight(tmp_path, args, identity)["accepted_degradation"]
    path = preflight_path(tmp_path, args.arm)
    changed = json.loads(path.read_text(encoding="utf-8"))
    changed["replay"]["source_sha256"] = "different"
    write_json(path, changed)
    args.review_sha256 = checksum(path)
    with pytest.raises(Pending, match="prefix caching disabled"):
        reviewed_preflight(tmp_path, args, identity)


def test_w4_probe_replays_all_batches_twice_and_hashes_complete_outputs():
    events = []
    batches = [list(range(begin, begin + 4)) for begin in range(0, 32, 4)]

    def infer(batch):
        events.append(batch)
        return (
            [{"generated_token_ids": [row], "raw_text": str(row)} for row in batch],
            1,
            2,
        )

    evidence = {}
    outputs = list(replay_probe_batches(batches, infer, native=False, evidence=evidence))
    assert len(outputs) == 8
    assert events == [*batches, *batches]
    assert (
        evidence["output_sha256"] == [digest([row for batch, *_ in outputs for row in batch])] * 2
    )


@pytest.mark.parametrize("changed", [{"generated_token_ids": [2]}, {"raw_text": "changed"}])
def test_w4_probe_rejects_token_and_output_changes_with_cache_disabled(changed):
    first = {"generated_token_ids": [1], "raw_text": "same"}
    responses = iter(([first], [{**first, **changed}]))

    def infer(batch):
        return next(responses), 1, 2

    with pytest.raises(RuntimeError, match="changed generated tokens or outputs in batch 1"):
        list(replay_probe_batches([[0]], infer, native=False))


@pytest.mark.parametrize("quantized", [True, False])
@pytest.mark.parametrize("resolved_prefix_cache", [True, False])
def test_vllm_disables_cache_and_shuts_down_even_when_verification_fails(
    monkeypatch, quantized, resolved_prefix_cache
):
    options_log, shutdowns = [], []
    config = phase4_config()
    resolved = SimpleNamespace(
        decoding_config=SimpleNamespace(backend="xgrammar"),
        model_config=SimpleNamespace(quantization="bitsandbytes" if quantized else None),
        cache_config=SimpleNamespace(enable_prefix_caching=resolved_prefix_cache),
    )

    def llm(**options):
        options_log.append(options)
        return SimpleNamespace(
            llm_engine=SimpleNamespace(
                vllm_config=resolved,
                engine_core=SimpleNamespace(shutdown=lambda: shutdowns.append(True)),
            )
        )

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=llm))
    monkeypatch.setattr("src.export.runtime.version", lambda _: "0.1.23")
    monkeypatch.setattr("src.export.runtime.sampling_params", lambda *a, **k: {})
    monkeypatch.setattr(
        "src.serving.quantized.inspect_engine", lambda *a: {"quantization": BNB_FORMAT}
    )
    tokenizer = SimpleNamespace(eos_token_id=151645)

    def launch(stack):
        return make_vllm_generator(
            "private-export",
            tokenizer,
            config,
            "greedy",
            None,
            [151643, 151645],
            quantized=quantized,
            disable_prefix_cache=not quantized,
            stack=stack,
        )

    if resolved_prefix_cache:
        with pytest.raises(RuntimeError, match="enable_prefix_caching=False"), ExitStack() as stack:
            launch(stack)
    else:
        with ExitStack() as stack:
            _, _, environment = launch(stack)
            assert environment["resolved_cache"] == NO_PREFIX_CACHE
            assert environment["options"]["enable_prefix_caching"] is False
            assert not shutdowns
    assert options_log[0]["enable_prefix_caching"] is False
    assert shutdowns == [True]


def test_revision_compatibility_preserves_only_the_named_prior_probes():
    current = {"git_commit": "published-fix", "settings": {"batch_size": 4}}
    assert "9f1c7de00724d6951c9e28f37757b73ed3077973" in NATIVE_PREFLIGHT_REVISIONS
    for revision in NATIVE_PREFLIGHT_REVISIONS:
        saved = {**current, "git_commit": revision}
        for arm in NATIVE_ARMS:
            native_probe = {"arm": arm, "identity": saved}
            assert probe_matches_identity(native_probe, current)
            assert not probe_matches_identity(
                native_probe, {**current, "settings": {"batch_size": 8}}
            )
        assert not probe_matches_identity({"arm": W4_ARMS[0], "identity": saved}, current)


def test_serving_cache_fix_requires_a_clean_published_checkout():
    state = {"commit": "published-fix", "dirty": False}
    check_checkout(state)
    with pytest.raises(Pending, match="clean published revision"):
        check_checkout({**state, "dirty": True})


def test_generator_uses_fresh_processor_and_ignores_post_eos_padding(monkeypatch):
    class Tensor:
        def __init__(self, rows):
            self.rows = rows

        def __getitem__(self, index):
            return Tensor([row[index[1]] for row in self.rows])

        def tolist(self):
            return self.rows

    class Matcher:
        def __init__(self, grammar):
            self.done = False

        def accept_token(self, token):
            assert not self.done
            self.done = token in (151643, 151645)
            return True

        def is_terminated(self):
            return self.done

    from contextlib import nullcontext

    processors = []

    def generate(input_ids, attention_mask, logits_processor, **kwargs):
        assert input_ids.rows == [[151643, 4], [5, 6]]
        assert attention_mask.rows == [[0, 1], [1, 1]]
        processors.extend(logits_processor)
        return Tensor([[151643, 4, 10, 151645, 151643], [5, 6, 11, 12, 151643]])

    monkeypatch.setattr("src.export.runtime.transformers_greedy_options", lambda *a: {})
    monkeypatch.setitem(sys.modules, "xgrammar", SimpleNamespace(GrammarMatcher=Matcher))
    monkeypatch.setitem(
        sys.modules, "xgrammar.contrib.hf", SimpleNamespace(LogitsProcessor=lambda g: object())
    )
    torch = SimpleNamespace(
        tensor=lambda rows, **kwargs: Tensor(rows),
        float16="fp16",
        inference_mode=nullcontext,
        autocast=lambda *a, **kw: nullcontext(),
        cuda=SimpleNamespace(synchronize=lambda: None, max_memory_allocated=lambda: 16),
    )
    tokenizer = SimpleNamespace(
        pad_token_id=151643, eos_token_id=151645, decode=lambda tokens, **kw: str(tokens)
    )
    model = SimpleNamespace(eval=lambda: None, generate=generate)
    infer, _ = make_transformers_generator(
        model, tokenizer, phase4_config(), torch, [151643, 151645], grammar=object()
    )
    prompts = [{"prompt_token_ids": [4]}, {"prompt_token_ids": [5, 6]}]
    first, *_ = infer(prompts)
    replay, *_ = infer(prompts)
    assert replay == first and len(set(processors)) == 2
    assert [r["generated_token_ids"] for r in first] == [[10, 151645], [11, 12, 151643]]
