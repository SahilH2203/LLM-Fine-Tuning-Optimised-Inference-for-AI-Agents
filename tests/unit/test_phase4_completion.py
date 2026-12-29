import json
import sys
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts.phase4_completion import (
    NATIVE_ARMS,
    REPLAY_BASE_REVISION,
    SERVING_ARMS,
    W4_REPLAY_FILES,
    check_checkout,
    preflight,
    preflight_path,
    probe_matches_identity,
    replay_probe_batches,
    reviewed_preflight,
    w4_replay_source_sha256,
)
from src.data.dedup import digest
from src.evaluation.completion import (
    NATIVE_CONSTRAINT,
    ORDER,
    native_pair,
    overlay_lines,
    serving_pair,
)
from src.evaluation.scoring import score_prediction
from src.evaluation.selection import phase4_config
from src.export.completion import archive_reference, restore_completion
from src.export.runtime import make_transformers_generator, reset_vllm_prefix_cache
from src.repro import Pending, checksum, write_json
from src.serving.offline import engine_options, schema_identity
from src.serving.quantized import (
    BNB_FORMAT,
    BNB_OPTIONS,
    RUNTIME_STATISTICS,
    WORKER_EVIDENCE,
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


def test_w4_pair_checks_export_backend_and_engine():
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
    right = deepcopy(left)
    right["representation"] = "standalone-bnb-nf4"
    right["environment"]["options"].update(BNB_OPTIONS | WORKER_EVIDENCE)
    right["environment"]["quantization"] = {
        **BNB_FORMAT,
        "packed_linear_layers": 2,
        "block_sizes": [64],
        "runtime_statistics": RUNTIME_STATISTICS,
    }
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


def test_severe_w4_probe_requires_explicit_review(tmp_path):
    config = phase4_config()
    config["phase4"]["completion"]["serving_probe_count"] = 4
    args = SimpleNamespace(arm="w4-vllm-greedy", review_sha256=None, accept_degradation=False)
    identity = {
        "git_commit": REPLAY_BASE_REVISION,
        "mode": "greedy",
        "settings": {"batch_size": 4},
        "environment": {},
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
    legacy = tmp_path / "preflight" / args.arm / "preflight.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b'{"status":"PASS"}\n')
    args.review_sha256 = checksum(legacy)
    with pytest.raises(Pending, match="Review"):
        reviewed_preflight(tmp_path, args)

    def infer(batch):
        return [broken] * len(batch), 1, 16

    infer.reset_prefix_cache = lambda: None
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
    args.review_sha256 = checksum(preflight_path(tmp_path, args.arm))
    with pytest.raises(Pending, match="degraded"):
        reviewed_preflight(tmp_path, args, identity)
    args.accept_degradation = True
    assert reviewed_preflight(tmp_path, args, identity)["accepted_degradation"]
    path = preflight_path(tmp_path, args.arm)
    changed = json.loads(path.read_text(encoding="utf-8"))
    changed["replay"]["source_sha256"] = "different"
    write_json(path, changed)
    args.review_sha256 = checksum(path)
    with pytest.raises(Pending, match="current ordered prefix-cache replay"):
        reviewed_preflight(tmp_path, args, identity)


def test_w4_probe_replays_all_batches_with_the_same_initial_cache_and_history():
    events, history = [], [100]
    batches = [list(range(begin, begin + 4)) for begin in range(0, 32, 4)]

    def reset():
        events.append("reset")
        history.clear()

    def infer(batch):
        events.append(batch)
        history.extend(batch)
        # Outputs depend on the cache history, just as in the Kaggle diagnostic.
        return (
            [{"generated_token_ids": [sum(history)], "raw_text": str(row)} for row in batch],
            1,
            2,
        )

    infer.reset_prefix_cache = reset
    first, *_ = infer(batches[0])
    repeated, *_ = infer(batches[0])
    assert first != repeated
    events.clear()
    outputs = list(replay_probe_batches(batches, infer, native=False))
    assert len(outputs) == 8
    assert events == ["reset", *batches, "reset", *batches]


@pytest.mark.parametrize("changed", [{"generated_token_ids": [2]}, {"raw_text": "changed"}])
def test_w4_probe_rejects_token_and_output_changes_after_equal_resets(changed):
    first = {"generated_token_ids": [1], "raw_text": "same"}
    responses = iter(([first], [{**first, **changed}]))

    def infer(batch):
        return next(responses), 1, 2

    infer.reset_prefix_cache = lambda: None
    with pytest.raises(RuntimeError, match="changed generated tokens or outputs in batch 1"):
        list(replay_probe_batches([[0]], infer, native=False))


def test_vllm_reset_requires_no_pending_requests_and_rejects_reset_failure():
    calls = []
    core = SimpleNamespace(has_unfinished_requests=lambda: True)
    engine = SimpleNamespace(llm_engine=core, reset_prefix_cache=lambda: calls.append("reset"))
    with pytest.raises(RuntimeError, match="unfinished requests"):
        reset_vllm_prefix_cache(engine)
    assert not calls
    core.has_unfinished_requests = lambda: False
    reset_vllm_prefix_cache(engine)
    assert calls == ["reset"]
    engine.reset_prefix_cache = lambda: False
    with pytest.raises(RuntimeError, match="rejected"):
        reset_vllm_prefix_cache(engine)


def test_revision_compatibility_preserves_only_the_named_prior_probes():
    saved = {"git_commit": REPLAY_BASE_REVISION, "settings": {"batch_size": 4}}
    current = {**saved, "git_commit": "new"}
    for arm in NATIVE_ARMS:
        assert probe_matches_identity({"arm": arm, "identity": saved}, current)
    w4 = {"arm": SERVING_ARMS[0], "identity": saved, "replay": {"checkout_dirty": True}}
    assert probe_matches_identity(w4, current)
    assert not probe_matches_identity(w4, {**current, "settings": {"batch_size": 8}})
    assert not probe_matches_identity({**w4, "replay": {}}, current)
    assert not probe_matches_identity(
        {**w4, "identity": {**saved, "git_commit": "foreign"}}, current
    )


def test_kaggle_hotfix_allows_only_the_exact_w4_preflight_checkout():
    args = SimpleNamespace(
        stage="preflight", arm=SERVING_ARMS[0], w4_replay_source_sha256=w4_replay_source_sha256()
    )
    state = {
        "commit": REPLAY_BASE_REVISION,
        "dirty": True,
        "status": [f" M {name}" for name in W4_REPLAY_FILES],
    }
    check_checkout(args, state)
    for overrides in (
        {"stage": "run"},
        {"arm": NATIVE_ARMS[0]},
        {"w4_replay_source_sha256": "different"},
    ):
        with pytest.raises(Pending, match="clean published revision"):
            check_checkout(SimpleNamespace(**(vars(args) | overrides)), state)
    with pytest.raises(Pending, match="clean published revision"):
        check_checkout(args, {**state, "status": [*state["status"], " M src/serving/offline.py"]})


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
