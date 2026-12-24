import json

from src.data.dedup import digest
from src.evaluation.scoring import score_prediction
from src.repro import canonical, event, timestamp, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def assert_identity(path, identity):
    if path.exists():
        if read_json(path) != identity:
            raise ValueError(
                "Run identity mismatch. Use the original inputs/environment or a new run directory."
            )
    else:
        write_json(path, identity)


def existing_batches(directory, ids, size, identity_digest):
    paths = sorted(directory.glob("batch-*.json"))
    for index, path in enumerate(paths):
        start = index * size
        if path.name != f"batch-{index:06}.json" or start >= len(ids):
            raise ValueError("Batch ledger has gaps or unexpected files")
        batch = read_json(path)
        if (
            batch["identity_sha256"] != identity_digest
            or [row["example_id"] for row in batch["predictions"]] != ids[start : start + size]
        ):
            raise ValueError("Saved batch does not match the ordered run identity")
        yield batch


def generation_run(directory, identity, rows, prompts, generate):
    ids = [row["example_id"] for row in rows]
    if len(ids) != len(set(ids)) or len(ids) != len(prompts):
        raise ValueError("Generation inputs and reference IDs must align uniquely")
    directory.mkdir(parents=True, exist_ok=True)
    assert_identity(directory / "identity.json", identity)
    identity_digest = digest(identity)
    size = identity["settings"]["batch_size"]
    batches = list(existing_batches(directory, ids, size, identity_digest))
    for start in range(len(batches) * size, len(ids), size):
        examples = rows[start : start + size]
        failed_type = None
        try:
            generated, seconds = generate(prompts[start : start + size])
        except Exception as error:
            failed_type = type(error).__name__
            generated = [
                {
                    "raw_text": None,
                    "generated_tokens": 0,
                    "finish_reason": None,
                    "stop_reason": None,
                    "runtime_failure": failed_type,
                }
                for _ in examples
            ]
            seconds = None
        predictions = []
        for example, result in zip(examples, generated, strict=True):
            predictions.append(
                {
                    "run_id": identity["run_id"],
                    "example_id": example["example_id"],
                    "model_revision": identity["settings"]["revisions"]["model_revision"],
                    "tokenizer_revision": identity["settings"]["revisions"]["tokenizer_revision"],
                    "prompt_version": identity["settings"]["prompt_version"],
                    "mode": identity["mode"],
                    "prompt_tokens": example["prompt_tokens"],
                    "batch_index": start // size,
                    **result,
                    **score_prediction(result, example["target"]["calls"], example["tools"]),
                }
            )
        batch = {
            "identity_sha256": identity_digest,
            "batch_seconds": seconds,
            "predictions": predictions,
        }
        write_json(directory / f"batch-{start // size:06}.json", batch)
        batches.append(batch)
        event(
            directory,
            "batch_saved",
            rows=len(predictions),
            batch=start // size,
            seconds=seconds,
            runtime_failure=failed_type,
        )
        if failed_type:
            raise RuntimeError(
                f"vLLM batch failed ({failed_type}); examples were recorded as failures. "
                "Check GPU memory, CUDA driver and the matched serving checks before resuming."
            ) from None
    return batches


def summarize_predictions(directory, identity, rows):
    ids = [row["example_id"] for row in rows]
    batches = list(
        existing_batches(directory, ids, identity["settings"]["batch_size"], digest(identity))
    )
    records = [row for batch in batches for row in batch["predictions"]]
    if not records:
        raise ValueError("No persisted predictions are available")
    for output, example in zip(records, rows):
        output.update(score_prediction(output, example["target"]["calls"], example["tools"]))
    # The batch ledger is the resume source. This file is a materialized snapshot.
    temporary = directory / ".predictions.tmp"
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(canonical(record) + "\n")
    temporary.replace(directory / "predictions.jsonl")
    status = "PASS" if len(records) == len(rows) else "PARTIAL"
    return (
        records,
        batches,
        {
            "status": status,
            "expected": len(rows),
            "observed": len(records),
            "scored_at": timestamp(),
        },
    )
