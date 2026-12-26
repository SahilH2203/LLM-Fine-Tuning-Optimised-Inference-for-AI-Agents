import hashlib
import json
import math
import re
import shutil
from contextlib import ExitStack
from pathlib import PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

from src.data.dedup import digest
from src.repro import checksum
from src.training.phase3 import CHECKPOINT_FILES, expected_lr

METHODS = ("lora", "qlora")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
LEDGER = "phase3_checksums.json"
TRANSFER = "phase4_transfer.json"
SHA = re.compile(r"[0-9a-f]{64}")


def safe_name(name):
    path = PurePosixPath(name)
    if (
        not name
        or path.as_posix() != name
        or path.is_absolute()
        or ".." in path.parts
        or any(marker in name for marker in ("\\", ":"))
    ):
        raise ValueError(f"Unsafe artifact member {name!r}")
    return name


class Bundle:
    """Read archive or extracted paths without unpickling or bulk extraction."""

    def __init__(self, path, stack):
        self.path = path
        if path.is_dir():
            self.zip = None
            files = [p for p in path.rglob("*") if p.is_file()]
            if any(p.is_symlink() or not p.resolve().is_relative_to(path.resolve()) for p in files):
                raise ValueError("Artifact directory contains a link outside its layout")
            names = [p.relative_to(path).as_posix() for p in files]
        else:
            self.zip = stack.enter_context(ZipFile(path))
            names = [entry.filename for entry in self.zip.infolist() if not entry.is_dir()]
        self.names = set(map(safe_name, names))
        if len(names) != len(self.names):
            raise ValueError("Duplicate archive member")

    def open(self, name):
        if name not in self.names:
            raise ValueError(f"Missing artifact member {name}")
        return self.zip.open(name) if self.zip else (self.path / name).open("rb")

    def locate(self, leaf):
        matches = [name for name in self.names if PurePosixPath(name).name == leaf]
        if len(matches) != 1:
            raise ValueError(f"Expected one {leaf}, found {len(matches)} in {self.path.name}")
        return matches[0]

    def json(self, name):
        with self.open(name) as stream:
            return json.load(stream)

    def hash(self, name):
        with self.open(name) as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    def verify(self, parent, hashes):
        for name, expected in hashes.items():
            if (
                not SHA.fullmatch(expected)
                or self.hash(sibling(parent, safe_name(name))) != expected
            ):
                raise ValueError(f"Checksum mismatch for {name}")


def sibling(anchor, member):
    return (PurePosixPath(anchor).parent / member).as_posix()


def package_versions(lines):
    versions = {}
    for line in lines:
        name, separator, version = line.partition("==")
        key = re.sub(r"[-_.]+", "-", name).lower()
        if not separator or not version or "://" in line or key in versions:
            raise ValueError("Invalid or duplicate freeze entry")
        versions[key] = version
    return versions


def evidence(bundle, method, config, training):
    marker = bundle.locate("evidence_checksums.json")
    hashes = bundle.json(marker)
    expected = {
        "training_summary.json",
        "training_curves.csv",
        "manifest.json",
        "cuda.json",
        "training.freeze.txt",
        "result.json",
        "cpu_checks.json",
        "adapter_reload.json",
        "checkpoint_inventory.json",
    }
    if set(hashes) != expected:
        raise ValueError("Incomplete evidence checksum coverage")
    bundle.verify(marker, hashes)
    documents = {
        name[:-5]: bundle.json(sibling(marker, name)) for name in expected if name.endswith(".json")
    }
    with bundle.open(sibling(marker, "training.freeze.txt")) as stream:
        lines = stream.read().decode().splitlines()
    summary = documents["training_summary"]
    identity = summary["identity"]
    runtime, data = identity["runtime"], identity["data"]
    result = documents["result"]
    manifest = documents["manifest"]
    reload = documents["adapter_reload"]
    if (
        (identity["method"], identity["execution"], summary["step"]) != (method, "full", 1250)
        or (result["status"], result["method"], result["execution"], result["global_step"])
        != ("PASS", method, "full", 1250)
        or not result["adapter_changed"]
        or (reload["status"], reload["method"], reload["step"], reload["adapter_sha256"])
        != ("PASS", method, 1250, summary["adapter_sha256"])
        or manifest["git"]["commit"] != config["training_revision"]
        or manifest["git"]["dirty"] is not False
        or runtime["git_commit"] != config["training_revision"]
        or manifest["runtime"] != runtime
        or runtime["freeze_sha256"] != digest(lines)
        or data["revisions"] != training["revisions"]
        or data["frozen"] != training["experiment"]["frozen"]
        or identity["training"] != training["training"]
        or identity["experiment"] != training["experiment"]
        or data["files"] != config["token_files"]
        or (data["seed"], data["prompt_version"], data["effective_batch"], data["limits"])
        != (training["seed"], training["prompt_version"], 16, training["limits"])
        or identity["executed_order_sha256"] != config["executed_order_sha256"]
        or identity["gradient_checkpointing_kwargs"] != {"use_reentrant": False}
        or summary["counts"]["trainable"] != training["experiment"]["expected_trainable"]
        or not SHA.fullmatch(summary["initial_adapter_sha256"])
    ):
        raise ValueError(f"{method} evidence identity is incompatible with the frozen experiment")
    steps = summary["steps"]
    validation = summary["validation"]
    if (
        [row["step"] for row in steps] != list(range(1, 1251))
        or summary["next_position"] != 20_000
        or [(row["step"], row["examples"], row["supervised_tokens"]) for row in validation]
        != [(625, 1000, 39938), (1250, 1000, 39938)]
        or any(not math.isfinite(row["loss"]) or row["loss"] < 0 for row in validation)
        or any(not math.isfinite(row["loss"]) or row["loss"] < 0 for row in steps)
        or not math.isclose(summary["training_seconds"], sum(row["seconds"] for row in steps))
        or not math.isclose(summary["seconds_per_step"], summary["training_seconds"] / 1250)
        or any(
            summary[key] != max(row[field] for row in steps)
            for key, field in (
                ("peak_allocated_bytes", "peak_allocated_bytes"),
                ("peak_reserved_bytes", "peak_reserved_bytes"),
                ("peak_device_used_bytes", "device_used_bytes"),
            )
        )
    ):
        raise ValueError(f"{method} evidence has invalid step, validation or resource metrics")
    for row in steps:
        lr = expected_lr(
            row["step"] - 1,
            1250,
            training["training"]["warmup_ratio"],
            training["training"]["learning_rate"],
        )
        if (
            row["examples"] != 16
            or not 0 < row["supervised_tokens"] <= row["input_tokens"] <= 16 * 2048
            or not math.isclose(row["learning_rate"], lr, rel_tol=1e-9, abs_tol=1e-15)
        ):
            raise ValueError("Per-step schedule or token counts are invalid")
    if [sum(row[k] for row in steps) for k in ("input_tokens", "supervised_tokens")] != [
        7948234,
        802690,
    ]:
        raise ValueError("Training token totals differ from the frozen schedule")
    columns = ("step", "examples", "input_tokens", "supervised_tokens")
    if digest([[row[k] for k in columns] for row in steps]) != config["step_tokens_sha256"]:
        raise ValueError("Per-step tokens differ from the independently frozen order")
    documents["checksums"] = hashes
    documents["versions"] = package_versions(lines)
    return documents


def compare_evidence(left, right, config):
    versions = [entry["versions"] for entry in (left, right)]
    difference = {
        name: [arm.get(name) for arm in versions]
        for name in sorted(versions[0].keys() | versions[1].keys())
        if versions[0].get(name) != versions[1].get(name)
    }
    if difference not in ({}, config["expected_freeze_difference"]):
        raise ValueError(f"Unexpected training dependency discrepancies: {sorted(difference)}")
    summaries = [item["training_summary"] for item in (left, right)]
    identities = []
    for summary in summaries:
        adjusted = {k: v for k, v in summary["identity"].items() if k not in {"method", "runtime"}}
        adjusted["runtime"] = {
            k: v for k, v in summary["identity"]["runtime"].items() if k != "freeze_sha256"
        }
        identities.append(adjusted)
    freeze_hashes = [row["identity"]["runtime"]["freeze_sha256"] for row in summaries]
    if (freeze_hashes[0] != freeze_hashes[1]) != bool(difference):
        raise ValueError("Freeze hash discrepancy is inconsistent with the dependency comparison")
    fields = ("step", "learning_rate", "examples", "input_tokens", "supervised_tokens")
    if (
        identities[0] != identities[1]
        or summaries[0]["initial_adapter_sha256"] != summaries[1]["initial_adapter_sha256"]
        or [[row[k] for k in fields] for row in summaries[0]["steps"]]
        != [[row[k] for k in fields] for row in summaries[1]["steps"]]
    ):
        raise ValueError("Full runs differ beyond method and the disclosed dependency discrepancy")
    return {
        "status": "MATCH_WITH_DISCLOSED_DEPENDENCY_DIFFERENCE"
        if difference
        else "EXACT_ENVIRONMENT_MATCH",
        "strict_environment_match": not difference,
        "dependency_differences": difference,
        "freeze_sha256": dict(zip(METHODS, freeze_hashes, strict=True)),
        "initial_adapter_sha256": summaries[0]["initial_adapter_sha256"],
        "matched_identity": identities[0],
        "resources": {
            method: {
                k: summary[k]
                for k in (
                    "training_seconds",
                    "seconds_per_step",
                    "peak_allocated_bytes",
                    "peak_reserved_bytes",
                    "peak_device_used_bytes",
                    "validation",
                )
            }
            for method, summary in zip(METHODS, summaries, strict=True)
        },
    }


def checkpoints(bundle, documents, steps):
    summary = documents["training_summary"]
    inventory = documents["checkpoint_inventory"]
    entries = {row["step"]: row["files"] for row in inventory}
    if len(entries) != len(inventory) or not set(steps) <= entries.keys():
        raise ValueError("Checkpoint evidence inventory is incomplete or ambiguous")
    found = {}
    for marker in sorted(name for name in bundle.names if PurePosixPath(name).name == LEDGER):
        parent = PurePosixPath(marker).parent.name
        step_match = re.fullmatch(r"checkpoint-(\d+)", parent)
        if not step_match or (step := int(step_match[1])) not in steps:
            continue
        state = bundle.json(sibling(marker, "phase3_state.json"))
        if state["identity"]["execution"] != "full":
            continue
        if state["identity"] != summary["identity"]:
            raise ValueError(f"Checkpoint {step} does not belong to the verified training run")
        if step in found:
            raise ValueError(f"Duplicate full checkpoint {step}")
        hashes = bundle.json(marker)
        if not CHECKPOINT_FILES <= hashes.keys() or not all(
            hashes.get(name) == value for name, value in entries[step].items()
        ):
            raise ValueError(f"Checkpoint {step} checksum ledger differs from evidence inventory")
        bundle.verify(marker, hashes)
        trainer = bundle.json(sibling(marker, "trainer_state.json"))
        if (
            state["step"] != step
            or trainer["global_step"] != step
            or state["next_position"] != step * 16
            or state["steps"] != summary["steps"][:step]
            or state["initial_adapter_sha256"] != summary["initial_adapter_sha256"]
            or (step == 1250 and state["adapter_sha256"] != summary["adapter_sha256"])
        ):
            raise ValueError(f"Checkpoint {step} has inconsistent cursor or training history")
        found[step] = (marker, hashes)
    if set(found) != set(steps):
        raise ValueError(f"Missing full checkpoints: {sorted(set(steps) - found.keys())}")
    return found


def candidate_id(method, step):
    return f"{method}-{step:04d}"


def verify_and_transfer(root, output, config, training, *, transfer=True):
    output.mkdir(parents=True, exist_ok=True)
    locations = {}
    issues = []
    for method in METHODS:
        for kind in ("evidence", "full"):
            try:
                locations[method, kind] = find_input(root, f"phase3_{method}_{kind}")
            except ValueError as error:
                issues.append(str(error))
    if issues:
        raise ValueError("\n".join(issues))
    with ExitStack() as stack:
        sources = {key: Bundle(path, stack) for key, path in locations.items()}
        reports = {
            method: evidence(sources[method, "evidence"], method, config, training)
            for method in METHODS
        }
        comparison = compare_evidence(*reports.values(), config)
        files = {
            method: checkpoints(sources[method, "full"], reports[method], config["candidate_steps"])
            for method in METHODS
        }
        manifest = {
            "protocol": config["protocol"],
            "revisions": training["revisions"],
            "training_revision": config["training_revision"],
            "comparison": comparison,
            "evidence_checksums": {method: reports[method]["checksums"] for method in METHODS},
            "candidates": {},
        }
        copies = []
        for method, candidates in files.items():
            for step, (marker, hashes) in candidates.items():
                key = candidate_id(method, step)
                adapter = {name: hashes[name] for name in ADAPTER_FILES}
                manifest["candidates"][key] = {
                    "method": method,
                    "step": step,
                    "files": adapter,
                    "checkpoint_ledger_sha256": sources[method, "full"].hash(marker),
                    "original_checkpoint_files": hashes,
                }
                copies.extend(
                    (sources[method, "full"], sibling(marker, name), f"adapters/{key}/{name}")
                    for name in adapter
                )
        if transfer:
            destination = output / "phase4_adapters_private.zip"
            if destination.exists():
                raise FileExistsError(destination)
            temporary = destination.with_suffix(".partial")
            with ZipFile(temporary, "x", ZIP_DEFLATED, allowZip64=True) as archive:
                archive.writestr(TRANSFER, json.dumps(manifest, allow_nan=False))
                for source, name, target in copies:
                    with (
                        source.open(name) as src,
                        archive.open(target, "w", force_zip64=True) as dst,
                    ):
                        shutil.copyfileobj(src, dst, length=1024 * 1024)
            with BundleCheck(temporary, config, training["revisions"]):
                pass
            temporary.replace(destination)
    return manifest


def find_input(root, stem):
    candidates = [
        path
        for path in root.rglob(stem + "*")
        if path.name in {stem, stem + ".zip"}
        and not any(
            part.startswith("pytest") or part == "cpu-verification"
            for part in path.relative_to(root).parts[:-1]
        )
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one {stem}.zip or named extracted directory, found {len(candidates)}"
        )
    return candidates[0]


class BundleCheck(ExitStack):
    def __init__(self, path, config, revisions):
        super().__init__()
        try:
            self.bundle = Bundle(path, self)
            self.marker = self.bundle.locate(TRANSFER)
            self.manifest = self.bundle.json(self.marker)
            expected = {
                candidate_id(method, step): (method, step)
                for method in METHODS
                for step in config["candidate_steps"]
            }
            if (
                self.manifest["protocol"] != config["protocol"]
                or self.manifest["revisions"] != revisions
                or self.manifest["training_revision"] != config["training_revision"]
                or set(self.manifest["candidates"]) != expected.keys()
            ):
                raise ValueError("Adapter transfer protocol, revision or candidate set differs")
            allowed = {self.marker}
            for key, (method, step) in expected.items():
                row = self.manifest["candidates"][key]
                if (
                    (row["method"], row["step"]) != (method, step)
                    or set(row["files"]) != set(ADAPTER_FILES)
                    or any(
                        row["original_checkpoint_files"].get(k) != v
                        for k, v in row["files"].items()
                    )
                ):
                    raise ValueError("Adapter transfer candidate mismatch")
                hashes = {f"adapters/{key}/{name}": sha for name, sha in row["files"].items()}
                self.bundle.verify(self.marker, hashes)
                allowed.update(sibling(self.marker, name) for name in hashes)
            if self.bundle.names != allowed:
                raise ValueError("Transfer contains files outside the adapter-only layout")
        except BaseException:
            self.close()
            raise

    def materialize(self, key, directory):
        if key not in self.manifest["candidates"]:
            raise ValueError("Unknown adapter candidate")
        target = directory / key
        target.mkdir(parents=True, exist_ok=True)
        for name, expected in self.manifest["candidates"][key]["files"].items():
            path = target / name
            if not path.exists():
                with self.bundle.open(sibling(self.marker, f"adapters/{key}/{name}")) as src:
                    with path.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
            if checksum(path) != expected:
                raise ValueError("Staged adapter checksum differs")
        return target
