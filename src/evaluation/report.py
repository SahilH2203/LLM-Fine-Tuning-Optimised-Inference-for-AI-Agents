import json

from src.repro import checksum

PILOTS = ("pilot-lora", "pilot-qlora")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect_report(paths):
    runs = []
    ids = set()
    for path in paths:
        path = path.resolve()
        manifest_file = path / "manifest.json"
        manifest = read(manifest_file)
        if manifest["run_id"] in ids:
            raise ValueError("A report cannot contain the same run twice")
        ids.add(manifest["run_id"])
        result_path = path / "result.json"
        result = None
        if "result.json" in manifest["artifact_checksums"]:
            if checksum(result_path) != manifest["artifact_checksums"]["result.json"]:
                raise ValueError(f"Evidence checksum mismatch for {manifest['run_id']}")
            result = read(result_path)
        runs.append(
            {
                "manifest": str(manifest_file),
                "manifest_sha256": checksum(manifest_file),
                "run_id": manifest["run_id"],
                "stage": manifest["stage"],
                "parent_run_id": manifest["parent_run_id"],
                "status": manifest["status"],
                "container_image_id": manifest.get("container_image_id"),
                "result": result,
                "git": manifest["git"],
                "revisions": manifest["revisions"],
                "seed": manifest["seed"],
                "packages": manifest["inventory"]["packages"],
                "gpu": manifest["inventory"]["gpus"],
                "cuda": manifest["cuda"],
                "driver_cuda": manifest["inventory"]["cuda_driver_max"],
                "training": manifest["resolved_config"]["training"],
            }
        )
    arms = {
        stage: [run for run in runs if run["stage"] == stage and run["status"] == "PASS"]
        for stage in PILOTS
    }
    matched = {"status": "PENDING", "reason": "Supply one completed pilot per arm"}
    if all(len(arms[stage]) == 1 for stage in PILOTS):
        left, right = (arms[stage][0] for stage in PILOTS)
        same = all(
            left[key] == right[key]
            for key in (
                "seed",
                "revisions",
                "packages",
                "cuda",
                "training",
                "git",
                "driver_cuda",
            )
        )
        same = (
            same
            and left["cuda"] is not None
            and left["result"]["fixture_sha256"] == right["result"]["fixture_sha256"]
        )
        matched = {
            "status": "PASS" if same else "FAIL",
            "reason": "Matching inputs, settings and runtime"
            if same
            else "Pilot fixture, settings, runtime or source differ",
            "run_ids": [left["run_id"], right["run_id"]],
        }
    return {"runs": runs, "matched_pilots": matched}
