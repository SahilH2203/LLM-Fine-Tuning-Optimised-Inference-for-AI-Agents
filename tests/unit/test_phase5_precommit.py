import json
import shutil
import subprocess
from copy import deepcopy

import pytest

from src.data.dedup import digest
from src.evaluation.quality import quality_score, transition
from src.evaluation.quality_challenge import content, import_reviews
from src.evaluation.quality_diagnostics import diagnostics
from src.evaluation.quality_protocol import ORDER, settings
from src.evaluation.quality_review import review_page
from src.serving.offline import schema_identity

LOOKUP = {
    "name": "lookup_catalogue",
    "description": "Find a catalogue item by title.",
    "parameters": {
        "type": "object",
        "properties": {"title": {"type": "string"}},
        "required": ["title"],
        "additionalProperties": False,
    },
}
CALL = {"name": "lookup_catalogue", "arguments": {"title": "Pearls"}}


def example(case_id, category, query, calls):
    return {
        "case_id": case_id,
        "category": category,
        "query": query,
        "tools": [LOOKUP],
        "target": {"calls": calls},
        "rationale": "Review the quoted title or whether the tool applies.",
    }


def test_measured_heuristic_balanced_and_multiplicity():
    cases = [
        example("challenge-1", "single-call", "Do you have Pearls?", [CALL]),
        example(
            "challenge-2", "multiple-calls", "Check Pearls BL-32 three separate times.", [CALL] * 3
        ),
        example("challenge-3", "no-applicable-tool", "Refund this 32 dollar purchase.", []),
        example("challenge-4", "missing-required-argument", "Look the book up.", []),
    ]
    result = diagnostics(cases)
    assert result == diagnostics(cases)
    assert result["heuristic_abstention"]["identifier_positive"]["accuracy"] == 0.5
    assert result["overall"]["call_counts"] == {"0": 2, "1": 1, "3": 1}
    assert result["lookup_selected_calls"] == 4
    assert result["identical_duplicate_call_cases"] == result["repeated_name_cases"] == 1
    assert result["tool_selection_frequency"]["lookup_catalogue"] == {
        "offered": 4,
        "selected_calls": 4,
    }


def test_exact_query_schema_shortcut_and_inverse():
    cases = []
    for a in (False, True):
        for b in (False, True):
            case = example(
                f"challenge-{len(cases) + 1}",
                "single-call" if a == b else "no-applicable-tool",
                "Find work AB-CD" if a else "Find work x-A",
                [CALL] if a == b else [],
            )
            if b:
                case["tools"] = [deepcopy(LOOKUP)]
                params = case["tools"][0]["parameters"]
                params["properties"]["work_id"] = {"type": "string"}
                params["required"].append("work_id")
            cases.append(case)
    report = diagnostics(cases)["heuristic_abstention"]
    audit = report["audited_identifier_and_required_id"]
    assert audit["cells"] == [
        {"A": a, "B": b, "positive": int(a == b), "negative": int(a != b)}
        for a in (False, True)
        for b in (False, True)
    ]
    assert audit["equal_predicts_positive"]["accuracy"] == 1
    assert audit["unequal_predicts_positive"]["accuracy"] == 0
    assert report["best_query_schema_pair"]["accuracy"] == 1


@pytest.fixture
def matched_uplift():
    spec = settings()
    contrast = ["B1-AF", "W-FP-C", "matched-serving-base-to-selected-export"]
    assert contrast in spec["primary_pairs"] and contrast not in spec["exploratory_pairs"]
    assert len(spec["arms"]) == 9
    case = example("challenge-1", "single-call", "Do you have Pearls?", [CALL])
    left = quality_score(
        {
            "example_id": "x",
            "prompt_tokens": 100,
            "raw_text": '{"calls":[]}',
            "runtime_failure": None,
            "generated_tokens": 2,
        },
        case,
    )
    right = quality_score({**left, "raw_text": json.dumps({"calls": [CALL]})}, case)
    common = {
        "freeze_sha256": "synthetic",
        "partition": "challenge",
        "settings": {"ids_sha256": digest(["x"])},
        "git": {},
        "categories": [],
        "prompt_buckets": [256],
        "environment": {
            "backend": "vllm",
            "pins": {"vllm": "0.10.2"},
            "environment_sha256": "lock",
            "package_freeze": ["vllm==0.10.2"],
            "hardware": {"name": "T4"},
            "engine_class": "vllm.v1.engine.llm_engine",
            "schema": schema_identity(ORDER),
            "structured_backend": "xgrammar",
            "resolved_fallback_disabled": True,
            "resolved_cache": {"enable_prefix_caching": False},
            "options": {"dtype": "float16", "enable_prefix_caching": False},
        },
    }
    identities = [
        {**deepcopy(common), "arm": arm, "profile": deepcopy(spec["arms"][arm])}
        for arm in contrast[:2]
    ]
    return [left], [right], *identities, contrast[2], True


def test_matched_uplift_is_primary_and_directional(matched_uplift):
    report = transition(*matched_uplift)
    assert report["primary"] and report["direction"] == "W-FP-C minus B1-AF"
    assert report["difference_pp"]["exact_call_accuracy"] == 100


@pytest.mark.parametrize(
    "change",
    [
        "schema",
        "resolved_cache",
        "requested_cache",
        "lock",
        "prompt",
        "hardware",
        "fallback",
        "engine",
    ],
)
def test_matched_uplift_rejects_different_controls(matched_uplift, change):
    _, _, _, wfp, _, _ = matched_uplift
    env = wfp["environment"]
    modifiers = {
        "schema": lambda: env.update(schema=schema_identity("name-first")),
        "resolved_cache": lambda: env["resolved_cache"].update(enable_prefix_caching=True),
        "requested_cache": lambda: env["options"].update(enable_prefix_caching=True),
        "lock": lambda: env["package_freeze"].append("other==1"),
        "prompt": lambda: wfp["settings"].update(prompts_sha256="other"),
        "hardware": lambda: env["hardware"].update(name="other"),
        "fallback": lambda: env.update(resolved_fallback_disabled=False),
        "engine": lambda: env.update(engine_class="other"),
    }
    modifiers[change]()
    with pytest.raises(ValueError, match="matched|requires|differs"):
        transition(*matched_uplift)


def test_local_page_escapes_payload_and_preserves_content_hash(tmp_path):
    row = example("challenge-1", "single-call", "Text </script> for the reviewer.", [CALL])
    row["review"] = {"decision": "PENDING", "content_sha256": digest(content(row))}
    output = tmp_path / "page.html"
    review_page([row], output)
    page = output.read_text(encoding="utf-8")
    body = page.split('id="draft">', 1)[1].split("</script>", 1)[0]
    saved = json.loads(body)["cases"][0]
    assert saved["query"] == row["query"]
    assert saved["content_sha256"] == row["review"]["content_sha256"]
    assert "connect-src 'none'" in page and "localStorage" not in page
    review_page([row], output)
    row["query"] = "Edited text"
    with pytest.raises(ValueError, match="content hash"):
        review_page([row], output)


def test_pending_only_review_preserves_completed_decision(tmp_path):
    approved = example("challenge-1", "single-call", "Find Pearls.", [CALL])
    pending = example("challenge-2", "no-applicable-tool", "Cancel a payment.", [])
    approved["review"] = {
        "decision": "APPROVED",
        "reviewer": "Synthetic Test Reviewer",
        "date": "2027-01-01",
        "notes": "Keep this whitespace. ",
        "content_sha256": digest(content(approved)),
    }
    pending["review"] = {"decision": "PENDING", "content_sha256": digest(content(pending))}
    page = tmp_path / "rereview.html"
    review_page([approved, pending], page, pending_only=True)
    body = page.read_text(encoding="utf-8").split('id="draft">', 1)[1].split("</script>", 1)[0]
    payload = json.loads(body)
    assert payload["pending_only"] is True
    assert payload["presentation"] == ["challenge-2"]
    assert [case["case_id"] for case in payload["cases"]] == ["challenge-1", "challenge-2"]
    assert payload["reviews"]["challenge-1"] == approved["review"]


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node is unavailable for offline review JS tests"
)
def test_review_progress_and_csv_round_trip(tmp_path):
    rows = [
        example("challenge-1", "single-call", 'Find the book "Pearls".', [CALL]),
        example("challenge-2", "no-applicable-tool", "Cancel a payment.", []),
        example("challenge-3", "missing-required-argument", "Find that title.", []),
    ]
    for row in rows:
        row["review"] = {"decision": "PENDING", "content_sha256": digest(content(row))}
    page = tmp_path / "page.html"
    review_page(rows, page)
    html = page.read_text(encoding="utf-8")
    payload = html.split('id="draft">', 1)[1].split("</script>", 1)[0]
    app = html.rsplit("<script>", 1)[1].split("</script>", 1)[0]
    driver = r"""
const assert = require("node:assert/strict");
const elements = new Map();
function element() {
    return {value:"", textContent:"", hidden:false, disabled:false,
            children:[], append(...items) { this.children.push(...items); },
            replaceChildren() { this.children = []; }, setAttribute(){},
            click() { if (!this.disabled && this.onclick) this.onclick(); }};
}
global.document = {
    getElementById(id) {
        if (!elements.has(id)) elements.set(id, element());
        return elements.get(id);
    },
    createElement: element,
    addEventListener() {}
};
document.getElementById("filter").value = "ALL";
document.getElementById("draft").textContent = JSON.stringify(PAYLOAD);
"""
    actions = r"""
assert.equal($("gold").hidden, true);
assert.equal($("case-label").textContent, "Review 1 of 3 · PENDING");
assert.equal($("gold-label").textContent, "");
$("next").click();
assert.equal($("case-label").textContent, "Review 2 of 3 · PENDING");
$("previous").click();
show("challenge-1");
$("reviewer").value = "Synthetic Test Reviewer";
$("date").value = "2027-01-01";
$("approve").click();
assert.equal(decisions.size, 0);
$("reveal").click();
assert.equal($("gold-label").textContent, "challenge-1 · single-call");
assert.ok(!$("case-label").textContent.includes("challenge-1"));
$("reveal").click();
assert.equal($("gold-label").textContent, "");
$("reveal").click();
$("notes").value = 'Checked quote "and a comma,".\nSecond line. ';
$("approve").click();
assert.ok(!$("status").textContent.includes("challenge-1"));
show("challenge-2");
assert.equal($("gold").hidden, true);
assert.equal($("gold-label").textContent, "");
$("flag").click();
$("filter").value = "FLAGGED";
$("filter").onchange();
assert.equal(current, "challenge-2");
const saved = checkpoint();
decisions.clear();
loadCheckpoint(saved);
assert.equal(decisions.size, 2);
assert.equal(effective(byId.get("challenge-3")).decision, "PENDING");
assert.throws(() => loadCheckpoint({...saved, draft_sha256:"wrong"}), /does not belong/);
const edited = JSON.parse(JSON.stringify(saved));
edited.decisions[0][1].content_sha256 = "wrong";
assert.throws(() => loadCheckpoint(edited), /stale/);
process.stdout.write(csvFor());
"""
    script = tmp_path / "review-check.js"
    script.write_text(driver.replace("PAYLOAD", payload) + app + actions, encoding="utf-8")
    result = subprocess.run(["node", str(script)], check=True, capture_output=True)
    exported = tmp_path / "decisions.csv"
    exported.write_bytes(result.stdout)
    imported = list(import_reviews(exported))
    assert [review["decision"] for _, review in imported] == ["APPROVED", "FLAGGED", "PENDING"]
    assert imported[0][1]["notes"] == 'Checked quote "and a comma,".\nSecond line. '
    assert imported[0][1]["reviewer"] == "Synthetic Test Reviewer"
    assert [data for data, _ in imported] == [content(row) for row in rows]
