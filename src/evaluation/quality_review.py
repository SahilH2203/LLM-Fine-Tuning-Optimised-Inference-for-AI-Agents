"""Build a private review page with no network or browser-storage dependency."""

from src.data.dedup import digest
from src.evaluation.quality_challenge import MATERIAL, REVIEW_FIELDS, content
from src.evaluation.quality_protocol import require
from src.repro import canonical

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'; form-action 'none'; base-uri 'none'">
<title>Phase 5 challenge review</title>
<style>
:root { color-scheme: light; font: 16px/1.55 system-ui,sans-serif; color:#172b34; background:#edf3f3 }
* { box-sizing:border-box }
body { margin:0 }
main { max-width:66rem; margin:auto; padding:1.5rem }
header { border-bottom:2px solid #2a5756; padding-bottom:1rem }
h1 { margin:0; font-size:clamp(1.65rem,4vw,2.25rem) }
h2 { margin-top:0; font-size:1.2rem }
h3 { margin:.2rem 0 }
p { margin:.4rem 0 .75rem }
section, article { background:white; border:1px solid #c3d3d2; border-radius:.55rem; padding:1rem; margin-top:1rem }
article { margin:.7rem 0; background:#f9fbfb }
.controls { display:flex; gap:.55rem; flex-wrap:wrap; align-items:center; margin:.55rem 0 }
label { font-weight:600 }
input, textarea, select, button { font:inherit; border:1px solid #63827f; border-radius:.35rem; padding:.35rem .55rem }
button { background:#edf6f4; color:#163d3a; cursor:pointer }
button:disabled { opacity:.55; cursor:default }
button.primary { background:#235c54; color:white }
:focus-visible { outline:3px solid #c15c20; outline-offset:2px }
#query { font-size:1.2rem; white-space:pre-wrap }
#notes { display:block; width:100%; min-height:4rem }
pre { background:#edf3f3; white-space:pre-wrap; overflow-wrap:anywhere; padding:.8rem; border-radius:.35rem }
summary { cursor:pointer }
kbd { font-family:ui-monospace,monospace }
#status { min-height:1.6rem; color:#17443c; font-weight:600 }
</style>
</head>
<body><main>
<header><h1>Phase 5 challenge review</h1><p id="progress" aria-live="polite"></p></header>
<section aria-label="Review session">
<div class="controls">
<label for="reviewer">Reviewer</label><input id="reviewer" autocomplete="name">
<label for="date">Review date</label><input id="date" type="date">
<label for="filter">Show</label><select id="filter"><option value="ALL">All cases</option><option value="PENDING">Pending</option><option value="FLAGGED">Flagged</option></select>
</div>
<div class="controls">
<button id="save">Save progress file</button><label for="resume">Resume from progress file</label><input id="resume" type="file" accept=".json,application/json">
<button id="export">Export review CSV</button>
</div>
<p>Save a progress file before closing. Use the CSV with the Phase 5 review importer. Keep both files private.</p>
<div id="status" role="status"></div>
</section>
<section id="empty" hidden>No cases match this filter.</section>
<section id="case">
<h2 id="case-label"></h2>
<p id="query"></p>
<div id="tools"></div>
<button id="reveal" aria-expanded="false" aria-controls="gold">Reveal expected output and rationale</button>
<div id="gold" hidden><p id="gold-label"></p><pre id="expected"></pre><p id="rationale"></p></div>
<label for="notes">Case notes</label><textarea id="notes"></textarea>
<div class="controls">
<button class="primary" id="approve" disabled>Approve</button><button id="reject">Reject</button><button id="flag">Flag for correction</button>
<button id="previous">Previous</button><button id="next">Next</button>
</div>
<p>Shortcuts <kbd>A</kbd> approve, <kbd>R</kbd> reject, <kbd>F</kbd> flag, <kbd>G</kbd> reveal, <kbd>←</kbd> previous, <kbd>→</kbd> next.</p>
</section>
</main>
<script type="application/json" id="draft">__DRAFT__</script>
<script>
"use strict";
const draft = JSON.parse(document.getElementById("draft").textContent);
const $ = id => document.getElementById(id);
const byId = new Map(draft.cases.map(item => [item.case_id, item]));
const presentation = draft.presentation.map(id => byId.get(id));
const reviewNumbers = new Map(draft.presentation.map((id, index) => [id, index + 1]));
const eligible = new Set(draft.presentation);
const statuses = new Set(["PENDING", "APPROVED", "REJECTED", "FLAGGED"]);
let decisions = new Map();
let current = presentation[0].case_id;
const fields = draft.fields;
const effective = item => decisions.get(item.case_id) || draft.reviews[item.case_id];
if (draft.pending_only) $("filter").value = "PENDING";
const validDate = value => {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(value) || value.startsWith("0000-")) return false;
    const parsed = new Date(value + "T00:00:00Z");
    return Number.isFinite(parsed.getTime()) && parsed.toISOString().slice(0,10) === value;
};
const notify = message => { $("status").textContent = message; };
function saveNote() {
    if ($("case").hidden) return;
    const item = byId.get(current);
    const row = effective(item);
    if (row.notes !== $("notes").value) decisions.set(current, {...row, notes:$("notes").value});
}
function show(id) {
    const visible = presentation.filter(item => $("filter").value === "ALL" || effective(item).decision === $("filter").value);
    const index = visible.findIndex(item => item.case_id === id);
    const active = index < 0 ? 0 : index;
    const tally = new Map();
    for (const item of draft.cases) {
        const decision = effective(item).decision;
        tally.set(decision, (tally.get(decision) || 0) + 1);
    }
    $("progress").textContent = `${draft.cases.length} cases · ${tally.get("APPROVED") || 0} approved · ${tally.get("PENDING") || 0} pending · ${tally.get("FLAGGED") || 0} flagged · ${tally.get("REJECTED") || 0} rejected`;
    $("case").hidden = !visible.length;
    $("empty").hidden = !!visible.length;
    if (!visible.length) return;
    const item = visible[active];
    current = item.case_id;
    $("case-label").textContent = `Review ${reviewNumbers.get(current)} of ${presentation.length} · ${effective(item).decision}`;
    $("query").textContent = item.query;
    $("tools").replaceChildren();
    for (const tool of item.tools) {
        const view = document.createElement("article");
        const heading = document.createElement("h3");
        const description = document.createElement("p");
        heading.textContent = tool.name;
        description.textContent = tool.description;
        view.append(heading, description);
        const list = document.createElement("ul");
        function renderFields(schema, prefix = "") {
            if (schema.type === "array") { renderFields(schema.items, prefix + "[]."); return; }
            if (schema.type !== "object") return;
            for (const [name, field] of Object.entries(schema.properties)) {
                const key = prefix + name;
                const row = document.createElement("li");
                const kind = schema.required.includes(name) ? "required" : "optional";
                const values = field.enum ? " · " + field.enum.map(value => JSON.stringify(value)).join(", ") : "";
                row.textContent = `${key} · ${kind} · ${field.type}${values}`;
                list.append(row);
                renderFields(field, key + (field.type === "array" ? "" : "."));
            }
        }
        renderFields(tool.parameters);
        const details = document.createElement("details");
        const summary = document.createElement("summary");
        const source = document.createElement("pre");
        summary.textContent = "Complete JSON schema";
        source.textContent = JSON.stringify(tool.parameters, null, 2);
        details.append(summary, source);
        view.append(list, details);
        $("tools").append(view);
    }
    $("gold").hidden = true;
    $("gold-label").textContent = "";
    $("expected").textContent = "";
    $("rationale").textContent = "";
    $("reveal").textContent = "Reveal expected output and rationale";
    $("reveal").setAttribute("aria-expanded", "false");
    $("approve").disabled = true;
    $("notes").value = effective(item).notes;
    $("previous").disabled = active === 0;
    $("next").disabled = active + 1 === visible.length;
    $("previous").onclick = () => { saveNote(); show(visible[active - 1].case_id); };
    $("next").onclick = () => { saveNote(); show(visible[active + 1].case_id); };
}
function decide(decision) {
    if ($("case").hidden || decision === "APPROVED" && $("gold").hidden) return;
    const reviewer = $("reviewer").value.trim(), date = $("date").value;
    if (!reviewer || !validDate(date)) {
        notify("Enter an attributable reviewer name and a valid review date first.");
        return;
    }
    const item = byId.get(current);
    decisions.set(current, {content_sha256:item.content_sha256, decision, reviewer, date, notes:$("notes").value});
    notify(`Review ${reviewNumbers.get(current)} marked ${decision.toLowerCase()}.`);
    show(current);
}
function csvCell(value) {
    return '"' + String(value).replaceAll('"', '""') + '"';
}
function csvFor() {
    const rows = draft.cases.map(item => {
        const row = {...item, ...effective(item), tools:JSON.stringify(item.tools), target:JSON.stringify(item.target)};
        return fields.map(key => csvCell(row[key])).join(",");
    });
    return [fields.join(","), ...rows].join("\r\n") + "\r\n";
}
function checkpoint() {
    return {format:1, draft_sha256:draft.sha256, current, reviewer:$("reviewer").value,
            date:$("date").value, filter:$("filter").value, decisions:[...decisions.entries()]};
}
function loadCheckpoint(saved) {
    if (saved.format !== 1 || saved.draft_sha256 !== draft.sha256 || !Array.isArray(saved.decisions) ||
        !eligible.has(saved.current) || !["ALL","PENDING","FLAGGED"].includes(saved.filter) ||
        typeof saved.reviewer !== "string" || typeof saved.date !== "string" || (saved.date && !validDate(saved.date))) {
        throw Error("Progress file does not belong to this draft or has invalid settings.");
    }
    const loaded = new Map();
    for (const [id, row] of saved.decisions) {
        const item = byId.get(id);
        if (!eligible.has(id) || loaded.has(id) || !row || row.content_sha256 !== item.content_sha256 ||
            !statuses.has(row.decision) || typeof row.notes !== "string" || typeof row.reviewer !== "string" ||
            typeof row.date !== "string" || (row.decision !== "PENDING" && (!row.reviewer.trim() || !validDate(row.date)))) {
            throw Error("Progress file contains an invalid or stale case decision.");
        }
        loaded.set(id, {decision:row.decision, reviewer:row.reviewer, date:row.date, notes:row.notes, content_sha256:item.content_sha256});
    }
    decisions = loaded;
    $("reviewer").value = saved.reviewer;
    $("date").value = saved.date;
    $("filter").value = saved.filter;
    show(saved.current);
}
function download(name, value, type) {
    const url = URL.createObjectURL(new Blob([value], {type}));
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$("filter").onchange = () => { saveNote(); show(current); };
$("reveal").onclick = () => {
    const item = byId.get(current), opening = $("gold").hidden;
    $("gold").hidden = !opening;
    $("gold-label").textContent = opening ? `${item.case_id} · ${item.category}` : "";
    $("expected").textContent = opening ? JSON.stringify(item.target, null, 2) : "";
    $("rationale").textContent = opening ? item.rationale : "";
    $("reveal").textContent = opening ? "Hide expected output and rationale" : "Reveal expected output and rationale";
    $("reveal").setAttribute("aria-expanded", String(opening));
    $("approve").disabled = !opening;
};
$("approve").onclick = () => decide("APPROVED");
$("reject").onclick = () => decide("REJECTED");
$("flag").onclick = () => decide("FLAGGED");
$("save").onclick = () => {
    saveNote();
    download("phase5-review-progress.json", JSON.stringify(checkpoint(), null, 2), "application/json");
};
$("export").onclick = () => {
    saveNote();
    download("phase5-review-decisions.csv", csvFor(), "text/csv;charset=utf-8");
};
$("resume").onchange = async event => {
    const file = event.target.files[0];
    if (!file) return;
    try {
        const saved = JSON.parse(await file.text());
        loadCheckpoint(saved);
        notify("Progress loaded. Save a new copy before closing.");
    } catch (error) {
        notify(error.message);
    } finally {
        event.target.value = "";
    }
};
document.addEventListener("keydown", event => {
    if (event.ctrlKey || event.altKey || event.metaKey || event.repeat || $("case").hidden ||
        ["INPUT","TEXTAREA","SELECT"].includes(event.target.tagName)) return;
    const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
    const actions = {a:"approve", r:"reject", f:"flag", g:"reveal", ArrowLeft:"previous", ArrowRight:"next"};
    if (Object.hasOwn(actions, key)) { event.preventDefault(); $(actions[key]).click(); }
});
show(current);
</script></body></html>
"""


def review_page(cases, output, *, pending_only=False):
    require(bool(cases), "Review page requires challenge cases")
    rows = [{**content(case), "content_sha256": digest(content(case))} for case in cases]
    require(len({row["case_id"] for row in rows}) == len(rows), "Duplicate case identifiers")
    reviews = {}
    for case, row in zip(cases, rows, strict=True):
        review = case["review"]
        require(
            review["decision"] in ("PENDING", "APPROVED", "REJECTED", "FLAGGED")
            and review["content_sha256"] == row["content_sha256"],
            "Review decision or content hash differs from the draft",
        )
        reviews[row["case_id"]] = {
            **dict.fromkeys(("reviewer", "date", "notes"), ""),
            **{field: review[field] for field in REVIEW_FIELDS if field in review},
        }
    # Original ordering interleaves categories. A stable presentation order
    # prevents the review number itself identifying the category.
    presentation = sorted(
        (
            case_id
            for case_id, review in reviews.items()
            if not pending_only or review["decision"] == "PENDING"
        ),
        key=lambda case_id: digest(["phase5-review", case_id]),
    )
    require(bool(presentation), "No cases to review")
    payload = canonical(
        {
            "cases": rows,
            "presentation": presentation,
            "reviews": reviews,
            "pending_only": pending_only,
            "sha256": digest([rows, reviews, presentation]),
            "fields": [*MATERIAL, *REVIEW_FIELDS],
        }
    )
    page = PAGE.replace("__DRAFT__", payload.replace("<", r"\u003c"))
    if output.exists():
        require(
            output.read_bytes() == page.encode("utf-8"), f"Preserve existing review page: {output}"
        )
    else:
        with output.open("x", encoding="utf-8", newline="") as stream:
            stream.write(page)
