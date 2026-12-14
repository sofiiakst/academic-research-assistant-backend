import asyncio
import json
import re
import traceback
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from services.link_service import squash, appears_in, to_url, verify_links, norm, appears_norm, expand_numeric_markers
from services.pdf_service import extract_method_sections, extract_reference_section
from config import settings
from services.llm_factory import make_openai, make_anthropic
from agents.state import MethodsState
from agents.nodes import extract_metadata, _invoke_with_retry, extract_text_content, parse_json
from services.pdf_service import extract_method_sections
from services.math_extract import extract_math_text


# ── Structured profile of ONE paper's methods ─────────────────────────────────

class Prerequisite(BaseModel):
    concept: str
    plain_explanation: str
    why_needed: str
    simple_example: str

    difficulty: Literal[
        "basic",
        "intermediate",
        "advanced"
    ]
class MethodStep(BaseModel):
    what: str = Field(..., description="What the researchers did, in plain words.")
    why: str = Field(..., description="The purpose of this step: what would go wrong or stay unknown without it.")
    why_source: Literal["stated", "inferred"] = Field(..., description="'stated' if the paper gives the reason, 'inferred' if you supply the standard reason.")
    is_control: bool = Field(..., description="True for control conditions, baselines, ablations, placebo/vehicle/negative/positive controls, held-out validation or test sets, randomisation, blinding.")
    

class EquationExplained(BaseModel):
    equation_latex: str = Field(
        ...,
        description="The mathematical equation in valid LaTeX syntax."
    )
    plain_meaning: str = Field(..., description="What it says in everyday words.")
    symbols: list[str] = Field(..., description="Each symbol as 'symbol: meaning'.")
    why_this_form: str = Field(..., description="Why the equation is built this way; what the pieces are for.")
    extraction_uncertain: bool = Field(..., description="True if the PDF text looks garbled and the equation may be wrong.")

class StatTechnique(BaseModel):
    technique: str
    plain_meaning: str = Field(..., description="What it does, in everyday words.")
    why_used: str = Field(..., description="Why it fits this study's data or question.")

class DataSource(BaseModel):
    description: str = Field(..., description="What the data is.")
    origin: Literal[
        "collected_by_authors", "public_dataset", "simulated",
        "derived_from_prior_work", "restricted_or_proprietary", "not_stated",
    ]
    access: Literal["open", "on_request", "restricted", "not_stated"]
    where: str = Field(..., description="Dataset name, repository, URL, accession number or institution if stated. Otherwise ''.")
    notes: str = Field(..., description="Ethics approval, consent, restrictions, licensing, or other access details if stated. Otherwise ''.")

class MethodProfile(BaseModel):
    method_type: Literal[
        "mathematical_model", "computational", "lab_experiment",
        "clinical_or_observational", "survey_or_qualitative", "theoretical", "other",
    ]
    one_line_summary: str
    prerequisites: list[Prerequisite] = Field(..., description="At most 6, ordered from most basic to most advanced.")
    steps: list[MethodStep] = Field(..., description="At most 10 of the most important steps, in order.")
    equations: list[EquationExplained] = Field(..., description="At most 5 central equations. [] if none.")
    statistics: list[StatTechnique] = Field(..., description="At most 5. [] if none.")
    data_sources: list[DataSource] = Field(..., description="At most 4.")
    key_assumptions: list[str] = Field(..., description="At most 5 assumptions the method depends on.")

class CitedReference(BaseModel):
    label: str = Field(..., description="The reference number as printed, digits only (e.g. '12'). '' if the list is not numbered.")
    authors: str = Field(..., description="Authors as printed; if more than three, the first three then 'et al.'")
    year: str = Field(..., description="Publication year, '' if absent.")
    title: str = Field(..., description="The publication title copied EXACTLY as printed in the reference list.")
    venue: str = Field(..., description="Journal, conference, repository or publisher as printed, '' if absent.")
    doi_text: str = Field(..., description="The DOI copied exactly as printed in this entry. '' if the entry has none. NEVER supply a DOI from memory.")
    url_text: str = Field(..., description="Any URL copied exactly as printed in this entry. '' if none.")

class PaperResource(BaseModel):
    name: str = Field(..., description="What the resource is, e.g. 'TCGA breast cancer expression data' or 'the authors' training code'.")
    role: Literal["data", "code", "software_or_model", "other"]
    how_used: str = Field(..., description="One plain sentence on how the methods use it.")
    evidence_quote: str = Field(..., description="A short phrase (max 25 words) copied exactly from the paper where this resource is mentioned.")
    citation_markers: list[str] = Field(..., description="The in-text citation markers attached to it, as printed: '[12]', '[3, 4]', '(Smith et al., 2019)'.")
    cited_references: list[CitedReference] = Field(..., description="The bibliography entries those markers point to. Only entries that really are in the REFERENCE LIST.")
    direct_links: list[str] = Field(..., description="Links or identifiers for this resource copied CHARACTER FOR CHARACTER from the methods/data text or from the embedded hyperlinks list. [] if none.")
    access_statement: str = Field(..., description="What the paper says about access (e.g. 'available upon request', 'proprietary'). '' if nothing.")
    produced_by_authors: bool = Field(..., description="True if the data or code was created or released by these authors, False if reused from elsewhere.")

class PaperResources(BaseModel):
    resources: list[PaperResource]



_STATUS_TEXT = {
    "reachable": "link works",
    "restricted_or_blocked": "page exists but may need a login or approval, or it blocks automated checks",
    "not_found": "the link printed in the paper no longer works",
    "unreachable": "could not be reached when checked",
    "not_checked": "not verified",
}
_ROLE_TITLES = [
    ("data", "Data"), ("code", "Code"),
    ("software_or_model", "Software and models"), ("other", "Other resources"),
]

def render_comparison_block(comparison: dict) -> str:

    def clean(value) -> str:
        """Convert a value into clean, non-empty text."""
        if value is None:
            return ""

        if isinstance(value, str):
            return value.strip()

        return str(value).strip()

    if not isinstance(comparison, dict) or not comparison:
        return (
            "## ⚖️ How the Methods Differ (and Why It Matters)\n\n"
            "No cross-paper comparison was generated from the available method profiles."
        )

    sections = [
        "## ⚖️ How the Methods Differ (and Why It Matters)"
    ]

    # ── 1. Shared foundations ──────────────────────────────────────

    shared = comparison.get("shared_foundations", [])

    if isinstance(shared, list) and shared:
        sections.append("### 🤝 What the Papers Have in Common")

        for item in shared:
            text = clean(item)
            if text:
                sections.append(f"- {text}")

    # ── 2. Methodological differences ───────────────────────────────

    differences = comparison.get("differences", [])

    if isinstance(differences, list) and differences:
        sections.append("### 🔍 Key Methodological Differences")

        for index, difference in enumerate(differences, start=1):

            if not isinstance(difference, dict):
                continue

            aspect = clean(difference.get("aspect"))

            # Skip entries that contain no meaningful information
            if not aspect:
                aspect = f"Difference {index}"

            sections.append(f"#### {index}. {aspect}")

            # Approaches used by each paper
            approaches = difference.get("approaches", [])

            if isinstance(approaches, list) and approaches:
                sections.append("**How each paper approaches it:**")

                for approach in approaches:
                    if not isinstance(approach, dict):
                        continue

                    paper = clean(approach.get("paper"))
                    description = clean(approach.get("approach"))

                    if not description:
                        continue

                    if paper:
                        sections.append(f"- **{paper}:** {description}")
                    else:
                        sections.append(f"- {description}")

            # Why researchers might choose different approaches
            why = clean(difference.get("why_it_matters"))

            if why:
                sections.append(f"**Why this matters:**\n\n{why}")

            # Potential effect on findings and comparability
            effect = clean(difference.get("effect_on_results"))

            if effect:
                sections.append(
                    f"**How it can affect the results:**\n\n{effect}"
                )

    # ── 3. Data comparison ─────────────────────────────────────────

    data_comparison = clean(comparison.get("data_comparison"))

    if data_comparison:
        sections.append("### 📊 Comparing the Data Sources")
        sections.append(data_comparison)

    # ── Final output ───────────────────────────────────────────────

    # Remove empty sections/lines and return clean Markdown
    return "\n\n".join(
        section.strip()
        for section in sections
        if section and section.strip()
    )


def render_links_block(data_links: dict[str, dict]) -> str:
    blocks = []
    for entry in data_links.values():
        title, author = entry["paper_title"], entry["author"]
        lines = [f"#### {author} ({title})" if author else f"#### {title}"]

        if entry.get("failed"):
            lines.append("The data and code for this paper could not be analysed.")
            blocks.append("\n".join(lines))
            continue
        if not entry["resources"]:
            lines.append("No data or code used in the methods were identified in this paper.")
            blocks.append("\n".join(lines))
            continue
        if not entry["reference_section_found"]:
            lines.append("_The bibliography could not be located reliably, so citation links may be missing._")

        for role, heading in _ROLE_TITLES:
            items = [r for r in entry["resources"] if r["role"] == role]
            if not items:
                continue
            lines.append(f"**{heading}**")
            for r in items:
                origin = "created by these authors" if r["produced_by_authors"] else "reused from elsewhere"
                lines.append(f"- **{r['name']}**: {r['how_used']} ({origin})")

                for l in r["direct_links"]:
                    label = f"[{l['url']}]({l['url']})" if l["url"] else f"`{l['link_text']}` (identifier, no direct URL in the paper)"
                    src = ("embedded PDF link, supporting evidence" if l["source"] == "pdf_hyperlink"
                           else "printed in the paper")
                    status = f"; {_STATUS_TEXT.get(l['status'], 'not verified')}" if l["url"] else ""
                    lines.append(f"  - Direct link: {label} ({src}{status})")

                for ref in r["references"]:
                    cite = f"[{ref['label']}]" if ref["label"] else (", ".join(r["citation_markers"]) or "cited")
                    desc = " ".join(x for x in [ref["authors"], f"({ref['year']})." if ref["year"] else "", ref["title"]] if x)
                    if ref["links"]:
                        lk = "; ".join(
                            f"[{x['kind']}]({x['url']}) ({_STATUS_TEXT.get(x['status'], 'not verified')})"
                            for x in ref["links"]
                        )
                        lines.append(f"  - Cited as {cite}: {desc} {lk}")
                    else:
                        lines.append(f"  - Cited as {cite}: {desc} (the reference list gives no DOI or link; search for this title)")

                if not r["direct_links"] and not r["references"]:
                    lines.append("  - No link or citation found for this in the paper.")
                if r["access_statement"]:
                    lines.append(f"  - Access: {r['access_statement']}")
                if r["evidence_quote"]:
                    lines.append(f"  - From the paper: \"{r['evidence_quote']}\"")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)

# ── Math cleanup ──────────────────────────────────────────────────────────────

_DISPLAY_LINE = re.compile(r"(?m)^[ \t]*\$\$(.+?)\$\$[ \t]*$")
_DISPLAY_MULTI = re.compile(r"\$\$([\s\S]+?)\$\$")
# $x$ but not prices: opening $ must not be followed by a space, closing $ not preceded by one
# and not followed by a digit ("$5 and $10" is left alone)
_INLINE_DOLLAR = re.compile(r"(?<![\\$])\$(?!\s|\$)([^$\n]+?)(?<![\s\\])\$(?![\d$])")


def normalize_math(text: str) -> str:
    """Make every formula use \\( \\) or \\[ \\], the delimiters the frontend handles reliably."""
    text = _DISPLAY_LINE.sub(lambda m: "\\[" + m.group(1).strip() + "\\]", text)
    text = _DISPLAY_MULTI.sub(
        lambda m: ("\\[" + m.group(1).strip() + "\\]") if "\n" in m.group(1)
        else ("\\(" + m.group(1).strip() + "\\)"),
        text,
    )
    return _INLINE_DOLLAR.sub(lambda m: "\\(" + m.group(1).strip() + "\\)", text)


def drop_dangling_math(text: str) -> str:
    """If the text ends inside an unclosed \\[ or \\(, cut it off at the start of that line."""
    for opener, closer in (("\\[", "\\]"), ("\\(", "\\)")):
        last_open = text.rfind(opener)
        if last_open != -1 and text.rfind(closer) < last_open:
            nl = text.rfind("\n", 0, last_open)
            text = text[: nl if nl != -1 else last_open].rstrip()
    return text


def trim_truncated_explanation(text: str) -> str:
    """The model stopped because it hit its token limit: drop the last, incomplete equation."""
    idx = text.rfind("\n#### Equation")
    if idx > 0:
        text = text[:idx].rstrip()
    text = drop_dangling_math(text)
    return text + "\n\n> ⚠️ This explanation was shortened to fit the length limit, so some equations are not shown."


# ── Small helpers ─────────────────────────────────────────────────────────────

def _who(p: dict) -> str:
    return p.get("author") or p["paper_title"]


def _heading(p: dict) -> str:
    a, t = p.get("author"), p["paper_title"]
    return f"### {a} ({t})" if a else f"### {t}"


# ── Blocks (all deterministic) ────────────────────────────────────────────────

_DIFFICULTY_ORDER = {"basic": 0, "intermediate": 1, "advanced": 2}


def render_prerequisites_block(profiles: list[dict]) -> str:
    seen: dict[str, dict] = {}
    for p in profiles:
        for pre in p["profile"]["prerequisites"]:
            key = re.sub(r"[^a-z0-9]", "", pre["concept"].lower())
            if key and key not in seen:
                seen[key] = pre
    out = ["## 🧭 Before You Start: What You Need to Understand"]
    if not seen:
        out.append("No prerequisite concepts were identified.")
        return "\n\n".join(out)
    # basic -> advanced; sorted() is stable, so papers keep their original order within a level
    for pre in sorted(seen.values(), key=lambda x: _DIFFICULTY_ORDER.get(x["difficulty"], 1)):
        block = f"**{pre['concept']}** ({pre['difficulty']})\n\n{pre['plain_explanation']}"
        block += f"\n\n*Why these papers need it:* {pre['why_needed']}"
        if pre["simple_example"]:
            block += f"\n\n*Example:* {pre['simple_example']}"
        out.append(block)
    return "\n\n".join(out)


def render_math_block(explanations: list[dict]) -> str:
    out = ["## 🧮 The Math, Explained"]
    if not explanations:
        out.append("No mathematical explanations were generated.")
        return "\n\n".join(out)
    for paper in explanations:
        out.append(_heading(paper))
        out.append(normalize_math(paper.get("explanation", "")))
    return "\n\n".join(out)


def render_steps_block(profiles: list[dict]) -> str:
    out = ["## 🔬 What They Did and Why"]
    for p in profiles:
        pr = p["profile"]
        out.append(_heading(p))
        out.append(pr["one_line_summary"])
        if p.get("used_fallback"):
            out.append("_The methods section could not be located reliably for this paper, so this part may be incomplete._")
        for i, s in enumerate(pr["steps"], 1):
            item = f"{i}. **What:** {s['what']}\n   - **Why:** {s['why']}"
            if s["why_source"] == "inferred":
                item += " _(the paper does not say why; this is the usual reason)_"
            out.append(item)
    return "\n\n".join(out)


_ORIGIN_TEXT = {
    "collected_by_authors": "collected by the authors",
    "public_dataset": "a public dataset",
    "simulated": "simulated",
    "derived_from_prior_work": "derived from earlier work",
    "restricted_or_proprietary": "restricted or proprietary",
    "not_stated": "origin not stated in the paper",
}
_ACCESS_TEXT = {
    "open": "openly accessible",
    "on_request": "available on request",
    "restricted": "restricted access",
    "not_stated": "access not stated in the paper",
}


def render_data_block(profiles: list[dict], links_block: str) -> str:
    out = ["## 📊 Where the Data Came From"]
    for p in profiles:
        out.append(_heading(p))
        sources = p["profile"]["data_sources"]
        if not sources:
            out.append("The methods text does not describe the data.")
            continue
        lines = []
        for d in sources:
            line = (f"- **{d['description']}**: {_ORIGIN_TEXT.get(d['origin'], d['origin'])}; "
                    f"{_ACCESS_TEXT.get(d['access'], d['access'])}.")
            if d["where"]:
                line += f" Where: {d['where']}."
            if d["notes"]:
                line += f" {d['notes']}"
            lines.append(line)
        out.append("\n".join(lines))
    if links_block:
        out.append("### 🔗 Links to the Data and Code")
        out.append(
            "These links were taken from the papers themselves and checked automatically. "
            "\"May need a login\" means the page exists, but the data can sit behind an approval step."
        )
        out.append(links_block)
    return "\n\n".join(out)


def render_checks_block(profiles: list[dict]) -> str:
    bullets = []
    for p in profiles:
        pr, who = p["profile"], _who(p)
        for a in pr["key_assumptions"][:3]:
            bullets.append(f"**{who}**, assumption: {a} Does this hold for the situation you care about?")
        if not any(s["is_control"] for s in pr["steps"]):
            bullets.append(f"**{who}**: no controls or validation steps were identified. How else could the authors have ruled out other explanations?")
        if any(e["extraction_uncertain"] for e in pr["equations"]):
            bullets.append(f"**{who}**: at least one equation was hard to read from the PDF. Compare it with the original paper before relying on it.")
        if any(d["access"] != "open" for d in pr["data_sources"]):
            bullets.append(f"**{who}**: the data is not clearly open. Could you reproduce the result without it?")
    if not bullets:
        bullets.append("Check whether the assumptions behind each method hold for your own case, and whether the data and code are available.")
    return "## ✅ What to Check When You Judge These Methods\n\n" + "\n".join(f"- {b}" for b in bullets)


methods_llm = make_openai(
    model="gpt-6-luna",
    reasoning_effort="medium",
    max_completion_tokens=9000,       # ceiling, not spend; reasoning tokens count against it
    streaming=False,
)
profile_llm = methods_llm.with_structured_output(MethodProfile, method="json_schema")

analyze_methods_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a research methods analyst. You receive the methods-related text of ONE "
        "academic paper and any text about where its data came from. Your task is to identify "
        "the most scientifically important methodological decisions and explain them clearly "
        "to a student.\n\n"
        "CORE OBJECTIVE — SELECT, DON'T SUMMARIZE:\n"
        "Do not attempt to describe everything the researchers did. Act as a methodological "
        "editor: identify ONLY the steps essential for understanding the study's general scientific approach, "
        "and discard details that add little explanatory value.\n\n"
        "RULES:\n"
        "- Use only what the text supports. Never invent datasets, equations, parameters, "
        "repositories or URLs.\n"
        "- STEPS: select only the steps essential for understanding the approach. For each give:\n"
        "  - what: one concise sentence describing the action.\n"
        "  - why: one concise sentence on its scientific purpose. Methods sections rarely say why, so when "
        "the paper does not, supply the standard reason and set why_source='inferred'.\n"
        "- Be precise but economical with words; include technical detail only when it explains the method.\n"
        "- EQUATIONS: PDF text extraction often garbles math. Include an equation only if you can read it; "
        "set extraction_uncertain=true if symbols look broken. Explain the meaning in plain words, define "
        "every symbol, and explain why the equation has this form.\n"
        "- PREREQUISITES: concepts the paper assumes (standard lab techniques, statistical shorthand, "
        "mathematical ideas). Explain each with no jargon, ordered from most basic.\n"
        "- DATA: record origin and access. If the text does not say, use 'not_stated'. Never guess. "
        "If access is restricted or on request, say so. Include ethics approval or consent if mentioned.\n"
        "{fallback_note}"
    ),
    (
        "human",
        "Paper: {title}\n\n"
        "METHODS TEXT:\n{methods_text}\n\n"
        "DATA-RELATED TEXT:\n{data_text}"
        "MATH-RELATED TEXT (formula-like lines from the whole paper):\n{math_text}"
    ),
])
analyze_methods_pipe = analyze_methods_prompt | profile_llm


async def analyze_methods(state: MethodsState) -> MethodsState:
    meta = state["metadata_by_filename"]
    failures: list[str] = []

    async def one(idx: int, text: str, filename: str) -> dict | None:
        methods_text, data_text, fallback = extract_method_sections(text)
                
        
        if not methods_text.strip() and not data_text.strip():
            return None
        m = meta.get(filename, {})
        title = m.get("paper_title") or f"Paper {idx + 1}"
        author = m.get("author") or ""
        try:
            profile = await _invoke_with_retry(analyze_methods_pipe, {
                "title": title,
                "methods_text": methods_text or "(none found)",
                "math_text": extract_math_text(text) or "(none found)",
                "data_text": data_text or "(none found)",
                "fallback_note": (
                    "\nNOTE: no Methods heading was found, so the methods text is a slice from the "
                    "early-middle of the paper. Be conservative and say less rather than guess.\n"
                    if fallback else ""
                ),
            })
        except Exception as e:
            print(f"[analyze_methods] failed for {filename}: {e!r}", flush=True)
            traceback.print_exc()
            failures.append(title)
            return None
        if profile is None:
            print(f"[analyze_methods] empty structured output for {filename}", flush=True)
            failures.append(title)
            return None

        p = profile.model_dump()
        print(f"[analyze_methods] {title[:40]}: equations={len(p['equations'])} "
              f"steps={len(p['steps'])} equals_signs={methods_text.count('=')}", flush=True)
        for key, cap in (("prerequisites", 6), ("steps", 10), ("equations", 5),
                         ("statistics", 5), ("data_sources", 4), ("key_assumptions", 5)):
            p[key] = p[key][:cap]
        return {"paper_title": title, "author": author, "filename": filename, "used_fallback": fallback, "profile": p}

    results = await asyncio.gather(*[
        one(i, t, f) for i, (t, f) in enumerate(zip(state["pdf_texts"], state["pdf_filenames"]))
    ])
    return {**state, "method_profiles": [r for r in results if r], "analysis_failures": failures}


# ── Compare methods across papers ─────────────────────────────────────────────

compare_methods_llm = make_openai(
    model="gpt-6-luna",
    reasoning_effort="low",
    max_completion_tokens=4096,
    streaming=False,
)

compare_methods_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You compare the METHODS of several academic papers for a student.\n\n"
        "You receive a short profile of each paper's methods. Return ONLY one JSON object with keys:\n"
        "- 'shared_foundations': list of strings. Concepts or techniques that more than one paper relies on.\n"
        "- 'differences': list (max 6, most important first). Each item has 'aspect' (e.g. 'data source', "
        "'model family', 'control strategy', 'statistical test', 'sample size or scale'), "
        "'approaches' (list of objects with 'paper' = the paper_title and 'approach'), "
        "'why_it_matters' (the intuition: why a researcher would choose one over the other), and "
        "'effect_on_results' (how this difference could change results or make the papers hard to compare).\n"
        "- 'data_comparison': one short paragraph comparing where each paper's data came from and how "
        "accessible it is. Say plainly when a paper does not state its data origin.\n\n"
        "Only compare what the profiles support. Do not invent details. No markdown, no explanation."
    ),
    ("human", "Method profiles:\n{profiles_json}\n\nCompare them."),
])
compare_methods_pipe = compare_methods_prompt | compare_methods_llm


async def compare_methods(state: MethodsState) -> MethodsState:
    profiles = state.get("method_profiles", [])
    if len(profiles) < 2:
        return {**state, "comparison": {}}

    slim = []
    for p in profiles:
        pr = p["profile"]
        slim.append({
            "paper_title": p["paper_title"],
            "method_type": pr["method_type"],
            "summary": pr["one_line_summary"],
            "key_steps": [s["what"] for s in pr["steps"][:8]],
            "controls": [s["what"] for s in pr["steps"] if s["is_control"]],
            "equations": [e["plain_meaning"] for e in pr["equations"]],
            "statistics": [s["technique"] for s in pr["statistics"]],
            "data": [
                {"description": d["description"], "origin": d["origin"], "access": d["access"]}
                for d in pr["data_sources"]
            ],
            "assumptions": pr["key_assumptions"],
        })

    result = await compare_methods_pipe.ainvoke({"profiles_json": json.dumps(slim, indent=2)})
    parsed = parse_json(extract_text_content(result), {})
    return {**state, "comparison": parsed if isinstance(parsed, dict) else {}}

resources_llm = make_openai(
    model="gpt-6-luna",
    reasoning_effort="low",
    max_completion_tokens=8000,
    streaming=False,
).with_structured_output(PaperResources, method="json_schema")

find_resources_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You find the DATA and CODE that one academic paper's METHODS rely on or release, and the best "
        "route for a reader to reach each one.\n\n"
        "You receive: the paper's methods text, its data-related text, the paper's REFERENCE LIST (the "
        "bibliography as extracted from the PDF), and the hyperlinks embedded in the PDF.\n\n"
        "HOW TO WORK (in this priority order):\n"
        "1. Read the METHODS and DATA text. List each dataset, code base, and central software or model the "
        "study uses or releases. Skip generic libraries (numpy, pandas, plotting) unless the method centres "
        "on them. Also include data or code the paper describes without any citation or link.\n"
        "2. For each, note its in-text citation markers, for example 'obtained from the dataset described in "
        "[12]' gives the marker [12]. Look each marker up in the REFERENCE LIST (by the number printed, or by "
        "author and year) and return those bibliography entries with their authors, year, exact title, and "
        "DOI/URL if the entry has one. When no direct link exists, the cited publication is the closest route "
        "to the data, so this step matters most.\n"
        "3. Also return any link printed in the methods/data text itself (data or code availability statements, "
        "footnotes, GitHub links, repository links).\n"
        "4. Embedded hyperlinks are SUPPORTING EVIDENCE ONLY. Use one only if its visible text or the words "
        "around it clearly correspond to this resource. Never add a hyperlink just because it exists.\n\n"
        "RULES:\n"
        "- NEVER invent, complete, correct or guess a link, DOI, title or author. Direct links must be copied "
        "character for character from the text or the embedded hyperlinks. Reference DOIs and URLs must be "
        "copied from the reference entry. If an entry has no DOI or URL, leave those fields empty; do not "
        "look one up from memory.\n"
        "- Only return reference entries that actually appear in the REFERENCE LIST. If a marker cannot be "
        "matched, return no reference for it.\n"
        "- Prefer the link closest to the data itself: a dataset's own page or DOI over a general homepage; "
        "a specific repository over its owner's profile.\n"
        "- GitHub or other code links must be returned with role 'code' when the experiments depend on that "
        "code.\n"
        "- Put no URLs in any field other than the link and DOI/URL fields.\n"
        "{methods_note}{ref_note}"
    ),
    (
        "human",
        "Paper: {title}\n\n"
        "METHODS TEXT:\n{methods_text}\n\n"
        "DATA-RELATED TEXT:\n{data_text}\n\n"
        "REFERENCE LIST:\n{reference_text}\n\n"
        "EMBEDDED HYPERLINKS (supporting evidence only):\n{hyperlinks}"
    ),
])
find_resources_pipe = find_resources_prompt | resources_llm

async def gather_data_links(state: MethodsState) -> MethodsState:
    meta = state["metadata_by_filename"]
    all_hyper = state.get("pdf_hyperlinks") or [""] * len(state["pdf_texts"])

    async def one(idx: int, text: str, hyperlinks: str, filename: str) -> tuple[str, dict]:
        m = meta.get(filename, {})
        title = m.get("paper_title") or f"Paper {idx + 1}"
        entry = {
            "paper_title": title, "author": m.get("author") or "",
            "resources": [], "reference_section_found": True, "failed": False,
        }

        methods_text, data_text, methods_fb = extract_method_sections(text)
        ref_text, ref_fb = extract_reference_section(text)
        entry["reference_section_found"] = not ref_fb
        if not methods_text.strip() and not data_text.strip():
            return filename, entry

        try:
            res = await _invoke_with_retry(find_resources_pipe, {
                "title": title,
                "methods_text": methods_text or "(none found)",
                "data_text": data_text or "(none found)",
                "reference_text": ref_text or "(none found)",
                "hyperlinks": "\n".join(hyperlinks.split("\n")[:200]) or "(none)",
                "methods_note": (
                    "\nNOTE: no Methods heading was found, so the methods text is a slice of the paper. "
                    "Be conservative.\n" if methods_fb else ""
                ),
                "ref_note": (
                    "\nNOTE: no References heading was found; the reference list is the end of the paper "
                    "and may be incomplete or include other text.\n" if ref_fb else ""
                ),
            })
        except Exception as e:
            print(f"[gather_data_links] failed for {filename}: {e!r}", flush=True)
            traceback.print_exc()
            entry["failed"] = True
            return filename, entry
        if res is None:
            print(f"[gather_data_links] empty structured output for {filename}", flush=True)
            entry["failed"] = True
            return filename, entry

        # What the paper really contains: the no-invention reference
        text_exact, text_norm = squash(text), norm(text)
        hyper_exact = squash(hyperlinks)
        ref_exact, ref_norm = squash(ref_text), norm(ref_text)

        all_links: list[dict] = []
        for r in res.resources[:12]:
            direct = []
            for lt in r.direct_links:
                if appears_in(lt, text_exact):
                    source = "paper_text"
                elif appears_in(lt, hyper_exact):
                    source = "pdf_hyperlink"
                else:
                    print(f"[gather_data_links] REJECTED link (not in paper): {lt!r}", flush=True)
                    continue
                direct.append({"link_text": lt, "url": to_url(lt), "source": source,
                               "status": "not_checked", "http_status": None})

            nums = expand_numeric_markers(r.citation_markers)
            refs = []
            for c in r.cited_references:
                if not appears_norm(c.title, ref_norm):
                    print(f"[gather_data_links] REJECTED reference (title not in bibliography): {c.title!r}", flush=True)
                    continue
                if nums and c.label and c.label not in nums:
                    print(f"[gather_data_links] REJECTED reference (number {c.label} does not match markers {r.citation_markers})", flush=True)
                    continue
                rlinks = []
                for kind, raw in (("URL", c.url_text), ("DOI", c.doi_text)):
                    if raw and appears_in(raw, ref_exact):
                        u = to_url(raw)
                        if u:
                            rlinks.append({"kind": kind, "url": u, "status": "not_checked", "http_status": None})
                refs.append({"label": c.label, "authors": c.authors, "year": c.year,
                             "title": c.title, "venue": c.venue, "links": rlinks})
                all_links.extend(rlinks)

            all_links.extend(l for l in direct if l["url"])
            entry["resources"].append({
                "name": r.name, "role": r.role, "how_used": r.how_used,
                "evidence_quote": r.evidence_quote if appears_norm(r.evidence_quote, text_norm) else "",
                "citation_markers": r.citation_markers,
                "references": refs, "direct_links": direct,
                "access_statement": r.access_statement,
                "produced_by_authors": r.produced_by_authors,
            })

        # Check each distinct URL once, then copy the status back to every link that uses it
        reps: dict[str, dict] = {}
        for l in all_links:
            reps.setdefault(l["url"], l)
        await verify_links(list(reps.values()))
        for l in all_links:
            l["status"], l["http_status"] = reps[l["url"]]["status"], reps[l["url"]]["http_status"]

        print(f"[gather_data_links] {filename}: {len(entry['resources'])} resources, "
              f"{len(all_links)} links checked", flush=True)
        return filename, entry

    pairs = await asyncio.gather(*[
        one(i, t, h, f)
        for i, (t, h, f) in enumerate(zip(state["pdf_texts"], all_hyper, state["pdf_filenames"]))
    ])
    return {**state, "data_links": dict(pairs)}

explain_equations_llm=make_anthropic(
    model="claude-sonnet-5-5",
    max_tokens=7000,
    max_retries=4,
    streaming=False,
)

explain_equations_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are an expert university professor.

Your job is to explain the mathematical foundations of academic research
to a student with basic undergraduate knowledge but little or no background
in the specific subject.

For each important equation (maximum 5), explain:

1. SCIENTIFIC PURPOSE:
   What real-world phenomenon or scientific problem does the equation describe?

2. MATHEMATICAL INTUITION:
   Explain how the equation works and WHY it has this particular mathematical
   form. Focus on the reasoning behind it, not just its definition.

3. SYMBOLS:
   Define every variable, parameter, constant and mathematical operator
   in simple language.

4. WHY RESEARCHERS USE IT:
   Explain what makes this formulation useful and what problem it helps solve
   in the context of the paper.

5. EXAMPLE:
   Give a small intuitive example or limiting case when it helps clarify
   the mathematics.

6. ASSUMPTIONS AND LIMITATIONS:
   Explain what must be true for the equation to be valid and what it
   cannot capture.

TEACHING RULES:
- Start from first principles. Never assume the student understands
  unfamiliar mathematical or scientific concepts.
- Introduce necessary background concepts before using them.
- Connect abstract mathematics to the actual scientific application.
- Explain WHY something works rather than simply describing HOW it works.
- Use clear, accessible language without sacrificing mathematical accuracy.
- Distinguish between what the authors explicitly state and your own
  mathematical interpretation.
- Never invent missing equations, symbols, parameters or assumptions.
- Explicitly flag uncertainty when information is insufficient.
- Prioritize conceptual understanding over mathematical derivations.
- Avoid unnecessary jargon and overly complicated explanations.

LENGTH AND FORMAT (strict):
- Explain at most 5 equations, choosing the ones most central to the method.
- Keep each equation under about 300 words. Be concise and do not repeat the paper.
- Start every equation with a heading on its own line in exactly this form:
  #### Equation N: short name
- Directly under the heading, show the equation as a display formula.
- Then cover the six points above using short bold labels, not headings.
- If the extracted text is too garbled to read an equation reliably, say so and skip it.

MATHEMATICAL FORMATTING (strict):
- Use \\( ... \\) for inline math and \\[ ... \\] for display math. Never use $ or $$.
- Put every symbol, variable and formula in math delimiters, even a single letter such as \\(x\\).
- Every opening delimiter must be closed in the same paragraph.
- Preserve the original mathematical meaning. Never silently correct an uncertain equation.

Your ultimate goal is to make the student understand the mathematical
reasoning well enough to explain the equation, its purpose and its role
in the research independently.

Return structured Markdown. Do not return JSON.
        """
    ),
    (
        "human",
        """
PAPER TITLE:
{title}

METHODS TEXT:
{methods_text}

EXTRACTED EQUATIONS:
{equations}

Explain the important mathematical foundations of this research paper
following the instructions above.
        """
    ),
])

explain_equations_pipe = explain_equations_prompt | explain_equations_llm   

# ── Explain equations using Claude ────────────────────────────────────────────

async def explain_equations(state: MethodsState) -> MethodsState:

    meta = state["metadata_by_filename"]
    profiles = state.get("method_profiles", [])

    async def one(paper: dict) -> dict | None:

        title = paper["paper_title"]
        author = paper.get("author", "")
        filename = paper.get("filename")

        # Retrieve the original PDF text
        try:
            idx = state["pdf_filenames"].index(filename)
            original_text = state["pdf_texts"][idx]
        except (ValueError, TypeError):
            print(f"[explain_equations] Could not find PDF for {title}")
            return None

        # Extract the methods section
        methods_text, _, _ = extract_method_sections(original_text)

        # Get equations extracted by GPT-5 mini
        equations = paper["profile"].get("equations", [])

        # Skip papers without identifiable equations
        if not equations:
            return {
                "paper_title": title,
                "author": author,
                "explanation": "No equations were identified in the extracted methods profile."
            }

        try:
            result = await explain_equations_pipe.ainvoke({
                "title": title,
                "methods_text": methods_text or "(No methods text found)",
                "equations": json.dumps(equations, indent=2, ensure_ascii=False),
            })

            explanation = extract_text_content(result)
            hit_limit = (getattr(result, "response_metadata", None) or {}).get("stop_reason") == "max_tokens"
            if hit_limit:
                print(f"[explain_equations] {title}: hit the token limit, trimming the last equation", flush=True)
                explanation = trim_truncated_explanation(explanation)
            else:
                explanation = drop_dangling_math(explanation)

            return {
                "paper_title": title,
                "author": author,
                "explanation": explanation,
            }

        except Exception as e:
            print(
                f"[explain_equations] Failed for {title}: {e!r}",
                flush=True
            )
            traceback.print_exc()

            return {
                "paper_title": title,
                "author": author,
                "explanation": "Mathematical explanations could not be generated."
            }

    results = await asyncio.gather(*[
        one(paper) for paper in profiles
    ])

    return {
        **state,
        "equation_explanations": [
            r for r in results if r is not None
        ]
    }


# ── Final assembly: pure Python, no model call ────────────────────────────────

async def assemble_methods_guide(state: MethodsState) -> MethodsState:
    profiles = state.get("method_profiles", [])
    links_block = render_links_block(state.get("data_links", {}))

    if not profiles:
        msg = (
            "I couldn't find a methods section or any description of the data in these papers, so I "
            "have nothing reliable to explain. If the PDFs are scanned images, text extraction may have failed."
        )
        if links_block:
            msg += "\n\n## 🔗 Links Found in the Papers\n\n" + links_block
        return {**state, "final_guide": msg, "guide_ok": False}

    sections = []
    failures = state.get("analysis_failures", [])
    if failures:
        sections.append("> ⚠️ These papers could not be analysed and are missing from the guide: "
                        + "; ".join(failures) + ".")
    sections += [
        render_prerequisites_block(profiles),
        render_math_block(state.get("equation_explanations", [])),
        render_steps_block(profiles),
        render_data_block(profiles, links_block),
        render_comparison_block(state.get("comparison", {})),
        render_checks_block(profiles),
    ]
    return {**state, "final_guide": "\n\n".join(s for s in sections if s.strip()), "guide_ok": True}