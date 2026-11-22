"""Build standalone explanations with a deterministic fallback."""

import asyncio
import json
import os
from pathlib import Path

import httpx

from .schemas import ExplanationResult, Item, Narrative

PROMPT_VERSION = "explain-1.0.0"
GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
PROVIDER_WARNING = "Explanation provider unavailable or returned an invalid result. Template used."

GUIDANCE = {
    "url_classifier": (
        "The URL classifier flagged the address pattern.",
        "Verify the destination through a trusted channel.",
    ),
    "message_classifier": (
        "The message classifier flagged a suspicious pattern.",
        "Verify the request with the sender through a trusted channel.",
    ),
    "gitleaks": (
        "The scanner flagged a potential credential.",
        "Review the location privately and rotate any exposed credential.",
    ),
    "permission": (
        "The scanner reported an app permission that grants a capability.",
        "Check whether the app needs the reported permission.",
    ),
    "dependency": (
        "The scanner reported a dependency advisory.",
        "Check the affected version and the advisory's upgrade guidance.",
    ),
    "signature": (
        "A scanner matched a known signature.",
        "Review the signature and isolate the file pending verification.",
    ),
    "other": (
        "A check reported an indicator that needs review.",
        "Review the cited evidence in its original context.",
    ),
}


def category(finding):
    if finding.source in {"url_classifier", "message_classifier", "gitleaks"}:
        return finding.source
    if finding.evidence.kind in {"permission", "dependency", "signature"}:
        return finding.evidence.kind
    return "other"


def template(data):
    if data.findings:
        summary = f"The report contains {len(data.findings)} findings for review."
    elif data.limitations:
        summary = "No findings were supplied. The listed limitations describe gaps in coverage."
    else:
        summary = "The supplied checks reported no findings."
    items = []
    for finding in data.findings:
        reason, action = GUIDANCE[category(finding)]
        items.append(Item(finding_ids=[finding.id], reason=reason, suggested_action=action))
    return ExplanationResult(
        mode="template", model_version=None, prompt_version=PROMPT_VERSION,
        summary=summary, items=items, limitations=data.limitations,
    )


async def request_groq(data, model, api_key):
    prompt = (Path(__file__).parent / "prompts" / f"{PROMPT_VERSION}.txt").read_text(encoding="utf-8")
    # Allowlist fields derived from enum/category values. Free-form excerpts,
    # locations, titles and limitations stay local, even if already sanitized.
    payload = {
        "findings": [
            {"id": finding.id, "category": category(finding), "severity": finding.severity}
            for finding in data.findings
        ],
        "limitation_count": len(data.limitations),
        "guidance": {key: list(value) for key, value in GUIDANCE.items()},
    }
    request = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload)},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "threatlens_narrative", "strict": True, "schema": Narrative.model_json_schema()},
        },
        "max_completion_tokens": 3500,
    }
    async with asyncio.timeout(45):
        async with httpx.AsyncClient(timeout=20, follow_redirects=False, trust_env=False) as client:
            for attempt in range(2):
                try:
                    async with asyncio.timeout(20):
                        response = await client.post(
                            GROQ_URL, headers={"Authorization": f"Bearer {api_key}"}, json=request,
                        )
                    response.raise_for_status()
                    return response.json()["choices"][0]["message"]["content"]
                except (httpx.NetworkError, httpx.TimeoutException, TimeoutError):
                    if attempt:
                        raise


def validate_grounding(narrative, data):
    """Keep provider wording within the reviewed evidence and action vocabulary."""
    narrative.check_coverage(data.findings)
    by_id = {finding.id: category(finding) for finding in data.findings}
    for item in narrative.items:
        if any(GUIDANCE[by_id[finding_id]] != (item.reason, item.suggested_action)
               for finding_id in item.finding_ids):
            raise ValueError("Provider wording exceeds approved guidance")
    count = len(data.findings)
    summaries = {
        f"The report contains {count} findings for review.",
        f"Review the {count} findings in the report.",
    }
    if narrative.summary not in summaries:
        raise ValueError("Provider summary exceeds approved wording")


async def generate(data):
    provider = os.getenv("EXPLAIN_PROVIDER", "template")
    if provider == "template" or not data.findings:
        return template(data), []
    model = os.getenv("EXPLAIN_MODEL", GROQ_MODEL)
    api_key = os.getenv("GROQ_API_KEY")
    if provider != "groq" or not api_key or not model:
        return template(data), [PROVIDER_WARNING]
    try:
        raw = await request_groq(data, model, api_key)
        narrative = Narrative.model_validate_json(raw)
        validate_grounding(narrative, data)
    except (httpx.HTTPError, TimeoutError, ValueError, TypeError, KeyError, IndexError, OSError):
        return template(data), [PROVIDER_WARNING]
    return ExplanationResult(
        **narrative.model_dump(), mode="llm", model_version=model,
        prompt_version=PROMPT_VERSION, limitations=data.limitations,
    ), []
