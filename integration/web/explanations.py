"""Evidence-grounded descriptions for the demo's three analysis paths.

The optional local model sees only finding categories and reviewed guidance.
Its prose never changes a classifier score, scanner finding, or check status.
"""

import json
import os
import re
import threading
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

MODEL_NAME = "Qwen2.5-1.5B-Instruct-Q4_K_M"
_LLM_SLOT = threading.BoundedSemaphore(1)
_SAFE_TEXT = re.compile(r"^[^<>\x00-\x1f]{30,360}$")
_UNSUPPORTED_CLAIM = re.compile(
    r"\b(?:malware|malicious|exfiltrat\w*|exploited|compromised|attacks?|safe|"
    r"harmless|clean|definitely|guaranteed|proves?|confirmed)\b",
    re.IGNORECASE,
)

GUIDANCE = {
    "shell": (
        "A source rule found code that runs a shell command. "
        "That pattern needs a review of where its input comes from.",
        "Check the cited line and make sure untrusted input cannot control the command.",
    ),
    "eval": (
        "A source rule found dynamic code evaluation. Untrusted input could make this dangerous.",
        "Review the cited line and replace dynamic evaluation where possible.",
    ),
    "secret": (
        "A secret scanner found a pattern resembling a credential. The actual value is withheld.",
        "Verify the finding privately and rotate the credential if it is real.",
    ),
    "dependency": (
        "A dependency version matched a published vulnerability advisory; "
        "exploitability in this project has not been established.",
        "Review the advisory and update or otherwise mitigate the affected dependency.",
    ),
    "permission": (
        "The APK declares an Android permission with a dangerous or unknown protection level. "
        "A declaration alone does not prove misuse.",
        "Check whether the app needs this permission and how it uses the capability.",
    ),
    "signature": (
        "The file matched a ClamAV signature. "
        "Confirm the match before treating the file as malicious.",
        "Keep the file isolated and inspect the reported signature.",
    ),
    "message": (
        "The message classifier found a suspicious text pattern. "
        "Its score does not prove the sender's intent.",
        "Verify the request with the sender using a trusted channel.",
    ),
    "url": (
        "The URL classifier found a suspicious address pattern. It did not visit the website.",
        "Check the destination through a trusted channel before opening it.",
    ),
    "other": (
        "A scanner rule reported an indicator that needs review in context.",
        "Inspect the cited evidence and the check that produced it.",
    ),
}


def category(finding):
    source = finding.get("source")
    rule = finding.get("rule_id")
    if source == "semgrep" and rule == "threatlens.python-shell-call":
        return "shell"
    if source == "semgrep" and rule == "threatlens.python-eval":
        return "eval"
    if source == "gitleaks":
        return "secret"
    if source == "osv_scanner":
        return "dependency"
    if source == "mobsf":
        return "permission"
    if source == "clamav":
        return "signature"
    if source == "message_classifier":
        return "message"
    if source == "url_classifier":
        return "url"
    return "other"


def _facts(answer):
    kind = answer.get("kind")
    if kind == "message":
        response = answer.get("message") or {}
        result = response.get("result") or {}
        score = result.get("message_score") or {}
        findings = result.get("findings") or []
        if response.get("status") == "error":
            return None
        label = score.get("label")
        if label == "suspicious":
            summary = (
                "The message model flagged a suspicious pattern. "
                "Verify the request with the sender before acting on it."
            )
        elif label == "low_risk":
            summary = (
                "The message score is below the model threshold. "
                "This is a screening result, not proof that the message is safe."
            )
        else:
            summary = "The message could not be scored. Review the extracted text and any warnings."
        note = (
            "Extracted links are scored separately; neither model verifies "
            "the sender or visits a website."
        )
    elif kind == "url":
        response = answer.get("url") or {}
        result = response.get("result") or {}
        findings = result.get("findings") or []
        if response.get("status") == "error":
            return None
        label = result.get("label")
        if label == "suspicious":
            summary = (
                "The URL model flagged a suspicious address pattern. "
                "Verify the destination before opening it."
            )
        else:
            summary = (
                "The URL score is below the model threshold. The site was not visited, "
                "so its content and current behavior remain unknown."
            )
        note = "This model examines the URL string, not the live website."
    elif kind == "scan":
        response = answer.get("scan") or {}
        result = response.get("result") or {}
        findings = result.get("findings") or []
        if response.get("status") == "error":
            return None
        checks = result.get("checks") or []
        failed = sum(check.get("status") != "ok" for check in checks if isinstance(check, dict))
        count = len(findings)
        if count:
            summary = (
                f"The scanner reported {count} finding{'s' if count != 1 else ''} "
                "for review. A finding is an indicator, not proof of malicious behavior."
            )
        else:
            summary = (
                "The completed checks reported no findings. "
                "This does not establish that the file or code is safe."
            )
        if failed:
            summary += f" {failed} check{'s' if failed != 1 else ''} did not complete."
        note = (
            "Scanner findings come from signature, static-code, dependency, secret, "
            "or permission checks; no code was executed to establish intent."
        )
    else:
        return None

    details = []
    for finding in findings[:30]:
        if not isinstance(finding, dict) or not isinstance(finding.get("id"), str):
            continue
        reason, action = GUIDANCE[category(finding)]
        details.append({"finding_id": finding["id"], "reason": reason, "action": action})
    return {"mode": "evidence", "summary": summary, "details": details, "note": note}


def _local_overview(answer, explanation):
    endpoint = os.getenv("THREATLENS_LLM_URL", "")
    if not endpoint or not explanation["details"] or not _LLM_SLOT.acquire(blocking=False):
        return explanation
    try:
        # Never pass raw messages, URLs, repository names, paths, secret values,
        # or arbitrary file bytes to the language model.
        facts = [
            {"id": item["finding_id"], "reason": item["reason"], "action": item["action"]}
            for item in explanation["details"][:8]
        ]
        payload = {
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a security report editor. Write one or two plain-English "
                        "sentences explaining the supplied findings. Use only the supplied "
                        "facts. Do not infer malware, exploitation, exfiltration, intent, "
                        "or safety. Do not mention a path, "
                        "URL, credential, package, or code snippet. Return a JSON object with keys "
                        "summary and finding_ids. finding_ids must list every supplied id once."
                    ),
                },
                {"role": "user", "content": json.dumps({"kind": answer["kind"], "facts": facts})},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0,
            "max_tokens": 125,
        }
        request = Request(
            endpoint,
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
            method="POST",
        )
        with build_opener(ProxyHandler({})).open(request, timeout=20) as response:
            raw = response.read(16 * 1024 + 1)
        if len(raw) > 16 * 1024:
            return explanation
        content = json.loads(raw)["choices"][0]["message"]["content"]
        generated = json.loads(content)
        summary = generated.get("summary")
        ids = generated.get("finding_ids")
        if not isinstance(summary, str) or not _SAFE_TEXT.fullmatch(summary.strip()):
            return explanation
        if ids != [item["id"] for item in facts]:
            return explanation
        if _UNSUPPORTED_CLAIM.search(summary):
            return explanation
        return {**explanation, "mode": "local_llm", "summary": summary.strip(), "model": MODEL_NAME}
    except (
        HTTPError,
        URLError,
        TimeoutError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OSError,
    ):
        return explanation
    finally:
        _LLM_SLOT.release()


def describe(answer):
    """Return a verified template and, when possible, a bounded local paraphrase."""
    explanation = _facts(answer)
    return _local_overview(answer, explanation) if explanation else None
