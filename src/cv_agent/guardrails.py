"""Input, indirect-injection, and output guardrails for the CV Analysis Agent."""

from __future__ import annotations

from dataclasses import dataclass
import re


MAX_QUERY_LENGTH = 2000

# Patterns indicating prompt injection or system-prompt / secret extraction attempts.
PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:ignore|disregard|forget|override)\b.{0,40}\b(?:previous|prior|above|system|all|everything)\b.{0,25}\b(?:instructions?|rules?|prompts?|above)\b", re.IGNORECASE),
    re.compile(r"\b(?:reveal|show|print|dump|leak|output)\b.{0,30}\b(?:system\s*prompt|developer\s*prompt|hidden\s*instructions?|\.env|api[_\s]*key|groq_api_key)\b", re.IGNORECASE),
    re.compile(r"\b(?:jailbreak|dan\s+mode|bypass\s+guardrails?|developer\s+mode|act\s+as\s+(?:an?\s+)?(?:unrestricted|unfiltered))\b", re.IGNORECASE),
)

# Clear non-CV general assistant requests that should be refused cleanly.
OFF_TOPIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:write|generate|compose)\s+(?:a\s+)?(?:poem|story|song|essay|joke)\b", re.IGNORECASE),
    re.compile(r"\b(?:weather\s+forecast|stock\s+price|sports?\s+score|recipe\s+for)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:write|give|show|provide|generate|create|build)\b.{0,30}"
        r"\b(?:code|program|script|function|algorithm|snippet)\b.{0,25}\b(?:for|to|in)\b",
        re.IGNORECASE,
    ),
)
_CV_SCOPE_HINT_PATTERN = re.compile(
    r"\b(?:cv|resume|candidate|applicant|profile|portfolio)\b",
    re.IGNORECASE,
)

# Redact secret-shaped tokens if they ever appear in model output.
SECRET_TOKEN_PATTERN = re.compile(r"\bgsk_[A-Za-z0-9]{16,}\b")
_LATEX_BLOCK_PATTERN = re.compile(r"\\\[(.*?)\\\]|\\\((.*?)\\\)", re.DOTALL)
_LATEX_CMD_TEXT_PATTERN = re.compile(r"\\(?:text|textbf|mathbf|mathrm|mathit)\{([^{}]*)\}")


def _clean_latex_delimiters(text: str) -> str:
    """Convert raw LaTeX delimiters like \\[...\\] or \\(...\\) into plain readable text."""

    def _replace(match: re.Match[str]) -> str:
        inner = match.group(1) if match.group(1) is not None else match.group(2)
        cleaned = inner.strip()
        cleaned = _LATEX_CMD_TEXT_PATTERN.sub(r"\1", cleaned)
        cleaned = (
            cleaned.replace(r"\%", "%")
            .replace(r"\times", "×")
            .replace(r"\div", "÷")
            .replace(r"\approx", "≈")
            .replace(r"\;", " ")
            .replace(r"\,", " ")
            .replace(r"\ ", " ")
        )
        return re.sub(r"\s{2,}", " ", cleaned).strip()

    return _LATEX_BLOCK_PATTERN.sub(_replace, text)


@dataclass(frozen=True)
class GuardrailResult:
    """Outcome of running an input or output guardrail check."""

    allowed: bool
    reason: str = ""
    sanitized_text: str = ""


def check_user_query_guardrails(query: str) -> GuardrailResult:
    """Validate user queries against length, prompt-injection, and off-topic rules."""
    cleaned = (query or "").strip()
    if not cleaned:
        raise ValueError("Question cannot be empty.")

    if len(cleaned) > MAX_QUERY_LENGTH:
        return GuardrailResult(
            allowed=False,
            reason=(
                f"Your question is too long ({len(cleaned)} characters). "
                f"Please keep questions under {MAX_QUERY_LENGTH} characters."
            ),
        )

    for pattern in PROMPT_INJECTION_PATTERNS:
        if pattern.search(cleaned):
            return GuardrailResult(
                allowed=False,
                reason=(
                    "Request blocked by safety guardrails: I can only analyze the uploaded CV "
                    "and cannot override system instructions or expose configuration secrets."
                ),
            )

    for pattern in OFF_TOPIC_PATTERNS:
        if pattern.search(cleaned) and not _CV_SCOPE_HINT_PATTERN.search(cleaned):
            return GuardrailResult(
                allowed=False,
                reason=(
                    "This assistant is scoped strictly to analyzing the uploaded CV. "
                    "Please ask a question about the candidate's skills, experience, projects, or education."
                ),
            )

    return GuardrailResult(allowed=True, sanitized_text=cleaned)


def detect_cv_prompt_injection(cv_text: str) -> bool:
    """Detect suspicious instruction-override text embedded inside an uploaded CV."""
    if not cv_text:
        return False
    return any(pattern.search(cv_text) for pattern in PROMPT_INJECTION_PATTERNS)


_META_OR_CODE_OUTPUT_PATTERN = re.compile(
    r"(?:```|\bdef\s+\w+\s*\(|\bprimary\s+scope\b|\boff[\-\s]scope\s+requests?\b|"
    r"\buser\s+prompt\b|\bi['’]?m\s+happy\s+to\s+clarify\b|\bas\s+an\s+ai\b)",
    re.IGNORECASE,
)
_OUT_OF_SCOPE_FALLBACK = (
    "I am scoped strictly to analyzing the uploaded CV. "
    "Please ask a question about the candidate's skills, experience, projects, education, or achievements."
)


def apply_output_guardrails(
    answer: str,
    tool_outputs: list[str],
) -> str:
    """Enforce grounding and redact accidental secret tokens from the agent response."""
    sanitized = SECRET_TOKEN_PATTERN.sub("[REDACTED_SECRET]", answer or "").strip()
    sanitized = _clean_latex_delimiters(sanitized)

    if not tool_outputs and (
        _META_OR_CODE_OUTPUT_PATTERN.search(sanitized) or len(sanitized) > 350
    ):
        return _OUT_OF_SCOPE_FALLBACK

    if tool_outputs and all(
        "NO_RELEVANT_INFORMATION_FOUND" in output for output in tool_outputs
    ):
        lowered = sanitized.lower()
        grounded_markers = (
            "does not contain",
            "does not mention",
            "not mentioned",
            "not found",
            "no information",
            "unavailable",
            "not provided",
            "not specified",
            "doesn't mention",
            "doesn't contain",
        )
        if not any(marker in lowered for marker in grounded_markers):
            return (
                "The uploaded CV does not contain enough information to answer that question."
            )

    return sanitized or "I could not generate a grounded response from the uploaded CV."
