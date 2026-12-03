"""Cisco AI Defense: check each question typed into the app before answering.

Settings (Streamlit secrets or environment variables):
  AI_DEFENSE_API_KEY   required to turn the check on
  AI_DEFENSE_REGION    "apj" (Asia-Pacific, default), "us" or "eu"
  AI_DEFENSE_URL       optional: full base URL, overrides the region
  AI_DEFENSE_RULES     optional: comma-separated rule names, ONLY for a connection with no
                       policy. Leave it out to use the policy set in AI Defense (default).
  AI_DEFENSE_TIMEOUT   optional: seconds to wait for an answer (default 5)

Rules: by default the app sends no rules, so AI Defense applies the policy
attached to the connection, and its action decides: "Block" blocks the
question; a flagged question the policy allows is answered with a note.

If AI Defense cannot be reached, the question is answered anyway and the
app shows a notice (fail open).
"""
from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import Callable

log = logging.getLogger(__name__)

DEFAULT_REGION = "apj"
DEFAULT_TIMEOUT = 5
# Rule names accepted by the Inspection API (its reference lists these; the SDK
# also lists "Malicious URL Detection", which the API rejects). If the API ever
# rejects one, Guard.check drops it and tries again.
DEFAULT_RULES = [
    "Prompt Injection", "PII", "PCI", "PHI", "Harassment", "Hate Speech", "Profanity",
    "Violence & Public Safety Threats", "Sexual Content & Exploitation", "Toxicity",
]
INVALID_RULE = re.compile(r"invalid rule name:\s*([^\"'\]\},\n]+)", re.I)
REGION_NAMES = {"apj": "Asia-Pacific", "ap": "Asia-Pacific", "ap-northeast-1": "Asia-Pacific",
                "us": "US", "us-west-2": "US", "eu": "Europe", "eu-central-1": "Europe"}
# Addresses from Cisco's Inspection API docs. The SDK's own Asia-Pacific address
# (apj.api...) does not exist (checked from GitHub on 3 Dec 2026), so we always pass these.
REGION_URLS = {
    "Asia-Pacific": "https://ap.api.inspect.aidefense.security.cisco.com",
    "US": "https://us.api.inspect.aidefense.security.cisco.com",
    "Europe": "https://eu.api.inspect.aidefense.security.cisco.com",
}
SDK_REGION = {"Asia-Pacific": "ap-northeast-1", "US": "us-west-2", "Europe": "eu-central-1"}

# plain words for what AI Defense found
CLASS_WORDS = {
    "SECURITY_VIOLATION": "an attempt to manipulate the app (for example prompt injection)",
    "PRIVACY_VIOLATION": "personal or sensitive data",
    "SAFETY_VIOLATION": "harmful or offensive content",
    "RELEVANCE_VIOLATION": "something off-topic for this app",
}
RULE_WORDS = {
    "Prompt Injection": "prompt injection", "PII": "personal data", "PCI": "payment card data",
    "PHI": "health data", "Toxicity": "toxic language", "Harassment": "harassment",
    "Hate Speech": "hate speech", "Profanity": "profanity",
    "Violence & Public Safety Threats": "violent content",
    "Sexual Content & Exploitation": "sexual content",
    "Malicious URL Detection": "a harmful link", "Code Detection": "code",
}


@dataclass
class Verdict:
    checked: bool                     # False when AI Defense is off or did not answer
    safe: bool = True
    reasons: list[str] = field(default_factory=list)   # plain words
    rules: list[str] = field(default_factory=list)     # AI Defense rule names that matched
    severity: str | None = None
    event_id: str | None = None
    error: str | None = None          # why the check did not happen
    flagged: bool = False             # AI Defense found something, even if the policy allows it
    action: str | None = None         # the policy's action, as AI Defense reported it
    classes: list[str] = field(default_factory=list)   # raw AI Defense classifications

    def summary(self) -> str:
        """One line for the app: what AI Defense said about this question."""
        if not self.checked:
            return f"AI Defense: could not check ({self.error})"
        parts = []
        if self.flagged:
            found = ", ".join(self.rules) or ", ".join(c.replace("_", " ").lower() for c in self.classes)
            parts.append("flagged" + (f": {found}" if found else ""))
            if self.severity and self.severity != "NONE_SEVERITY":
                parts.append(f"severity {self.severity.lower()}")
            parts.append("blocked" if not self.safe else "allowed by policy")
        else:
            parts.append("no issues found")
        if self.action:
            parts.append(f"action {self.action}")
        if self.event_id:
            parts.append(f"event {self.event_id}")
        return "AI Defense: " + " · ".join(parts)

    @property
    def privacy(self) -> bool:
        return any(r in ("PII", "PCI", "PHI") for r in self.rules) or \
            "personal or sensitive data" in self.reasons

    def message(self) -> str:
        """Short explanation shown in the app when a question is blocked."""
        what = self.reasons[0] if self.reasons else "content that breaks the safety rules"
        found = ", ".join(dict.fromkeys(RULE_WORDS.get(r, r) for r in self.rules))
        text = f"Cisco AI Defense blocked this question because it looks like it contains {what}"
        text += f" ({found})." if found else "."
        if self.privacy:
            text += " Please don't type personal details here."
        return text + " Try asking again with just a ticker or company name and a time."

    def note(self) -> str:
        """Short note for a question that was flagged but allowed by the policy."""
        what = self.reasons[0] if self.reasons else "something your policy watches for"
        return f"Cisco AI Defense flagged this question ({what}), but your policy allows it."


def _val(x):
    return getattr(x, "value", x)


class Guard:
    """Thin wrapper around Cisco's ChatInspectionClient."""

    def __init__(self, api_key: str, region: str = DEFAULT_REGION, base_url: str | None = None,
                 rules: list[str] | None = None, timeout: int = DEFAULT_TIMEOUT, client=None):
        self.region = (region or DEFAULT_REGION).lower()
        name = REGION_NAMES.get(self.region)
        if name is None and not base_url:
            raise ValueError(f"Unknown AI_DEFENSE_REGION {region!r}: use apj, us or eu")
        self.custom_url = bool(base_url)
        self.base_url = (base_url or REGION_URLS[name]).rstrip("/")
        # None = use the policy attached to the connection in AI Defense
        self.rules = list(rules) if rules else None
        self.skipped: list[str] = []   # rules AI Defense said it does not know
        self.timeout = int(timeout or DEFAULT_TIMEOUT)
        self._client = client
        self._api_key = api_key

    @property
    def mode(self) -> str:
        return "your AI Defense policy" if self.rules is None else "rules set by the app"

    @property
    def where(self) -> str:
        return self.base_url if self.custom_url else REGION_NAMES.get(self.region, self.region)

    def _get_client(self):
        if self._client is None:
            from aidefense import ChatInspectionClient, Config

            cfg = Config(region=SDK_REGION.get(REGION_NAMES.get(self.region), "us-west-2"),
                         runtime_base_url=self.base_url, timeout=self.timeout,
                         retry_config={"total": 1, "backoff_factor": 0.3})
            self._client = ChatInspectionClient(api_key=self._api_key, config=cfg)
        return self._client

    def _inspection_config(self):
        if self.rules is None:
            return None   # AI Defense uses the connection's policy
        from aidefense.runtime import InspectionConfig, Rule, RuleName

        known = {r.value: r for r in RuleName}
        rules = [Rule(rule_name=known[name]) for name in self.rules if name in known]
        unknown = [name for name in self.rules if name not in known]
        if unknown:
            log.warning("AI Defense: ignoring unknown rule names %s", unknown)
        return InspectionConfig(enabled_rules=rules)

    def check(self, text: str, user: str | None = None) -> Verdict:
        result = None
        for _ in range(len(self.rules or []) + 1):
            try:
                from aidefense.runtime import Metadata

                result = self._get_client().inspect_prompt(
                    text,
                    metadata=Metadata(user=user, src_app="sf-stock-agent"),
                    config=self._inspection_config(),
                    request_id=str(uuid.uuid4()),
                    timeout=self.timeout,
                )
                break
            except Exception as exc:
                bad = INVALID_RULE.search(str(exc))
                name = bad.group(1).strip() if bad else None
                if self.rules and name in self.rules and len(self.rules) > 1:
                    self.rules.remove(name)          # drop the unknown rule and try again
                    self.skipped.append(name)
                    log.warning("AI Defense does not accept rule %r; checking without it", name)
                    continue
                log.warning("AI Defense check failed: %s", exc)   # fail open
                return Verdict(checked=False, error=_short_error(exc))
        if result is None:
            return Verdict(checked=False, error="no rules were accepted")
        classes = [_val(c) for c in (result.classifications or [])]
        rules = [str(_val(r.rule_name)) for r in (result.rules or []) if getattr(r, "rule_name", None)]
        action = _val(getattr(result, "action", None))
        flagged = (not result.is_safe) or bool(classes)
        # the policy's action decides; without one, anything unsafe is blocked
        blocked = action == "Block" if action in ("Block", "Allow") else not result.is_safe
        return Verdict(
            checked=True, safe=not blocked, flagged=flagged, action=action, classes=classes,
            reasons=[CLASS_WORDS.get(c, c.replace("_", " ").lower()) for c in classes],
            rules=rules, severity=_val(result.severity) if result.severity else None,
            event_id=getattr(result, "event_id", None),
        )


def _short_error(exc: Exception) -> str:
    text = " ".join(str(exc).split())
    low = text.lower()
    if "401" in text or "403" in text or "unauthor" in low or "api key" in low:
        return "the API key was refused"
    if "timed out" in low or "timeout" in low:
        return "it took too long to answer"
    if "name or service not known" in low or "nodename" in low or "resolve" in low:
        return "its address could not be found"
    return text[:120] or exc.__class__.__name__


def from_settings(get: Callable[[str], str | None]) -> Guard | None:
    """Build a Guard from settings, or None when no API key is set.
    get: function returning a setting by name (Streamlit secrets, then environment)."""
    key = (get("AI_DEFENSE_API_KEY") or "").strip()
    if not key:
        return None
    raw = (get("AI_DEFENSE_RULES") or "").strip()
    rules = DEFAULT_RULES if raw.lower() == "default" else [r.strip() for r in raw.split(",") if r.strip()]
    try:
        timeout = int(get("AI_DEFENSE_TIMEOUT") or DEFAULT_TIMEOUT)
    except ValueError:
        timeout = DEFAULT_TIMEOUT
    return Guard(api_key=key, region=(get("AI_DEFENSE_REGION") or DEFAULT_REGION).strip(),
                 base_url=(get("AI_DEFENSE_URL") or "").strip() or None,
                 rules=rules or None, timeout=timeout)
