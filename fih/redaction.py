"""Best-effort redaction of recognizable secret forms; not a secret detector.

Only literal values are redacted: quoted string literals after a secret-like key,
or unquoted ``KEY=value`` / ``key: value`` values that end the line or field. Code
expressions such as ``password=password)`` or ``secret: str`` are left intact.
This applies to stored and displayed text; the agent sends unredacted tool
observations to the local model so exact edits match the real file.
"""

import re

_KEY = r"[A-Za-z0-9_.-]*(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret|passwd|password|authorization)[A-Za-z0-9_.-]*"
_QUOTED = re.compile(r"(?i)(\b" + _KEY + r'["\x27]?\s*[:=]\s*)(["\x27])([^"\x27\n]{4,})\2')
_CONFIG_LINE = re.compile(
    r"(?i)((?<![\w.-])(?:export\s+)?"
    + _KEY
    + r'["\x27]?\s*[:=][ \t]*)([^\s"\x27#()\[\]{}][^\s#()\[\]{}"\x27,;]{3,})(?=[ \t]*(?:$|[\r\n,;]|\s#))',
    re.M,
)
_URL_CREDENTIALS = re.compile(r"(\b[a-z][a-z0-9+.-]*://[^\s/:@]+:)([^\s/@]+)(@)", re.I)
_TOKENS = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[abpr]-[A-Za-z0-9-]{10,}|AKIA[A-Z0-9]{16}|eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})"
)
_PLACEHOLDERS = {"none", "null", "true", "false", "changeme", "required", "optional", "[redacted]"}


def _config(m):
    value = m[2]
    if value.lower() in _PLACEHOLDERS or value.startswith(("$", "${", "<", "[", "{", "(")):
        return m[0]
    return m[1] + "[REDACTED]"


def redact(text):
    text = str(text)
    text = re.sub(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
        "[REDACTED PRIVATE KEY]",
        text,
        flags=re.S,
    )
    text = _TOKENS.sub("[REDACTED TOKEN]", text)
    text = _URL_CREDENTIALS.sub(lambda m: m[1] + "[REDACTED]" + m[3], text)
    text = _QUOTED.sub(lambda m: m[1] + m[2] + "[REDACTED]" + m[2] if "{" not in m[3] else m[0], text)
    text = _CONFIG_LINE.sub(_config, text)
    text = re.sub(r"(?i)\bBearer\s+(?![{$<])[A-Za-z0-9._~+/-]{8,}=*", "Bearer [REDACTED]", text)
    return text


def redact_value(value):
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, list):
        return [redact_value(x) for x in value]
    if isinstance(value, dict):
        return {
            k: (
                "[REDACTED]"
                if re.fullmatch(r"(?i)(api[_-]?key|access[_-]?token|secret|password|authorization)", str(k))
                else redact_value(v)
            )
            for k, v in value.items()
        }
    return value
