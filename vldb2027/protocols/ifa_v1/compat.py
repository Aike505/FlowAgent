"""InfiAgent Framework on Qwen. No inference, execution or dataset lookup here."""
import re

FENCE = r"(?:\x60{3}|~~~)"
ACTION = re.compile(
    r"(?m)^[ \t]*Action[ \t]*:[ \t]*python_code_sandbox[ \t]*\n\s*"
    r"(?:Action[ \t]*Input[ \t]*:\s*)?"
    rf"(?P<f>{FENCE})[ \t]*(?i:python|py)[ \t]*\n"
    r"(?P<body>[\s\S]+?)\n[ \t]*(?P=f)[ \t]*\Z"
)
TAG = re.compile(r"@([A-Za-z_]\w*)\[([^\[\]\r\n]*)\]")
EXAMPLE = re.compile(r"(?i)\b(?:examples?|sample (?:answer|code)|illustration|demonstration|template|hypothetical|for instance)\b")
MARKER = re.compile(r"(?i)final\s+answer\b|\[END\]")


def turn(raw):
    # The upstream client has a literal, case-sensitive stop. The suffix is never an observation.
    return raw.split("Observation:", 1)[0].replace("\r\n", "\n").replace("\r", "\n").strip()


def parse(raw, native):
    text = turn(raw)
    try:
        result = native(raw)
    except Exception as exc:
        if type(exc).__name__ != "LLMException":
            raise
        result = None
    if not text or re.search(r"(?im)^\s*Observation\s*:", text):
        raise ValueError("empty_or_observation")
    headers = list(re.finditer(r"(?im)^[ \t]*Action[ \t]*:", text))
    if not headers:
        if re.search(r"(?i)\bAction(?:\s*Input)?\s*:", text):
            raise ValueError("ambiguous_action")
        if result is not None and not hasattr(result, "tool_input"):
            return result, "finish"
        raise ValueError("no_action")
    if len(headers) != 1 or len(re.findall(r"(?i)\bAction\s*:", text)) != 1:
        raise ValueError("multiple_actions")
    prefix = text[:headers[0].start()]
    if EXAMPLE.search(prefix) or MARKER.search(prefix) or re.search(r"(?i)Action\s*Input\s*:", prefix):
        raise ValueError("example_or_conflict")
    if re.search(r"(?im)^\s*(?:answer\s*:\s*)?@\w+\[[^\n]*\]\s*$", prefix.rstrip().split("\n")[-1]):
        raise ValueError("answer_before_action")
    match = ACTION.match(text, headers[0].start())
    if not match or len(re.findall(FENCE, text)) != 2:
        raise ValueError("unknown_or_incomplete")
    code = match["body"].strip()
    if not code or re.search(r"(?im)^\s*(?:Final Answer|Observation|Action Input)\s*:", code):
        raise ValueError("empty_or_conflicting_body")
    mode = "native"
    if result is None:
        block = chr(96) * 3
        formatted = f"{prefix}Action: python_code_sandbox\nAction Input:\n{block}python\n{code}\n{block}"
        result = native(formatted)
        mode = "normalized"
    if getattr(result, "tool", None) != "python_code_sandbox":
        raise ValueError("conflicting_answer_or_tool")
    if result.tool_input.strip() != chr(96)*3 + "python\n" + code + "\n" + chr(96)*3:
        raise ValueError("payload_mismatch")
    return result, mode


def final_tags(raw, public_format, cells=()):
    """Only pass through explicit tags in the accepted terminal response."""
    text = turn(raw)
    if re.search(FENCE, text) or EXAMPLE.search(text):
        return ""
    explicit = "Final Answer:" in text
    if explicit:
        if text.count("Final Answer:") != 1:
            return ""
        text = text.rsplit("Final Answer:", 1)[-1]
    elif "final answer" in text:
        text = text.split("final answer", 1)[1]
    tags = list(TAG.finditer(text))
    if len({m[1] for m in tags}) != len(tags):
        return ""
    templates = set(TAG.findall(public_format))
    for m in tags:
        if "{" in m[2] or "}" in m[2]:
            return ""
        if (m[1], m[2]) in templates:
            # A requested literal column name may also appear in the public format.
            # Only corroborate an explicit final answer against actual successful output.
            if not explicit or not m[2].isidentifier() or not any(
                    "STDERR" not in c["text"] and re.search(r"(?<!\w)"+re.escape(m[2])+r"(?!\w)", c["text"])
                    for c in cells):
                return ""
    return "\n".join(m[0] for m in tags)
