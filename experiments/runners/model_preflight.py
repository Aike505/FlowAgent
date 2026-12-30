"""One bounded API probe before a batch; never prints credentials/provider errors."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--embedding", action="store_true")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env", override=True)
    record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "model": os.getenv("LLM_MODEL"), "status": "not_started"}
    try:
        client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ["LLM_BASE_URL"],
                        timeout=30, max_retries=0)
        response = client.chat.completions.create(
            model=os.environ["LLM_MODEL"], messages=[{"role": "user", "content": "Reply only OK."}],
            temperature=0, max_tokens=8,
        )
        if not response.choices or not response.choices[0].message.content:
            raise ValueError("Empty model response")
        record["status"] = "ok"
        if args.embedding:
            embed = OpenAI(api_key=os.getenv("EMBEDDING_API_KEY") or os.environ["LLM_API_KEY"],
                           base_url=os.getenv("EMBEDDING_BASE_URL") or os.environ["LLM_BASE_URL"],
                           timeout=30, max_retries=0)
            result = embed.embeddings.create(model=os.environ["EMBEDDING_MODEL"], input="schema check")
            if not result.data or not result.data[0].embedding:
                raise ValueError("Empty embedding response")
            record["embedding_status"] = "ok"
            record["embedding_dimensions"] = len(result.data[0].embedding)
    except Exception as exc:
        record.update(status="blocked", error_type=type(exc).__name__,
                      http_status=getattr(exc, "status_code", None))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False))
    return 0 if record["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
