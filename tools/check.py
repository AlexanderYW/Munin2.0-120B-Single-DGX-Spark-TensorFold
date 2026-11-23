#!/usr/bin/env python3
"""Correctness checks against a running server. Standard library only.

  1. the served model id
  2. drafted greedy replies equal the same request with "draft": false (the drafter may change speed, never tokens)
  3. replies decoded concurrently equal the ones decoded alone
  4. a tool call whose array argument comes back as a JSON array
  5. a thinking-off reply has content
  6. a thinking-on reply keeps its reasoning out of content (reasoning_content), then answers

Usage: python3 tools/check.py [--url http://127.0.0.1:8888] [--tokens 256] [--skip-tools]
API_URL or PORT in the environment set the URL; TENSORFOLD_API_KEY is sent when set.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request

PROMPTS = [
    ("dansk", "Forklar trin for trin, hvordan en hashtabel håndterer kollisioner. Skriv i almindelige afsnit."),
    ("prose", "Explain step by step how a hash map handles collisions. Use plain paragraphs."),
    ("code", "Write a Python function that merges overlapping intervals, with type hints, then three unit tests."),
    ("agent", "You are editing a repository. The test `test_parse_dates` fails with `ValueError: unconverted data "
              "remains: Z`. The parser calls `datetime.strptime(s, '%Y-%m-%dT%H:%M:%S')`. Describe the fix and give "
              "the patched function."),
]


def post(url, path, body, timeout=900):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    key = os.environ.get("TENSORFOLD_API_KEY")
    if key:
        req.add_header("Authorization", "Bearer " + key)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit("HTTP %d from %s: %s" % (e.code, path, e.read().decode(errors="replace")[:500]))


def get(url, path):
    req = urllib.request.Request(url + path)
    key = os.environ.get("TENSORFOLD_API_KEY")
    if key:
        req.add_header("Authorization", "Bearer " + key)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def fingerprint(reply):
    """The reply's token hash when the engine reports one, else a hash of its text."""
    tf = reply.get("tensorfold") or {}
    if tf.get("token_sha"):
        return str(tf["token_sha"])
    m = reply["choices"][0]["message"]
    text = (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "")
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def chat(url, model, prompt, tokens, draft=True, thinking=False):
    body = {"model": model, "max_tokens": tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": thinking},
            "messages": [{"role": "user", "content": prompt}]}
    if not draft:
        body["draft"] = False
    return post(url, "/v1/chat/completions", body)


def spec(reply):
    s = reply.get("speculative") or (reply.get("tensorfold") or {}).get("speculative") or {}
    if not s:
        return ""
    return " (accepted %s of %s drafted, %.2f tokens a round)" % (s.get("accepted"), s.get("drafted"), float(s.get("tokens_per_round") or 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("API_URL") or "http://127.0.0.1:%s" % os.environ.get("PORT", "8888"))
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--skip-tools", action="store_true")
    a = ap.parse_args()
    url = a.url.rstrip("/")
    failed = 0

    model = get(url, "/v1/models")["data"][0]["id"]
    print("model: %s at %s" % (model, url))

    # 2. drafted against "draft": false
    solo = {}
    for name, prompt in PROMPTS:
        d = chat(url, model, prompt, a.tokens)
        s = chat(url, model, prompt, a.tokens, draft=False)
        solo[name] = fingerprint(d)
        ok = fingerprint(d) == fingerprint(s)
        failed += not ok
        print("%-5s drafted == serial: %s%s" % (name, "PASS" if ok else "FAIL", spec(d)))

    # 3. concurrent against alone
    with cf.ThreadPoolExecutor(len(PROMPTS)) as ex:
        futs = {name: ex.submit(chat, url, model, prompt, a.tokens) for name, prompt in PROMPTS}
        for name, f in futs.items():
            ok = fingerprint(f.result()) == solo[name]
            failed += not ok
            print("%-5s concurrent == alone: %s" % (name, "PASS" if ok else "FAIL"))

    # 4. tool call with an array argument
    if not a.skip_tools:
        tools = [{"type": "function", "function": {
            "name": "add_labels", "description": "Add labels to an issue.",
            "parameters": {"type": "object", "required": ["issue", "labels"], "properties": {
                "issue": {"type": "integer"}, "labels": {"type": "array", "items": {"type": "string"}}}}}}]
        r = post(url, "/v1/chat/completions", {
            "model": model, "max_tokens": 2048, "temperature": 0, "tools": tools,
            "messages": [{"role": "user", "content": "Label issue 42 as bug and urgent."}]})
        calls = r["choices"][0]["message"].get("tool_calls") or []
        ok = False
        if calls:
            args = json.loads(calls[0]["function"]["arguments"])
            ok = calls[0]["function"]["name"] == "add_labels" and isinstance(args.get("labels"), list)
        failed += not ok
        print("tool call with an array argument: %s%s" % ("PASS" if ok else "FAIL", "" if ok else " " + json.dumps(calls)[:300]))

    # 5. thinking off answers in content
    r = chat(url, model, "What is 17 * 23? Answer with the number only.", 64)
    c = (r["choices"][0]["message"].get("content") or "").strip()
    ok = "391" in c
    failed += not ok
    print("thinking-off answer: %s (%r)" % ("PASS" if ok else "FAIL", c[:40]))

    # 6. thinking on: reasoning apart from the answer
    r = chat(url, model, "Hvad er 17 * 23? Svar kun med tallet.", 4096, thinking=True)
    m = r["choices"][0]["message"]
    c = (m.get("content") or "").strip()
    ok = "391" in c and bool((m.get("reasoning_content") or "").strip()) and "<think>" not in c
    failed += not ok
    print("thinking-on answer: %s (%r, %d reasoning chars)" % ("PASS" if ok else "FAIL", c[:40], len(m.get("reasoning_content") or "")))

    print("\n%s" % ("all checks passed" if not failed else "%d check(s) FAILED" % failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
