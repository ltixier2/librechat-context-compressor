#!/usr/bin/env python3
"""
LibreChat Manual Context Compression Tool
Creates a new conversation containing:
  1. A summary of the entire conversation
  2. The last KEEP_LAST messages verbatim

The original conversation is untouched.

Usage:
    python3 compress_context.py
    python3 compress_context.py --list-only
    python3 compress_context.py --conv <uuid>
    python3 compress_context.py --conv <uuid> --last 10
"""

import subprocess
import json
import requests
import uuid
import argparse
import sys
import tempfile
import os
from datetime import datetime, timezone

# ── Configuration ──────────────────────────────────────────────────────────────
LLM_BASE_URL  = "http://192.168.1.97:8080/v1"
LLM_MODEL     = "Mistral-24B-Uncensored"
LLM_TIMEOUT   = 120
MONGO_CTR     = "chat-mongodb"
DB_NAME       = "LibreChat"
ROOT_MSG_ID   = "00000000-0000-0000-0000-000000000000"
DEFAULT_LAST  = 10

SUMMARY_PROMPT = """You are a conversation archiving assistant. Create a concise but complete summary of the conversation below.

Requirements:
- Preserve all important decisions, facts, code snippets, and conclusions
- Keep technical details accurate
- Use bullet points for clarity
- Write in the same language as the conversation
- The summary will serve as context for continuing the conversation

Conversation to summarize:
{conversation}

Summary:"""


# ── MongoDB helpers ─────────────────────────────────────────────────────────────

def _run_mongosh_file(script: str, timeout=60) -> subprocess.CompletedProcess:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".js", delete=False) as f:
        f.write(script)
        host_path = f.name
    try:
        subprocess.run(
            ["docker", "cp", host_path, f"{MONGO_CTR}:/tmp/_mongosh_script.js"],
            check=True, capture_output=True
        )
        return subprocess.run(
            ["docker", "exec", MONGO_CTR, "mongosh", DB_NAME,
             "--quiet", "--norc", "/tmp/_mongosh_script.js"],
            capture_output=True, text=True, timeout=timeout
        )
    finally:
        os.unlink(host_path)


def mongosh(js: str):
    r = _run_mongosh_file(f"print(EJSON.stringify({js}))")
    if r.returncode != 0:
        raise RuntimeError(f"mongosh error: {r.stderr.strip()}")
    out = r.stdout.strip()
    return json.loads(out) if out else None


def mongosh_exec(js: str):
    r = _run_mongosh_file(js)
    if r.returncode != 0:
        raise RuntimeError(f"mongosh error: {r.stderr.strip()}")


# ── Conversation / message helpers ──────────────────────────────────────────────

def list_conversations(limit=30):
    return mongosh(
        f"db.conversations.find({{}}).sort({{createdAt:-1}}).limit({limit}).toArray()"
    ) or []


def get_messages(conv_id: str):
    return mongosh(
        f"db.messages.find({{conversationId: '{conv_id}'}}).sort({{createdAt:1}}).toArray()"
    ) or []


def build_main_chain(messages: list) -> list:
    """Follow parentMessageId to extract the deepest branch, root first."""
    if not messages:
        return []
    by_id = {m["messageId"]: m for m in messages}
    all_parents = {m.get("parentMessageId") for m in messages}
    leaves = [m for m in messages if m["messageId"] not in all_parents]
    if not leaves:
        return sorted(messages, key=lambda m: m.get("createdAt", {}).get("$date", ""))

    def chain_from(leaf_id):
        chain, cur, seen = [], leaf_id, set()
        while cur and cur != ROOT_MSG_ID and cur in by_id and cur not in seen:
            seen.add(cur)
            chain.append(by_id[cur])
            cur = by_id[cur].get("parentMessageId", ROOT_MSG_ID)
        return list(reversed(chain))

    return max((chain_from(leaf["messageId"]) for leaf in leaves), key=len)


def format_chain_for_llm(chain: list) -> str:
    parts = []
    for m in chain:
        role = "User" if m.get("isCreatedByUser") else m.get("sender", "Assistant")
        text = (m.get("text") or "").strip()
        if text:
            parts.append(f"[{role}]: {text}")
    return "\n\n".join(parts)


def count_tokens_approx(text: str) -> int:
    return len(text) // 4


# ── LLM ────────────────────────────────────────────────────────────────────────

def summarize(conversation_text: str) -> str:
    payload = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": SUMMARY_PROMPT.format(conversation=conversation_text)}],
        "max_tokens": 2048,
        "temperature": 0.3,
    }
    print(f"  Calling LLM ({LLM_MODEL})...", flush=True)
    resp = requests.post(f"{LLM_BASE_URL}/chat/completions", json=payload, timeout=LLM_TIMEOUT)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


# ── Fork logic ──────────────────────────────────────────────────────────────────

def fork_conversation(orig_conv: dict, chain: list, keep_last: int):
    """
    New conversation layout:
      [Summary of the entire conversation]   ← root
      [copy of chain[-keep_last]]            ← attached to summary
      [copy of chain[-keep_last+1]]
      ...
      [copy of chain[-1]]                    ← leaf

    Original conversation and its messages are not modified.
    """
    last_msgs = chain[-keep_last:] if keep_last else []

    print(f"\n  Summarising {len(chain)} message(s), keeping last {len(last_msgs)} verbatim...")

    conv_text = format_chain_for_llm(chain)
    if not conv_text.strip():
        print("  Warning: no text content found. Aborting.")
        return

    summary_text = summarize(conv_text)
    print(f"  Summary generated ({len(summary_text)} chars).\n")

    now_iso     = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    new_conv_id = str(uuid.uuid4())
    orig_user   = orig_conv.get("user")

    # ── Summary message (root) ──────────────────────────────────────────────────
    summary_msg_id = str(uuid.uuid4())
    summary_msg = {
        "messageId":       summary_msg_id,
        "conversationId":  new_conv_id,
        "parentMessageId": ROOT_MSG_ID,
        "sender":          "Context Summary",
        "text": (
            f"[Résumé de la conversation '{orig_conv.get('title', '?')}']\n\n"
            f"{summary_text}"
        ),
        "isCreatedByUser": False,
        "error":           False,
        "unfinished":      False,
        "tokenCount":      count_tokens_approx(summary_text),
        "_meiliIndex":     False,
        "isTemporary":     False,
        "expiredAt":       None,
        "model":           orig_conv.get("model", LLM_MODEL),
        "endpoint":        orig_conv.get("endpoint", "openAI"),
        "createdAt":       {"$date": now_iso},
        "updatedAt":       {"$date": now_iso},
    }
    if orig_user:
        summary_msg["user"] = orig_user

    # ── Copies of last N messages ───────────────────────────────────────────────
    id_map = {m["messageId"]: str(uuid.uuid4()) for m in last_msgs}
    id_map[ROOT_MSG_ID] = ROOT_MSG_ID

    last_copies = []
    for m in last_msgs:
        orig_parent = m.get("parentMessageId", ROOT_MSG_ID)
        if orig_parent in id_map and id_map[orig_parent] != ROOT_MSG_ID:
            new_parent = id_map[orig_parent]
        else:
            new_parent = summary_msg_id  # first kept message attaches to summary

        new_m = {k: v for k, v in m.items() if k not in ("_id", "messageId", "conversationId", "parentMessageId")}
        new_m["messageId"]       = id_map[m["messageId"]]
        new_m["conversationId"]  = new_conv_id
        new_m["parentMessageId"] = new_parent
        last_copies.append(new_m)

    # ── Insert messages ─────────────────────────────────────────────────────────
    all_msgs = [summary_msg] + last_copies
    result = mongosh(f"db.messages.insertMany(EJSON.deserialize({json.dumps(all_msgs)}))")
    inserted_oids = [v["$oid"] for v in result["insertedIds"].values()]
    print(f"  Inserted {len(inserted_oids)} message(s).")

    # ── Create new conversation ─────────────────────────────────────────────────
    carry = ["endpoint", "model", "agent_id", "maxContextTokens", "resendFiles", "tags", "files", "chatProjectId"]
    carried = {k: orig_conv[k] for k in carry if k in orig_conv and orig_conv[k] is not None}

    new_title = f"{orig_conv.get('title') or 'Conversation'} [compressé]"
    conv_doc  = {
        "conversationId": new_conv_id,
        "user":           orig_user or None,
        "title":          new_title,
        "isArchived":     False,
        "isTemporary":    False,
        "expiredAt":      None,
        "_meiliIndex":    False,
        "__v":            0,
        **carried,
        "createdAt":      {"$date": now_iso},
        "updatedAt":      {"$date": now_iso},
    }

    oids_js = "[" + ", ".join(f"ObjectId('{o}')" for o in inserted_oids) + "]"
    mongosh_exec(
        f"var doc = EJSON.deserialize({json.dumps(conv_doc)});\n"
        f"doc.messages = {oids_js};\n"
        f"db.conversations.insertOne(doc);"
    )

    print(f"  New conversation: '{new_title}'")
    print(f"  UUID: {new_conv_id}")
    print(f"\n✓ Done. Original untouched. New: [résumé] + {len(last_msgs)} derniers messages.")


# ── UI ──────────────────────────────────────────────────────────────────────────

def pick_conversation(convs: list) -> dict | None:
    print("\nRecent conversations:\n")
    for i, c in enumerate(convs):
        n    = len(c.get("messages", []))
        title = c.get("title") or "(untitled)"
        cid  = c.get("conversationId", "")[:8]
        ts   = c.get("createdAt", {})
        date = ts.get("$date", "")[:10] if isinstance(ts, dict) else ""
        print(f"  [{i+1:2}] {title[:50]:<50}  {n:3} msgs  {date}  ({cid}...)")
    print()
    raw = input("Select conversation number (or 'q' to quit): ").strip()
    if raw.lower() == "q":
        return None
    try:
        return convs[int(raw) - 1]
    except (ValueError, IndexError):
        print("Invalid selection.")
        return None


def show_chain_preview(chain: list, keep_last: int):
    n = len(chain)
    print(f"\n  {n} messages in chain  (summary of all + last {keep_last} verbatim)\n")
    for i, m in enumerate(chain):
        role = "👤 User" if m.get("isCreatedByUser") else f"🤖 {m.get('sender','AI')}"
        text = (m.get("text") or "").strip().replace("\n", " ")[:70]
        toks = m.get("tokenCount") or count_tokens_approx(m.get("text") or "")
        tag  = "KEEP" if i >= n - keep_last else "    "
        print(f"    [{i+1:3}] {tag}  {role:<20} ~{toks:4} tok  {text}")
    total = sum((m.get("tokenCount") or count_tokens_approx(m.get("text") or "")) for m in chain)
    print(f"\n  Total: ~{total} tokens")


# ── Main ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="LibreChat context compression — creates a new forked conversation")
    parser.add_argument("--last",      type=int,  default=DEFAULT_LAST, help=f"Last N messages to keep verbatim (default: {DEFAULT_LAST})")
    parser.add_argument("--list-only", action="store_true",             help="Only list conversations")
    parser.add_argument("--conv",      type=str,  default=None,         help="Target conversation UUID (partial ok)")
    args = parser.parse_args()

    print("LibreChat Context Compression Tool")
    print("=" * 40)

    print("\nFetching conversations...", end=" ", flush=True)
    convs = list_conversations(30)
    print(f"{len(convs)} found.")

    if not convs:
        print("No conversations found.")
        sys.exit(0)

    if args.list_only:
        for c in convs:
            n = len(c.get("messages", []))
            print(f"  {c['conversationId']}  {n:3} msgs  {c.get('title','')[:60]}")
        sys.exit(0)

    if args.conv:
        matches = [c for c in convs if c["conversationId"].startswith(args.conv)]
        if not matches:
            print(f"Conversation '{args.conv}' not found in recent 30.")
            sys.exit(1)
        conv = matches[0]
    else:
        conv = pick_conversation(convs)
        if not conv:
            sys.exit(0)

    conv_id = conv["conversationId"]
    print(f"\nSelected: {conv.get('title','(untitled)')!r}  [{conv_id}]")

    print("Loading messages...", end=" ", flush=True)
    messages = get_messages(conv_id)
    chain    = build_main_chain(messages)
    print(f"{len(messages)} messages, main chain: {len(chain)}.")

    if len(chain) < 2:
        print("Chain too short to compress.")
        sys.exit(0)

    keep_last = min(args.last, len(chain) - 1)
    show_chain_preview(chain, keep_last)

    print(f"\nWill create a new conversation:")
    print(f"  • [Résumé de toute la conversation]")
    print(f"  • + {keep_last} derniers messages verbatim")
    print(f"  Original conversation stays untouched.")
    confirm = input("\nProceed? [y/N]: ").strip().lower()
    if confirm != "y":
        print("Aborted.")
        sys.exit(0)

    fork_conversation(conv, chain, keep_last)


if __name__ == "__main__":
    main()
