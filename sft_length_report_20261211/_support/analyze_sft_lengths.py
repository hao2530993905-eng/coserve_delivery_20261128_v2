"""Audit complete trajectories and count native Qwen4 SFT token sequences locally."""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import importlib.util
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

SUPPORT = Path(__file__).resolve().parent
OUTPUT = SUPPORT.parent
ROOT = OUTPUT.parent
DATASETS = ("kimi-gemini-thinking", "kimi-claude-thinking")
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(name, data):
    (SUPPORT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"Blank row: {path}:{i}")
        rows.append(json.loads(line))
    return rows


def text_content(content, counters):
    """Retain observed text once; omit media payloads and image-token estimates."""
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif block.get("type") in ("image", "image_url", "video", "audio", "document"):
                counters["omitted_media_blocks"] += 1
            elif block.get("type") == "tool_reference":
                parts.append(json.dumps(block, ensure_ascii=False, separators=(",", ":")))
                counters["tool_reference_blocks"] += 1
            else:
                raise ValueError(f"Unrecognized text block: {list(block)}")
        return "\n".join(parts)
    raise TypeError(type(content))


def append_assistant(messages, mid, block, counters, state):
    if state.get("mid") != mid:
        messages.append({"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": []})
        state.update(mid=mid, seen=set())
    msg = messages[-1]
    typ = block["type"]
    if typ == "thinking":
        clean = {"type": typ, "thinking": block.get("thinking", "")}
    elif typ == "text":
        clean = {"type": typ, "text": block.get("text", "")}
    elif typ == "tool_use":
        clean = {"type": typ, "id": block["id"], "name": block["name"], "input": block["input"]}
    else:
        raise ValueError(f"Unexpected assistant block: {typ}")
    signature = json.dumps(clean, ensure_ascii=False, sort_keys=True)
    if signature in state["seen"]:
        counters["duplicate_assistant_blocks_removed"] += 1
        return
    state["seen"].add(signature)
    if typ in ("thinking", "text"):
        key = "reasoning_content" if typ == "thinking" else "content"
        value = block.get("thinking" if typ == "thinking" else "text", "")
        msg[key] += ("\n" if msg[key] and value else "") + value
        counters[typ + "_blocks"] += 1
    else:
        msg["tool_calls"].append({"id": block["id"], "type": "function", "function": {
            "name": block["name"], "arguments": block["input"]}})
        counters["tool_calls"] += 1


def load_sample(mp):
    meta = read_json(mp)
    dataset = mp.relative_to(ROOT).parts[0]
    sample_id = mp.parent.relative_to(ROOT).as_posix()
    messages, tools, issues, finals = [], [], [], []
    counters = collections.Counter()
    files = sorted(mp.parent.glob("*.jsonl"))
    expected = [x["file"] for x in meta.get("turns", [])]
    if meta.get("status") != "complete":
        issues.append("thinking_generation_incomplete")
    if len(files) != meta.get("turn_count") or sorted(expected) != sorted(f.name for f in files):
        issues.append("missing_or_extra_turn_file")
    counters["turn_files"] = len(files)
    if dataset == "kimi-claude-thinking":
        src = Path(meta["source_directory"])
        instructions = src / "agent_instructions.md"
        conversation_path = src / "conversation.json"
        for source_file in (instructions, conversation_path):
            if not source_file.is_file():
                issues.append("missing_original_prompt")
            elif meta.get("source_hashes", {}).get(source_file.name) != sha(source_file):
                issues.append("original_prompt_hash_mismatch")
        instruction = instructions.read_text(encoding="utf-8-sig") if instructions.exists() else ""
        conversation = read_json(conversation_path) if conversation_path.exists() else []
        user_turns = [x for x in conversation if x.get("role") == "user"]
        if len(user_turns) != len(files):
            issues.append("original_user_turn_count_mismatch")
        if instruction:
            messages.append({"role": "system", "content": instruction})
    for turn_number, fp in enumerate(files):
        turn_meta = next((t for t in meta.get("turns", []) if t["file"] == fp.name), {})
        if turn_meta.get("output_sha256") != sha(fp):
            issues.append("trajectory_hash_mismatch")
        verification = turn_meta.get("verification", {})
        if verification.get("remaining_empty_blocks", 0):
            issues.append("unfilled_thinking")
        rows = read_rows(fp)
        if verification.get("records") != len(rows):
            issues.append("row_count_mismatch")
        calls, results = [], []
        if dataset == "kimi-gemini-thinking":
            header, steps = rows[0], rows[1:]
            tools = header.get("tools", [])
            system = "\n\n".join(x for x in [header.get("system_prompt", ""), header.get("castudio_context", "")] if x)
            messages.extend([{"role": "system", "content": system}, {"role": "user", "content": header["user_prompt"]}])
            counters["omitted_media_blocks"] += len(header.get("images", []))
            if header.get("step_count") != len(steps):
                issues.append("step_count_mismatch")
            if not steps or not steps[-1].get("is_final"):
                issues.append("missing_final_step")
            counters["steps"] += len(steps)
            for step in steps:
                cot = step.get("reasoning_content", "")
                if step.get("reasoning_metadata", {}).get("masked") and not cot.strip():
                    issues.append("empty_thinking")
                if cot:
                    counters["thinking_blocks"] += 1
                msg = {"role": "assistant", "reasoning_content": cot,
                       "content": step.get("content", ""), "tool_calls": step.get("tool_calls", [])}
                messages.append(msg)
                if msg["content"]:
                    counters["text_blocks"] += 1
                calls.extend(c["id"] for c in msg["tool_calls"])
                counters["tool_calls"] += len(msg["tool_calls"])
                counters["omitted_media_blocks"] += len(step.get("step_images", []))
                for tr in step.get("tool_results", []):
                    messages.append({"role": "tool", "tool_call_id": tr["tool_use_id"],
                                     "content": text_content(tr.get("content"), counters)})
                    results.append(tr["tool_use_id"])
                    counters["tool_results"] += 1
                    counters["omitted_media_blocks"] += len(tr.get("images", []))
            final = steps[-1].get("content", "") if steps else ""
        else:
            initial_user = text_content(user_turns[turn_number].get("content"), counters) if turn_number < len(user_turns) else ""
            if initial_user:
                messages.append({"role": "user", "content": initial_user})
            end_results = [r for r in rows if r.get("type") == "result"]
            if not end_results or rows[-1].get("type") != "result":
                issues.append("missing_terminal_result")
            elif end_results[-1].get("is_error") or end_results[-1].get("subtype") != "success" or end_results[-1].get("terminal_reason") != "completed":
                issues.append("terminal_error_or_interruption")
            assistant_texts = []
            state = {"mid": None, "seen": set()}
            skipped_prompt = False
            for row_index, row in enumerate(rows):
                typ = row.get("type")
                if typ not in ("assistant", "user"):
                    counters["omitted_telemetry_events"] += 1
                    continue
                message = row.get("message", {})
                content = message.get("content", [])
                if not isinstance(content, list):
                    content = [{"type": "text", "text": str(content)}]
                if typ == "assistant":
                    mid = message.get("id") or f"line_{row_index}"
                    for b in content:
                        if b.get("type") == "tool_use":
                            calls.append(b["id"])
                        elif b.get("type") == "thinking" and not b.get("thinking", "").strip():
                            issues.append("empty_thinking")
                        elif b.get("type") == "text":
                            assistant_texts.append(b.get("text", ""))
                        append_assistant(messages, mid, b, counters, state)
                else:
                    state["mid"] = None
                    for b in content:
                        if b.get("type") == "tool_result":
                            messages.append({"role": "tool", "tool_call_id": b["tool_use_id"],
                                             "content": text_content(b.get("content"), counters)})
                            results.append(b["tool_use_id"])
                            counters["tool_results"] += 1
                        elif b.get("type") == "text":
                            txt = b.get("text", "")
                            # A stream occasionally includes its initial user request; add it only once.
                            if not skipped_prompt and txt == initial_user:
                                skipped_prompt = True
                                counters["duplicate_user_prompts_removed"] += 1
                            elif txt:
                                messages.append({"role": "user", "content": txt})
                        elif b.get("type") == "image":
                            counters["omitted_media_blocks"] += 1
                        else:
                            raise ValueError(f"Unexpected user block: {b.get('type')}")
            final = assistant_texts[-1] if assistant_texts else ""
            if end_results and end_results[-1].get("result") != final:
                issues.append("terminal_answer_mismatch")
        if not final.strip():
            issues.append("empty_final_answer")
        finals.append({"file": fp.name, "text": final})
        if collections.Counter(calls) != collections.Counter(results):
            issues.append("unmatched_tool_call_result")
    facts = {"dataset": dataset, "task_id": meta["task_id"], "version": mp.parent.name,
             "sample_id": sample_id, "status": meta.get("status"), "issues": sorted(set(issues)),
             "trajectory_files": [f.relative_to(ROOT).as_posix() for f in files],
             "trajectory_bytes": sum(f.stat().st_size for f in files),
             "metadata_bytes": mp.stat().st_size, "counters": dict(counters),
             "final_answers": finals, "needs_multi_turn": meta.get("task", {}).get("needs_multi_turn", False)}
    return facts, messages, tools


class NativeTokenizer:
    def __init__(self):
        sys.path.insert(0, str(ROOT / "thinking_simulation/runtime/tokenizer_libs"))
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe
        folder = SUPPORT / "qwen4_tokenizer"
        config = read_json(folder / "tokenizer_config.json")
        tree = ast.parse((folder / "tokenization_qwen4.py").read_text(encoding="utf-8"))
        klass = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "Qwen4Tokenizer")
        pattern = next(ast.literal_eval(x.value) for x in klass.body if isinstance(x, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pat_str" for t in x.targets))
        ranks = load_tiktoken_bpe(str(folder / "tiktoken.model"))
        known = {int(k): v["content"] for k, v in config["added_tokens_decoder"].items()}
        specials = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(len(ranks), len(ranks) + 276)}
        self.model = tiktoken.Encoding(name="qwen4_35b_a3b_native", pat_str=pattern, mergeable_ranks=ranks, special_tokens=specials)
        assert len(ranks) == 248044 and self.model.n_vocab == 248320
        self.version = tiktoken.__version__
        spec = importlib.util.spec_from_file_location("qwen4_official_encoder", folder / "encoding_qwen4.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        self.encoder = module.Qwen4ChatEncoder(self)
        expected = [248045,8678,198,24342,286,4879,369,716,310,1496,13,248046,198,248045,846,198,7734,264,12654,709,310,10562,1330,10300,10278,11140,13,361,26003,29,248046,198,248045,74455,198,248068]
        actual = self.encoder.render_tokens([{"role":"user", "content":"Write a Python function to merge two sorted linked lists. <think>"}], [], add_generation_prompt=True, reasoning_effort="high", preserve_thinking=True)
        if actual != expected:
            raise AssertionError({"official_example_expected":expected,"actual":actual})

    def tokenize_segment(self, text, *, allow_special=False):
        return self.model.encode(text, allowed_special="all") if allow_special else self.model.encode(text, disallowed_special=())

    def decode(self, token_ids, **kw):
        return self.model.decode([token_ids] if isinstance(token_ids, int) else token_ids)

    @lru_cache(maxsize=16000)
    def count(self, text, allow_special=False):
        return len(self.tokenize_segment(text, allow_special=allow_special))

    def measure(self, messages, tools):
        segs = self.encoder.encode(messages, tools=tools, add_generation_prompt=False, reasoning_effort="high", preserve_thinking=True)
        counts = collections.Counter()
        for seg in segs:
            counts[seg.tag] += self.count(seg.text, seg.allow_special)
        cot = sum(self.count(s.text, False) for s in segs if s.tag == "asst/think" and not s.allow_special)
        return {"full_tokens":sum(counts.values()), "cot_tokens":cot,
                "serialized_utf8_bytes":sum(len(s.text.encode("utf-8")) for s in segs),
                "segment_token_counts":dict(counts)}


def run(audit_only=False):
    tokenizer = None if audit_only else NativeTokenizer()
    facts_all, candidates, flags = [], [], []
    for ds in DATASETS:
        for i, mp in enumerate(sorted((ROOT / ds).rglob("metadata.json")), 1):
            facts, messages, tools = load_sample(mp)
            if tokenizer and not facts["issues"]:
                facts.update(tokenizer.measure(messages, tools))
                actual_cot = sum(tokenizer.count(m.get("reasoning_content", "").strip()) for m in messages if m["role"] == "assistant")
                if actual_cot != facts["cot_tokens"]:
                    raise AssertionError((facts["sample_id"], actual_cot, facts["cot_tokens"], facts["segment_token_counts"]))
                facts["non_cot_tokens"] = facts["full_tokens"] - facts["cot_tokens"]
                for message_index, m in enumerate(messages):
                    cot = m.get("reasoning_content", "").strip()
                    if cot and re.search(r"[\u4e00-\u9fff]", cot):
                        candidates.append({"dataset":ds,"sample_id":facts["sample_id"],"message_index":message_index,
                                           "text":cot,"tokens":tokenizer.count(cot),"sha256":hashlib.sha256(cot.encode()).hexdigest()})
            for final in facts["final_answers"]:
                hits = [w for w in ["未完成", "没能", "未能", "无法完成", "没有完成", "尚未", "未执行", "中断", "not completed", "unable to complete", "incomplete", "cannot complete"] if w in final["text"]]
                if hits:
                    flags.append({"sample_id":facts["sample_id"],"file":final["file"],"hits":hits,"text":final["text"]})
            facts_all.append(facts)
            if i % 20 == 0:
                print(ds, i, "processed", flush=True)
    save_json("audit.json", facts_all)
    save_json("semantic_completion_flags.json", flags)
    print("AUDIT_COUNTS",json.dumps({ds:{"samples":sum(f["dataset"]==ds for f in facts_all),
           "excluded_structural":sum(f["dataset"]==ds and bool(f["issues"]) for f in facts_all),
           "semantic_flags":sum(f["sample_id"].startswith(ds+"/") for f in flags)} for ds in DATASETS}))
    if tokenizer:
        save_json("measured_lengths.json", {"tokenizer_revision":REVISION,"tiktoken_version":tokenizer.version,"samples":facts_all})
        # Two samples from each token-length quartile, separately for the two corpora.
        selected = []
        for ds in DATASETS:
            unique = {c["sha256"]:c for c in reversed(candidates) if c["dataset"]==ds}
            ordered = sorted(unique.values(),key=lambda c:(c["tokens"],c["sha256"]))
            for quartile in range(4):
                group = ordered[len(ordered)*quartile//4:len(ordered)*(quartile+1)//4]
                for fraction in (0.25,0.75):
                    chosen = dict(group[min(len(group)-1,int(len(group)*fraction))])
                    full_text = chosen["text"]
                    # Select a short contiguous run of complete sentences near a stable anchor.
                    sentences = [s for s in re.split(r"(?<=[。！？])|\n\n", full_text) if s.strip()]
                    anchor = int(chosen["sha256"][:8],16) % len(sentences)
                    excerpt = sentences[anchor]
                    start, end = anchor, anchor+1
                    while len(excerpt) < 260 and (start>0 or end<len(sentences)):
                        if end<len(sentences) and len(excerpt)+len(sentences[end]) <= 520:
                            end += 1
                        elif start>0 and len(excerpt)+len(sentences[start-1]) <= 520:
                            start -= 1
                        else:
                            break
                        excerpt = "".join(sentences[start:end])
                    chosen.update(quartile=quartile+1, english="", source_full_tokens=chosen["tokens"],
                                  source_full_chars=len(full_text),text=excerpt.strip(),tokens=tokenizer.count(excerpt.strip()))
                    selected.append(chosen)
        save_json("translation_calibration.json",selected)
        save_json("cot_population.json",{"blocks":len(candidates),"unique_blocks":len({c['sha256'] for c in candidates}),
                   "datasets":{ds:{"blocks":sum(c['dataset']==ds for c in candidates),
                                   "unique_blocks":len({c['sha256'] for c in candidates if c['dataset']==ds}),
                                   "tokens":sum(c['tokens'] for c in candidates if c['dataset']==ds)} for ds in DATASETS}})
        print("TOKEN_COUNTS",json.dumps({ds:{"total":sum(f.get('full_tokens',0) for f in facts_all if f['dataset']==ds),
            "cot":sum(f.get('cot_tokens',0) for f in facts_all if f['dataset']==ds)} for ds in DATASETS}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--audit-only",action="store_true")
    args=parser.parse_args()
    run(args.audit_only)
