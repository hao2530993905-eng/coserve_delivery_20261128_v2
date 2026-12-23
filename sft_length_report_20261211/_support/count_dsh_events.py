"""Count recorded DSH message contents once with the pinned native Qwen4 encoder."""
import collections
import hashlib
import json
import sys
from pathlib import Path

from analyze_sft_lengths import NativeTokenizer, REVISION


def text_parts(parts, expected):
    assert isinstance(parts,list)
    assert all(b.get("type") in expected for b in parts), [b.get("type") for b in parts]
    return "\n".join(b.get("text","") for b in parts if b.get("type")=="text")


def count(path):
    data=path.read_bytes()
    rows=[json.loads(line) for line in data.decode("utf-8-sig").splitlines() if line.strip()]
    tokenizer=NativeTokenizer()
    messages=[]
    tools=None
    ids=set()
    calls=[]
    results=[]
    counters=collections.Counter()
    for row in rows:
        kind=row["type"]
        value=row["data"]
        if kind=="request/header":
            assert tools is None,"Multiple request headers require a separate schema-update policy"
            tools=value["header"]["tools"]
        elif kind in ("system/message","user/message","assistant/message","tool/result"):
            assert row.get("surfaceOp")=="append"
            original=value.get("message",value)
            assert original["id"] not in ids,"Repeated message ID"
            ids.add(original["id"])
            role=original["role"]
            parts=original["content"]
            if role=="assistant":
                msg={"role":"assistant","content":text_parts(parts,{"text","reasoning","tool-call"}),
                     "reasoning_content":"\n".join(b.get("text","") for b in parts if b["type"]=="reasoning"),
                     "tool_calls":[]}
                for b in parts:
                    if b["type"]=="reasoning":
                        counters["reasoning_blocks"]+=1
                        counters["nonempty_reasoning_blocks"]+=bool(b.get("text","").strip())
                    elif b["type"]=="tool-call":
                        calls.append(b["id"])
                        msg["tool_calls"].append({"id":b["id"],"type":"function",
                            "function":{"name":b["name"],"arguments":b["arguments"]}})
            else:
                msg={"role":role,"content":text_parts(parts,{"text"})}
                if role=="tool":
                    msg["tool_call_id"]=original["toolCallId"]
                    results.append(original["toolCallId"])
            messages.append(msg)
            counters[role+"_messages"]+=1
        elif kind=="turn/end":
            counters["turns"]+=1
    assert tools is not None
    assert collections.Counter(calls)==collections.Counter(results)
    measured=tokenizer.measure(messages,tools)
    # Verify the count against the official encoder's direct token-ID output.
    direct=tokenizer.encoder.render_tokens(messages,tools=tools,add_generation_prompt=False,
                                           reasoning_effort="high",preserve_thinking=True)
    assert len(direct)==measured["full_tokens"]
    labeled_ids,labels=tokenizer.encoder.render_tokens_and_labels(messages,tools=tools,
        add_generation_prompt=False,reasoning_effort="high",preserve_thinking=True)
    assert labeled_ids==direct
    loss_tokens=sum(label!=-100 for label in labels[1:])
    segments=measured["segment_token_counts"]
    category={
        "system_text":segments.get("sys/content",0),
        "user_text":segments.get("user/content",0),
        "cot_text":measured["cot_tokens"],
        "assistant_text":segments.get("asst/content",0),
        "tool_call_body":segments.get("tc/body",0),
        "tool_result_text":segments.get("tool/content",0),
        "tool_definitions_and_instructions":sum(v for k,v in segments.items() if k.startswith("tools/")),
    }
    category["protocol_and_separators"]=measured["full_tokens"]-sum(category.values())
    result={"path":str(path.resolve()),"source_sha256":hashlib.sha256(data).hexdigest(),
            "file_bytes":len(data),"event_rows":len(rows),"tokenizer":"Qwen/Qwen4-35B-A3B",
            "revision":REVISION,"counters":dict(counters),"tool_schemas":len(tools),
            "tool_calls":len(calls),"tool_results":len(results),"measurement":measured,
            "assistant_only_loss_tokens":loss_tokens,
            "masked_input_positions":sum(label==-100 for label in labels),
            "category_tokens":category,
            "turn_end":[r["data"] for r in rows if r["type"]=="turn/end"],
            "status":json.loads((path.parent/"status.json").read_text(encoding="utf-8-sig")),
            "answer_file_bytes":(path.parent/"answer.txt").stat().st_size}
    output=Path(__file__).resolve().parent/"single_dsh_coserve026_sample3_length.json"
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=True,indent=2))


if __name__=="__main__":
    count(Path(sys.argv[1]))
