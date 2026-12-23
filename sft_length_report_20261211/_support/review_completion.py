import json, re, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
folder=Path(__file__).resolve().parent
root=folder.parent.parent
data=json.loads((folder/"measured_lengths.json").read_text(encoding="utf-8"))["samples"]
terms=["未完成","没能","未能","未执行","没有做","未做","尚未做","未建","没有建","未满足","暂未","无法完成","不能完成","没有导出","尚未导出","未导出","未实现","未生成","没有做到","没有加","未加","没有处理","未处理","未重现","没有改","未修改","省略","没有建入"]
unique={}
for sample in data:
    final=sample["final_answers"][-1]["text"]
    hits=[]
    for term in terms:
        for match in re.finditer(re.escape(term),final):
            a,b=max(0,match.start()-45),min(len(final),match.end()+100)
            if not any(a>=h[0] and b<=h[1] for h in hits):
                hits.append((a,b))
    if not hits: continue
    key=(sample["dataset"],sample["task_id"])
    if key in unique:
        unique[key]["samples"].append(sample["sample_id"])
        continue
    meta=json.loads((root/sample["sample_id"]/"metadata.json").read_text(encoding="utf-8"))
    users=[]
    if sample["dataset"]=="kimi-claude-thinking":
        conversation=json.loads((Path(meta["source_directory"])/"conversation.json").read_text(encoding="utf-8"))
        users=[x["content"] for x in conversation if x.get("role")=="user"]
    item={"dataset":sample["dataset"],"task_id":sample["task_id"],"samples":[sample["sample_id"]],
          "prompt":meta["task"].get("user_prompt",meta["task"].get("prompt","")),
          "last_user":users[-1] if users else "", "final":final,
          "snippets":[final[a:b].replace("\n"," ") for a,b in sorted(hits)]}
    unique[key]=item
items=list(unique.values())
(folder/"completion_candidates.json").write_text(json.dumps(items,ensure_ascii=False,indent=2),encoding="utf-8")
start=int(sys.argv[1]) if len(sys.argv)>1 else 0
end=int(sys.argv[2]) if len(sys.argv)>2 else len(items)
print("CANDIDATES",len(items))
for i,item in list(enumerate(items))[start:end]:
    print("\nINDEX",i,item["dataset"],item["task_id"],"VERSIONS",len(item["samples"]))
    print("PROMPT",item["prompt"][:280])
    if item["last_user"] and item["last_user"]!=item["prompt"]:
        print("LAST_USER",item["last_user"][:300])
    for txt in item["snippets"][:4]:print("OMISSION",txt)
