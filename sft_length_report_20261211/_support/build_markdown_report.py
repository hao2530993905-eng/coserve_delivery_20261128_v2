"""Build Markdown-only deliverables from audited native-tokenizer measurements."""
from __future__ import annotations

import collections
import json
import math
import statistics
from pathlib import Path

FOLDER=Path(__file__).resolve().parent
OUT=FOLDER.parent
DATA=json.loads((FOLDER/"measured_lengths.json").read_text(encoding="utf-8"))
SAMPLES=DATA["samples"]
CAL=json.loads((FOLDER/"translation_calibration.json").read_text(encoding="utf-8"))
DATASETS=("kimi-gemini-thinking","kimi-claude-thinking")
REVISION=DATA["tokenizer_revision"]


def quantile(values, p):
    values=sorted(values)
    index=(len(values)-1)*p
    low,high=math.floor(index),math.ceil(index)
    return values[low]+(values[high]-values[low])*(index-low)


def describe(values):
    return {"n":len(values),"mean":statistics.mean(values),"p50":quantile(values,.5),
            "p90":quantile(values,.9),"max":max(values),"sum":sum(values)}


def tokens(value):
    return f"{value/1_000_000:.2f}M" if value>=1_000_000 else f"{value/1000:.1f}K"


def size(value):
    return f"{value/1_000_000:.2f} MB" if value>=1_000_000 else f"{value/1000:.1f} KB"


def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join("---" for _ in headers)+" |"]+
                     ["| "+" | ".join(str(x) for x in row)+" |" for row in rows])


def write(name,lines):
    (OUT/name).write_text("\n".join(lines).rstrip()+"\n",encoding="utf-8")


summary={}
for ds in DATASETS:
    subset=[s for s in SAMPLES if s["dataset"]==ds and not s["issues"]]
    cal=[c for c in CAL if c["dataset"]==ds]
    ratio=sum(c["english_tokens"] for c in cal)/sum(c["tokens"] for c in cal)
    actual=describe([s["full_tokens"] for s in subset])
    estimated=describe([s["non_cot_tokens"]+ratio*s["cot_tokens"] for s in subset])
    high=describe([s["non_cot_tokens"]+1.25*s["cot_tokens"] for s in subset])
    low=describe([s["non_cot_tokens"]+1.00*s["cot_tokens"] for s in subset])
    summary[ds]={"samples":subset,"actual":actual,"estimated":estimated,"low":low,"high":high,"ratio":ratio,
                 "mean_file_bytes":statistics.mean(s["trajectory_bytes"] for s in subset),
                 "cot_total":sum(s["cot_tokens"] for s in subset),"cal":cal}

main=["# 完整 SFT 数据长度统计报告","","统计日期：2026-12-11。训练目标模型：[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)。","",
      "**统计对象为整条完整 SFT 序列**：系统提示、各轮用户提示、所有 Step 的 `<think>CoT`、助手正文与最终回答、工具调用及工具返回，按时间顺序组成一条序列。每个生成版本算一条，多轮对话合并。","",
      "**thinking 来源说明：** `kimi-claude-thinking` 是 Claude 执行轨迹配合 Kimi 补写 thinking 的数据。重新逐字段核对，213 个版本均包含非空 thinking 正文，共 1,605 段；其中 1,593 段明确标记 `generation_type=kimi_simulated_thinking`、`is_original_reasoning=false`，另 12 段是源文件保留、未带 simulation 标记的短文本。这些记录不构成 213 条 Claude 原生完整思维链。本文统计的是目录内现有正文与轨迹构成的 SFT 序列。","",
      "## 1. 完整性检查与样本范围","",
      "按确认的标准，只剔除日志或 thinking 补写不完整的样本，保留轨迹完整的失败、部分完成和澄清尝试。两份数据均通过本次结构完整性检查，剔除数为 0。","",
      table(["数据集","任务数","检查版本数","对话轮数","thinking 块数","工具调用 / 返回","剔除数","纳入样本数"],
            [[ds,len({s['task_id'] for s in v['samples']}),len(v['samples']),sum(s['counters']['turn_files'] for s in v['samples']),
              sum(s['counters']['thinking_blocks'] for s in v['samples']),
              f"{sum(s['counters']['tool_calls'] for s in v['samples'])} / {sum(s['counters']['tool_results'] for s in v['samples'])}",0,len(v['samples'])]
             for ds,v in summary.items()]),"",
      "核对项目包括：`metadata.status=complete`、声明轮次与实际文件一致、轨迹 SHA-256 与元数据一致、记录数一致、需补写的 thinking 非空、工具调用与返回逐一匹配，以及最终回答和结束记录。Gemini 的 24 条轨迹均以最终 Step 结束；Claude 的 251 个轮次均以 `success / completed / end_turn` 结束。Claude 的原始提示文件也通过来源哈希核对。","",
      "Claude 的版本分布为：90 个任务各 1 个版本，60 个任务各 2 个版本，1 个任务有 3 个版本，合计 `90×1 + 60×2 + 1×3 = 213` 个版本，对应 151 个任务。thinking 正文位于 `message.content[]` 中 `type=thinking` 块的 `thinking` 字段；`system/subtype=thinking_tokens` 事件只记录计数，不是正文。","",
      "`hard100-787/1`、`hard100-799/1` 等样本虽然在最终回答中说明部分工程要求未满足，但日志和 thinking 完整，按约定保留。Gemini `hard100-009` 的两个版本停在识别与确认阶段，符合该轮用户“先识别、拍板后再切”的要求。","",
      "## 2. 当前中文 CoT：完整 SFT 序列实测长度","",
      "单位为 tokens。K = 1,000，M = 1,000,000。", "",
      table(["数据集","样本数","平均值（Mean）","中位数（P50）","P90","最大值（Max）","平均轨迹文件大小"],
            [[ds,v['actual']['n'],tokens(v['actual']['mean']),tokens(v['actual']['p50']),tokens(v['actual']['p90']),tokens(v['actual']['max']),size(v['mean_file_bytes'])+" / 条"] for ds,v in summary.items()]),"",
      "平均轨迹文件大小取每条样本全部轨迹 JSONL 的实际字节之和，再对样本取平均，排除 `metadata.json`。KB/MB 使用十进制；原始 JSONL 的图片 Base64、遥测字段仍占磁盘空间，分词统计只纳入可见文本与聊天协议。","",
      "## 3. CoT 改为英文：完整 SFT 序列估算长度","",
      "只将 CoT 做忠实等义英译，保留其中的代码、数字、公式、路径和标识符；系统/用户提示、助手正文与最终回答、工具调用及工具返回沿用当前文本。下表每个值仍是整条 SFT 序列的总长度。","",
      table(["数据集","样本数","平均值（Mean，估）","中位数（P50，估）","P90（估）","最大值（Max，估）"],
            [[ds,v['estimated']['n'],tokens(v['estimated']['mean']),tokens(v['estimated']['p50']),tokens(v['estimated']['p90']),tokens(v['estimated']['max'])] for ds,v in summary.items()]),"",
      table(["数据集","当前全量 tokens","英文 CoT 后全量 tokens（估）","完整序列平均增幅","当前 CoT 占完整序列比重"],
            [[ds,tokens(v['actual']['sum']),tokens(v['estimated']['sum']),f"{(v['estimated']['mean']/v['actual']['mean']-1)*100:.2f}%",f"{v['cot_total']/v['actual']['sum']*100:.2f}%"] for ds,v in summary.items()]),"",
      "英文估算逐条计算后重新求 Mean、P50、P90 和 Max，不能把整条序列直接乘上语言换算系数。平均轨迹文件大小为现有中文文件的磁盘实测值；尚未生成全量英文文件，因此不报告英文文件大小。","",
      "### 英文换算依据","",
      "从两份数据分别按完整 CoT 块的 token 长度划分四分位，每个四分位选 2 块，再从每块取一个连续、完整句子的片段，共 16 段。为片段撰写保留原意的英文译文后，使用同一 Qwen4 原生 tokenizer 重新计数。固定采样规则、来源和逐段中英文本见 [英文 CoT 换算校准](英文CoT换算校准.md)。","",
      table(["来源","片段数","中文片段 tokens","英文片段 tokens","英文 / 中文 CoT 系数"],
            [[ds,len(v['cal']),sum(c['tokens'] for c in v['cal']),sum(c['english_tokens'] for c in v['cal']),f"{v['ratio']:.4f}"] for ds,v in summary.items()]),"",
      "各数据集使用“英文片段总 tokens ÷ 中文片段总 tokens”作为中心系数。16 段的单段比值为 "
      f"{min(c['ratio'] for c in CAL):.3f}–{max(c['ratio'] for c in CAL):.3f}。这是小样本翻译校准，实际英文 CoT 的篇幅还会随翻译或重写风格变化。", "",
      "计算公式：","","```text","完整英文 CoT 序列 tokens（估）","= 当前完整序列 tokens − 当前 CoT 正文 tokens + 当前 CoT 正文 tokens × 换算系数","```","",
      "其中只替换 `<think>` 内的 CoT 正文 tokens，聊天角色标记、`<think>` 标签及工具协议保留。","",
      "### 预算情景范围","",
      "用英文/中文 CoT 系数 1.00–1.25 做宽松的预算情景，覆盖本次 16 段校准中观察到的比值。下表是完整序列长度的情景范围，不是统计置信区间。","",
      table(["数据集","Mean 情景范围","P50 情景范围","P90 情景范围","Max 情景范围"],
            [[ds]+[f"{tokens(v['low'][key])}–{tokens(v['high'][key])}" for key in ['mean','p50','p90','max']] for ds,v in summary.items()]),"",
      "## 4. 分词与重建方法","",
      f"使用官方模型仓库固定 revision `{REVISION}` 中的 `tiktoken.model`、特殊 token 配置和原生 `encoding_qwen4.py`。BPE 正则直接读取同 revision 的 `tokenization_qwen4.py`，本地通过 `tiktoken {DATA['tiktoken_version']}` 计数，并核对通过官方文档给出的完整 token-ID 示例。使用原生分段编码，以区分协议特殊 token 和正文中同名的普通文本。", "",
      "编码参数为 `preserve_thinking=True`、`reasoning_effort=\"high\"`、`add_generation_prompt=False`。完整序列含原生协议自动加入的 reasoning-effort 系统说明、消息边界、thinking 标签及工具调用格式。历史各轮 thinking 全部保留，不做截断、packing 或长度上限裁切。","",
      "- Gemini：读取轨迹头的 `system_prompt`、`castudio_context`、`user_prompt` 和工具 schema，再顺序加入全部 Step 的推理、正文、工具调用与工具返回。","- Claude：从 `metadata.source_directory` 指向的原始 `agent_instructions.md` 和 `conversation.json` 补入执行指令及每轮用户请求；同一 assistant message ID 的分块合并，保留工具返回和运行时实际注入的技能文本。","- 每条轨迹中的内容只保存一次。Claude 的 `result.result` 是最终回答副本，最终回答从 assistant 消息计入一次；不累加每次 API 调用反复携带的历史上下文，也不使用旧的 `usage` 或 Kimi 补写成本。","- 排除思考补写器自己的系统提示、运行日志、时间戳、token 用量字段、签名、哈希和图片二进制。图片不计算视觉 token，统计结果对应完整的文本 SFT 序列。","",
      "本次按现存可见内容重建序列。Claude 的平台隐藏基础 system prompt 和完整原生工具 schema 未保存在这些轨迹中，未额外估填；Gemini 使用其已保存的工具 schema。若正式训练管线另行添加这些文本或使用其他转换模板，应加上对应开销。","",
      "P50/P90 使用线性插值，位置为 `(n−1)×p`，与常用 `PERCENTILE.INC` 口径一致。表格仅对展示值四舍五入；逐条实测为整数 tokens，英文估算保留小数进行汇总。","",
      "## 5. 最长样本与复核明细","",
      table(["数据集","当前最长样本","完整 tokens（实测）","英文 CoT 后该样本 tokens（估）"],
            [[ds,(m:=max(v['samples'],key=lambda s:s['full_tokens']))['sample_id'],f"{m['full_tokens']:,}",f"{m['non_cot_tokens']+v['ratio']*m['cot_tokens']:,.1f}"] for ds,v in summary.items()]),"",
      "[逐条统计明细](逐条统计明细.md) 列出所有 237 条样本的轮数、完整实测长度、CoT 正文长度、英文估算长度、预算区间和轨迹文件大小。源数据文件保持原样。","",
      "官方依据：[Qwen4 tokenizer 说明](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/"+REVISION+"/README-tokenizer.md)、[原生 Chat Encoder](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/"+REVISION+"/encoding_qwen4.py)。"]
write("完整SFT长度统计报告.md",main)

detail=["# 完整 SFT 长度逐条明细","","对应 [主报告](完整SFT长度统计报告.md)。样本单位为任务下的一个生成版本，多轮合并。所有行均通过结构完整性检查。完整记录的任务失败或部分完成尝试保留。","",
        "实测 tokens 含系统/用户提示、全部 Step、正文、最终回答、工具交互与原生聊天协议。CoT 列只用于解释换算；英文估算列为整条完整序列长度。预算下/上界分别使用 CoT 系数 1.00/1.25。文件大小为该版本轨迹 JSONL 的字节总数，排除元数据。","",
        "英文估算值按条取整展示，汇总使用未取整值。点击任务编号可定位原始样本目录。"]
for ds,v in summary.items():
    detail += ["",f"## {ds}","",table(["任务","版本","轮数","完整 tokens（实测）","CoT 正文 tokens","英文 CoT 后完整 tokens（估）","预算下界","预算上界","轨迹字节数"],
        [[f"[{s['task_id']}](../{s['sample_id']}/)",s['version'],s['counters']['turn_files'],f"{s['full_tokens']:,}",f"{s['cot_tokens']:,}",
          f"{s['non_cot_tokens']+v['ratio']*s['cot_tokens']:,.0f}",f"{s['full_tokens']:,}",f"{s['non_cot_tokens']+1.25*s['cot_tokens']:,.0f}",f"{s['trajectory_bytes']:,}"] for s in v['samples']])]
write("逐条统计明细.md",detail)

calibration=["# 英文 CoT 换算校准","","对应 [主报告](完整SFT长度统计报告.md)。从原始 CoT 中固定抽取 16 段，并为这些片段撰写忠实英文译文，以校准英文/中文 token 比。代码、数字、公式与标识符按原意保留。这里只翻译用于换算的片段，全量英文 CoT 尚未生成。","",
             "每份数据先对 CoT 正文去重，再按完整块 token 长度排序，分成四组；每组取排序位置约 25% 和 75% 的块。以块文本 SHA-256 的前 8 位选择句子起点，再向相邻完整句扩展，尽量得到 260–520 字符的连续片段，较短块使用全文。分位组描述原始完整块长度，不是截取后片段长度。","",
             "分词使用与主报告相同的官方 Qwen4 BPE，将正文按普通文本编码。以下英文为等义翻译样例，可逐段检查其信息量。"]
for i,c in enumerate(CAL,1):
    calibration += ["",f"## 片段 {i:02d}：{c['dataset']}，长度四分位组 {c['quartile']}","",
                    f"来源：`{c['sample_id']}`，重建消息索引 `{c['message_index']}`（从 0 开始）。原始 CoT 块 {c['source_full_tokens']} tokens，校准片段中文 {c['tokens']} tokens、英文 {c['english_tokens']} tokens，比值 **{c['ratio']:.4f}**。","",
                    "中文：","","> "+c['text'].replace("\n","\n> "),"","英文：","","> "+c['english'].replace("\n","\n> ")]
write("英文CoT换算校准.md",calibration)

save={ds:{k:val for k,val in v.items() if k not in ['samples','cal']} for ds,v in summary.items()}
(FOLDER/"summary.json").write_text(json.dumps(save,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({ds:{"samples":v['actual']['n'],"actual_mean":v['actual']['mean'],"english_mean":v['estimated']['mean'],"ratio":v['ratio']} for ds,v in summary.items()}))
print("MARKDOWN_REPORTS",len(list(OUT.glob('*.md'))))
