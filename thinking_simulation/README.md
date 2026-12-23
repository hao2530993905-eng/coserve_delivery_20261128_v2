# Kimi 模拟 thinking 补全

**Opus 5.5 ms-swift 数据 + GPT 接口扩展：** 请看 [README_OPUS55.md](README_OPUS55.md)。入口为 `run.ps1 --format opus55` 或 `run_opus55.ps1`，专用提示词为 `simulation_prompt_opus55.txt`，模型配置为 `opus55.env`。以下原有 Claude/Gemini 说明继续适用于旧入口。

使用 Claude Code 的非交互接口，将 Claude 或 Gemini 的 CAD Agent 轨迹中缺失的思考补为 Kimi 生成的中文决策说明。输入格式、任务范围、输出、模型、端点、并发和重试均由参数指定。补齐程序只使用 Python 标准库；Gemini 脱敏脚本可选用项目内安装的 tiktoken 统计参考 token。项目内安装器面向 Windows x64。

生成文本是事后模拟，不是 Fable 5.2 的真实内部思考。原始交付目录保持原样；已有 thinking 正文保留，每个新增块记录 Kimi 来源，原始签名不用于新文本。保留的原始模型名称和运行统计仅描述原执行过程。

connection.json 只保存端点、模型、程序位置和凭据文件路径。密钥在运行时读取，不写入结果、提示词或启动命令。Claude Code 使用本目录 runtime/ 下按任务和位置隔离的临时配置，本次运行结束后清理。

## 运行

以下命令在交付包外层目录执行。run.ps1 自动使用安装时记录的 Python；也可以用 Python 3.12+ 执行 run.py 并传入相同参数。

```powershell
Set-Location 'D:\迅雷下载\coserve_delivery_20261128_v2'

# 查看计划，不调用 API、不写输出。
.\thinking_simulation\run.ps1 --input '.\coserve_delivery_20261128_v2' --task hard100-998 --dry-run

# 单题，包含该题的全部轮次。
.\thinking_simulation\run.ps1 --input '.\coserve_delivery_20261128_v2' --task hard100-998

# 指定某一轮文件，也会处理该任务的全部轮次。
.\thinking_simulation\run.ps1 --input '.\coserve_delivery_20261128_v2\tasks\hard100-998\turn_01.stream.jsonl'

# 多个指定题目，或通配符选择。
.\thinking_simulation\run.ps1 --input '.\coserve_delivery_20261128_v2' --task hard100-998 --task hard100-063
.\thinking_simulation\run.ps1 --input '.\coserve_delivery_20261128_v2' --task-pattern 'hard100-9*' --limit 3

# 选择除了 hard100-9* 以外的全部任务。
.\thinking_simulation\run.ps1 --input '.\coserve_delivery_20261128_v2' --all --exclude-task-pattern 'hard100-9*' --limit 1000 --workers 4

# 指定输出文件夹；默认是交付包外层的 kimi-claude-thinking/。
.\thinking_simulation\run.ps1 --input '.\coserve_delivery_20261128_v2' --task hard100-998 --output '.\my-thinking-output'

# 全量；执行前可先加 --dry-run 查看范围。
.\thinking_simulation\run.ps1 --input '.\coserve_delivery_20261128_v2' --all --workers 4

# 依赖前面新生成的 thinking：最多 64 个任务并发，每个 worker 顺序处理一个完整任务。
.\thinking_simulation\run.ps1 --input '.\coserve_delivery_20261128_v2' --all --exclude-task-pattern 'hard100-9*' --limit 1000 --workers 64 --depend-on-previous-thinking
```

输入可以是含 tasks/ 的数据集根目录、tasks/、单题目录或该任务的一份 JSONL。处理单位始终是整个任务，单份文件也会选中同目录的所有轮次，并读取 task.json、conversation.json 和 agent_instructions.md。数据集目录须明确选择题号、通配符或 --all。--exclude-task-pattern 按任务目录名排除匹配项，可重复传入多个模式，并在 --limit 之前生效。--limit 限制任务数量，不截断任务中的轮次；缺失轮次时直接报错。

| 参数 | 用途 | 默认 |
| --- | --- | --- |
| `--input` | 数据集、单题目录或轨迹文件 | 必填 |
| `--format` | 输入格式：`claude` 或 `gemini`；格式不符时在调用 API 前报错 | `claude` |
| `--task` | 题号，可重复 | 无 |
| `--task-pattern` / `--all` | 题号通配符 / 全量选择 | 无 |
| `--exclude-task-pattern` | 排除匹配的任务目录名，可重复；先排除再限量 | 无 |
| `--limit` | 限制完整任务数量 | 全部匹配任务 |
| `--output` | 保存带编号的任务结果目录 | Claude 为 kimi-claude-thinking/，Gemini 为 kimi-gemini-thinking/ |
| `--workspace` | Claude Code 临时运行状态的父目录 | 程序目录 |
| `--env-file` | API 凭据文件 | connection.json 中的路径 |
| `--model` / `--base-url` | 生成模型 / Anthropic-compatible 端点 | 凭据文件中的配置 |
| `--claude` | Claude Code 可执行文件 | 项目内程序 |
| `--prompt` | 覆盖格式对应的生成提示词 | Claude 为 simulation_prompt.txt，Gemini 为 simulation_prompt_gemini.txt |
| `--workers` | 默认限制并发 blank 数；开启 thinking 依赖时限制并发任务数 | 2 |
| `--depend-on-previous-thinking` | 后续位置读取此前新生成的 thinking；一个 worker 顺序处理完整任务 | 关闭 |
| `--timeout` | 单次请求超时秒数 | 600 |
| `--max-output-tokens` | 输出上限，含模型思考开销 | 12000 |
| `--retries` | 失败后的额外重试次数 | 2 |
| `--dry-run` | 仅查看任务范围，不生成或保存结果 | 关闭 |

凭据读取支持 ANTHROPIC_AUTH_TOKEN、ANTHROPIC_API_KEY、COSERVE_API_KEY 或 KIMI_API_KEY。模型可读 COSERVE_MODEL 或 ANTHROPIC_MODEL，端点可读 ANTHROPIC_BASE_URL 或 COSERVE_BASE_URL，也可通过参数覆盖。程序不会修改全局 Claude Code 配置，也不执行原轨迹里的 CAD 命令。

## Gemini 脱敏与补齐

在交付包外层目录执行以下命令。--format 选择数据的解析、切分和提示词，补齐仍使用当前配置的 Kimi 模型与 Claude Code agent。

```powershell
# 将 Gemini 原始 JSON 转成去除 reason 正文的逐行 JSONL；不调用生成 API。
.\thinking_simulation\mask_gemini.ps1 --input '.\coserve_delivery_20261128_v2\Gemini_tasks' --tokenizer tiktoken

# 重新生成已有的脱敏文件时，显式加 --overwrite。
.\thinking_simulation\mask_gemini.ps1 --input '.\coserve_delivery_20261128_v2\Gemini_tasks' --tokenizer tiktoken --overwrite

# 将原始 reason 填回同结构 JSONL，生成逐行对照版。
.\thinking_simulation\export_gemini_reference.ps1 --input '.\coserve_delivery_20261128_v2\Gemini_tasks'

# 预览 Gemini 补齐范围并检查数据格式。
.\thinking_simulation\run.ps1 --format gemini --input '.\coserve_delivery_20261128_v2\Gemini_tasks_without_reasoning' --all --dry-run

# Gemini 补齐：依赖前面新生成的思考，最多 64 个任务并发。
.\thinking_simulation\run.ps1 --format gemini --input '.\coserve_delivery_20261128_v2\Gemini_tasks_without_reasoning' --all --workers 4 --depend-on-previous-thinking

# Claude 模式保留原来的命令与数据组织。
.\thinking_simulation\run.ps1 --format claude --input '.\coserve_delivery_20261128_v2' --task hard100-998 --dry-run
```

脱敏默认输出到输入 Gemini_tasks 的同级 Gemini_tasks_without_reasoning/；可用 --output 指定其他独立目录。保留每题文件夹名称，每题只写 raw_trajectory_without_reasoning.jsonl。第 1 行是带格式版本的 gemini_task 任务头，其后每行是一个 gemini_step，保留原 step 编号、动作分组、content、tool_calls、tool_results、step_images 和 usage，仅清空 reasoning_content 并添加 reasoning_metadata。已有空 reason 保持为空，标记为未掩盖，不生成新的补齐位置。原始 raw_trajectory.json 和其他导出文件不修改、不复制。

真实 reason 对照版默认保存到同级 Gemini_tasks_with_reasoning/<task_id>/raw_trajectory_with_reasoning.jsonl。它以脱敏文件为模板，逐字填回原始 reasoning_content，保持行序、step、动作、观测及 token/字数统计对应；reasoning_metadata.masked 为 false，任务头 content_state 标为 original。export_gemini_reference.ps1 支持 --masked-input、--output、--task-pattern 和 --overwrite，并验证原文件哈希与脱敏版一致。对照版可按 task_id 和 step 与脱敏版、后续合成结果对齐比较。

reasoning_metadata 记录精确 original_characters、按空白划分的 original_words，以及可用时的 tokens、tokenizer 和 token_count_kind。项目内安装的 tiktoken:o200k_base 对被掩盖正文计数，属于参考分词器计数，不是 Gemini 原生计费或内部推理 token；原始 usage 中的零 thinking_tokens 保持原样，不用它替代正文计数。--tokenizer auto 默认优先使用分词器，不可用时明确报告并只记录字符和词数；--tokenizer tiktoken 要求分词器可用，否则报错；--tokenizer characters 可完全离线按字数处理。--encoding 可更换参考编码，默认 o200k_base。

Gemini 截图仍存放在原任务的 images/ 下，任务头的 asset_directory 记录本机原图目录，所以脱敏任务文件夹可以只保留一份 JSONL。迁移数据时需保留原图，并在新机器重新生成脱敏文件。补齐请求只加载此前步骤已经出现的图片；当前步骤及后续步骤的工具结果、图片、has_error 和 usage 不作为当前行动前的上下文。当前步骤的所有工具调用保留为同一个固定动作组。

--format gemini 只接受本脚本生成的脱敏结构，误选 Claude 轨迹、格式版本错误、正文未掩盖或 step 重复都会报错；原始 raw_trajectory.json 会提示先运行脱敏脚本。--format claude 同样会拒绝 Gemini 记录。检查发生在生成 API 调用之前。独立 blank 并发和 --depend-on-previous-thinking 两种调度均支持 Gemini；依赖模式按 step 的记录顺序承接已合成的 reason，整题完成后再保存。

Gemini 补齐默认保存为 kimi-gemini-thinking/<task_id>/<编号>/metadata.json 与同名 raw_trajectory_without_reasoning.jsonl。JSONL 中只填原来被掩盖的位置并添加合成来源，原始字数和参考 token 数保留；metadata.json 继续记录每个位置实际上下文和 Kimi 消耗的 token。Gemini 专用提示词为 simulation_prompt_gemini.txt，可用 --prompt 覆盖。

脱敏脚本还支持 --task（可重复）、--task-pattern、--limit 和单题目录或 raw_trajectory.json 输入。首次使用 tiktoken 时需要下载参考编码，缓存位于 thinking_simulation/runtime/tokenizer_cache/；库安装在 runtime/tokenizer_libs/。迁移时可安装到同一项目目录：

```powershell
python -m pip install --target '.\thinking_simulation\runtime\tokenizer_libs' --cache-dir '.\thinking_simulation\runtime\pip_cache' tiktoken
```

## 上下文与多次补齐

每个空 thinking 块单独请求一次。模型只收到该位置之前的需求、执行说明、资料、工具结果和助手发言，以及随后固定的助手动作；该动作之后的工具结果不进入请求。此前已读取的图像作为实际图像输入提供，不把 base64 当作正文，也不提供未来才读取的图片。

每个位置的 original_thinking 提供原模型、思考时长及此前 system/thinking_tokens 的最后一个累计 estimated_tokens，作为源记录元信息保留；这些数值不决定新正文篇幅。累计更新不相加，也不从前一步或 turn 末尾的总用量分摊。没有对应更新时保留为空。同一事件包含多个 thinking 块时，计数明确标为事件共享。estimated_tokens 是原运行界面的估计值，不是精确的逐块原文 token 数，跨模型分词也存在差异。

提示词要求充分展开与当前动作有关的工程约束、必要计算、实施选择、报错依据与验证条件，不按源文本的长短、句数或 token 倍数压缩内容。original_runtime_context 另提供原 Agent 的工具、技能和执行环境；generation_limits 记录响应的技术上限及原估计是否已超过该上限。这些输入随 visible_context 保存在元数据中。需要更大响应空间时，可提高 --max-output-tokens，并确认生成接口支持对应上限。

默认情况下，所有选中任务的所有 turn 共用一个 worker 池。--workers 64 表示全局最多同时处理 64 个 blank；当前任务或 turn 的 blank 不足时，空闲 worker 会领取其他 turn 和任务的位置。调度器按空闲容量读取和提交任务，完成一个位置就继续补入新位置。各位置独立使用原始轨迹上下文，此次运行中新生成的 thinking 不进入其他位置的请求。

加上 --depend-on-previous-thinking 后，一个 worker 负责一个完整任务，按 turn 编号、行号和块位置依次补写。每个位置生成成功后，其 thinking 只写入内存中的上下文；同一消息、同一 turn 和后续 turn 的请求都会带上当前位置之前已合成的 thinking。后续观测和后续 turn 不进入较早位置的上下文。此时 --workers 64 表示最多 64 个任务并发，完成一题的 worker 继续领取下一题。某个位置重试后仍失败时，该题后续位置停止生成，整题不保存，其他题继续处理。

日志中的 START thinking_0 标记独立模式的 blank 开始，START task_0 标记依赖模式的任务 worker 正在处理的位置，generated 标记生成完成。不同任务的日志可以交错；每个任务完成全部轮次后独立检查并保存，无需等待其他任务。metadata.json 的 depends_on_previous_thinking、context_policy 和 concurrency 记录依赖设置及 worker 用途；各位置的 visible_context 保存实际发送的上下文。修改代码后，新启动的进程使用新的调度方式。

原包有 167 道题、191 份轨迹和 1,418 个空 thinking 块。全量约需 1,418 次成功生成，失败重试另计；用 --dry-run 查看选中范围。

一个任务的各位置补写结果先留在内存中。所有轮次的所有目标 thinking 都成功补齐并通过检查后，才一次性保存该任务。任意位置失败时，该任务不保存结果或部分生成缓存，其他任务可以继续处理。

每次运行重新生成。成功结果保存在原任务目录名下的编号子目录，例如 hard100-998/1/、hard100-998/2/。编号从 1 开始，已有目录不会覆盖，失败不占用编号。

## 输出

```text
kimi-claude-thinking/
  cqm-20261122-081/
    1/
      metadata.json
      turn_01.stream.jsonl
      turn_02.stream.jsonl
    2/
      metadata.json
      turn_01.stream.jsonl
      turn_02.stream.jsonl
```

每个编号目录只包含 metadata.json 和原名的逐轮 JSONL。metadata.json 记录任务、生成模型、实际响应模型、Claude Code 版本、开始与结束时间、补写提示词、每个位置的输入上下文、生成统计和完整性检查。图片按内容哈希在同一份元信息中存一次，每个位置通过 image_inputs 引用，保留对应的实际多模态输入。

元数据的 token_usage 汇总此次 Kimi 补写的消耗；每个 turn 和 thinking_positions 也有对应汇总，attempt_usage 保留各次尝试的已返回统计。input_tokens 包含未缓存输入、缓存读取和缓存写入，output_tokens 保留返回的输出计数，thinking_tokens 单独展示且不重复加入总量。统计来源是 Claude Code 返回的 modelUsage，不使用字符数估算，也不混入原始 Fable 运行的 token。

重试中已返回的用量会累计。超时或中断没有完整统计时，complete 为 false，total_tokens 为 null；reported_total_tokens 仍记录已收到的累计值，attempts_without_complete_usage 标记缺少完整用量的尝试数。没有报告 thinking 细分时 thinking_tokens 为 null。

源文件哈希在执行前后比较；逐轮检查记录数和顺序一致、全部目标空块补齐、新文本有模拟标记、原签名移除、其他事件与文字保持一致。任务全部通过后先写完整临时目录，再整体重命名为最终编号目录。写文件失败会清理临时目录。失败信息显示在终端，任意任务失败时进程返回非零退出码。

## 安装与验证

迁移机器时，可指定新的凭据文件重新安装项目内运行程序：

```powershell
python .\thinking_simulation\bootstrap.py install --env-file '路径\.env' --version 2.1.332
python .\thinking_simulation\bootstrap.py probe --env-file '路径\.env'
python -m unittest discover -s .\thinking_simulation\tests -v
```

安装包从 npm 官方 registry 获取并验证 SHA-512。probe 只测试 Messages 接口；实际生成由 Claude Code 执行。

接口接入参考：[Kimi Claude Code 接入说明](https://www.kimi.com/code/docs/third-party-tools/claude-code.html)。命令参考：[Claude Code CLI](https://code.claude.com/docs/en/cli-reference)。
