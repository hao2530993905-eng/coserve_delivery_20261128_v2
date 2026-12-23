# Opus 5.5 数据的 GPT 思考模拟与扩写

适用输入是 `D:\迅雷下载\coserve_sft_dataset` 下的 ms-swift JSONL，或此前提取的单条 JSON。GPT 根据当前执行位置的历史、原思考摘要和固定动作模拟任务分析，补全空白或扩写摘要，只更新助手消息 `content` 中的 `<think>…</think>`。空工具调用消息会补上这个标签块。当前清洗版不添加 `reasoning_content`，旧版已有该字段时同步更新。正文采用任务执行者口吻，优先沿用原摘要或此前助手文本的语言；生成来源保存在元数据中。

## 提示词在哪里

所有提示词都在本目录：

| 文件 | 用途 |
| --- | --- |
| `simulation_prompt.txt` | 原 Claude stream 轨迹的提示词 |
| `simulation_prompt_gemini.txt` | 原 Gemini 脱敏轨迹的提示词 |
| `simulation_prompt_opus55.txt` | 本次新增，针对 Opus 摘要与 ms-swift 工具轨迹 |

Opus 提示词已独立重写，直接要求模拟 Agent 在当前执行时刻的任务分析：承接历史，扩写摘要省略的工程关系、必要计算、方案依据和验证条件，并衔接后面的固定动作。原摘要的长度不决定新正文篇幅，没有固定句数限制。摘要中的假设保持为假设，不将后续工具结果提前写入。

可直接编辑 `simulation_prompt_opus55.txt`；也可以用 `--prompt '另一份提示词.txt'`。提示词变更会自动使用另一组检查点。

## 配置 GPT 模型

编辑本目录的 **`opus55.env`**。默认已经创建占位配置，不会沿用旧 Kimi 凭据。主要填写：

```dotenv
OPENAI_API_KEY=你的密钥
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=你要调用的模型完整ID
```

`OPENAI_BASE_URL` 是 API 基地址，程序追加 `/chat/completions`。使用中转服务时填服务商提供的 OpenAI-compatible 基地址，一般包含 `/v1`；已经以 `/chat/completions` 结尾的完整地址也能使用。本入口使用 Chat Completions，不通过 Claude Code，也不读取 `connection.json` 的旧模型或旧端点。

可选配置：

| 配置项 | 默认 | 说明 |
| --- | --- | --- |
| `OPENAI_REASONING_EFFORT` | 空 | 留空不发送；需要时填你的模型支持的值 |
| `OPENAI_RESPONSE_FORMAT` | `json_object` | 如果服务不支持 JSON 模式可改 `text`，返回正文仍须满足提示词的 JSON 格式 |
| `OPENAI_TOKEN_LIMIT_FIELD` | `max_completion_tokens` | 仅显式指定输出上限时使用；中转服务要求旧参数时可改为 `max_tokens` |
| `OPENAI_EXTRA_BODY` | `{}` | 服务支持的额外参数，例如 `{"temperature":0.2}`；模型不支持时不要填 |
| `OPENAI_CA_BUNDLE` | 空 | 可选 PEM CA 证书文件；相对路径按 env 文件所在目录解析 |

模型和端点可以通过 `--model`、`--base-url` 覆盖；另有配置文件可用 `--env-file`。优先级为命令行 > 指定 env 文件 > 进程环境。密钥不写入输出元数据。配置文件保留在本地，不应打包进数据交付件。

HTTPS 默认使用系统可信 CA，并在已安装 `certifi` 时补充其 CA 证书库，保持证书和主机名校验开启。某些软件附带的 Python 没有默认 CA，出现 `CERTIFICATE_VERIFY_FAILED` 时，可用同一个 Python 安装 `certifi`，或设置 `OPENAI_CA_BUNDLE`。也兼容 `SSL_CERT_FILE` 和 `REQUESTS_CA_BUNDLE` 的证书路径。无需关闭 SSL 校验。

选用的模型与接口需要支持图像输入；包含截图的位置会发送实际图片。模型的上下文窗口需要容纳对应位置的完整历史。

接口参数和图像输入格式参考 [Chat Completions 官方文档](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) 与 [图像输入官方文档](https://developers.openai.com/api/docs/guides/images-vision)。程序默认不发送 `max_completion_tokens` 或 `max_tokens`，由接口的默认值和模型自身限制控制响应。只有显式指定 `--max-output-tokens N` 时才发送对应上限，`--max-output-tokens 0` 同样表示不设置。程序只把响应的可见 JSON 正文用作注释，不提取服务商的隐藏 reasoning 字段。

## 从单条开始

以下命令均在 `thinking_simulation` 目录执行，PowerShell 参数换行用反引号。也可使用 Python 3.12+ 执行 `run_opus55.py`，参数相同；核心实现只用 Python 标准库，不需要安装 OpenAI SDK。

```powershell
Set-Location 'D:\迅雷下载\coserve_delivery_20261128_v2\thinking_simulation'

# 1. 预览范围并检查图片是否存在；无需模型配置，不调用 API，也不写输出。
.\run_opus55.ps1 `
  --input 'D:\迅雷下载\coserve_sft_dataset\train2_opus55_clean_587_msswift.jsonl' `
  --task hard100-1059 --dry-run

# 2. 先看第一处已有摘要对应的完整请求上下文；只写预览文件，不调用 API。
.\run_opus55.ps1 `
  --input 'D:\迅雷下载\coserve_sft_dataset\train2_opus55_clean_587_msswift.jsonl' `
  --task hard100-1059 --target summaries --preview

# 3. 填好 opus55.env 后，只扩展这一题已有摘要的位置。
# 这题有 16 个非空摘要，所以首次运行需要 16 次成功生成，重试另计。
.\run_opus55.ps1 `
  --input 'D:\迅雷下载\coserve_sft_dataset\train2_opus55_clean_587_msswift.jsonl' `
  --task hard100-1059 --target summaries --workers 1

# 4. 再补这题的所有位置，包括原来没有摘要的助手消息。
# 这题有 16 处摘要和 7 处空白，共 23 个位置；target 改变后会使用另一组检查点。
.\run_opus55.ps1 `
  --input 'D:\迅雷下载\coserve_sft_dataset\train2_opus55_clean_587_msswift.jsonl' `
  --task hard100-1059 --target all --workers 1
```

如果要直接测试一条轨迹的全部 CoT 位置，执行第 4 条命令即可。将 `--task hard100-1059` 换成其他任务 ID，就能选择另一条。默认不设置输出 token 上限；可加 `--dry-run` 先检查选中范围。

已有的统一入口也可用：

```powershell
.\run.ps1 --format opus55 `
  --input 'D:\迅雷下载\coserve_sft_dataset\train2_opus55_clean_587_msswift.jsonl' `
  --task hard100-1059 --target summaries --dry-run
```

单条提取文件也可直接作为输入，省去题号选择：

```powershell
.\run_opus55.ps1 `
  --input 'D:\迅雷下载\coserve_sft_dataset\hard100-1059.json' `
  --target summaries --dry-run
```

## 全量和补写范围

```powershell
# 查看全部 Opus 轨迹及目标位置数。
.\run_opus55.ps1 `
  --input 'D:\迅雷下载\coserve_sft_dataset\train2_opus55_clean_587_msswift.jsonl' `
  --all --target all --dry-run

# 全量：默认每个任务内部按消息顺序补写；任务间最多 4 个并发。
.\run_opus55.ps1 `
  --input 'D:\迅雷下载\coserve_sft_dataset\train2_opus55_clean_587_msswift.jsonl' `
  --all --target all --workers 4 `
  --output 'D:\迅雷下载\opus55_gpt_thinking-v2'
```

`--target` 有三种取值：

| 值 | 处理范围 |
| --- | --- |
| `all`（默认） | 所有有动作或回复正文的助手消息，包括摘要与空白位置 |
| `summaries` | 仅处理已有非空摘要的消息；其余空白位置保留 |
| `missing` | 仅补没有摘要的位置；已有摘要原样保留 |

本机 `train2_opus55_clean_587_msswift.jsonl` 中有 **587 条 Opus 5.5 轨迹**，包含 **23,222 个摘要位置、18,465 个空白位置**，`all` 共 **41,687 个位置**。每个目标位置单独请求一次，缓存命中无需重发，重试会增加请求数。`--dry-run` 显示当前选择的准确范围。

来源识别优先使用图片路径 `images/train2_opus55/` 或显式模型字段。当前包还有 40 条无图片的 Opus 轨迹，使用全部工具调用 ID 为 `toolu_` 的规则识别；这是本交付包的回退规则，不能用于任意混合 Claude 版本的数据集。其他模型行会跳过。相同任务 ID 的不同物理行分别处理，以行号区分。

支持重复 `--task`、`--task-pattern 'hard100-10*'`、重复 `--exclude-task-pattern`、`--limit 3`。`--limit` 限制完整轨迹条数，不截断轨迹中的位置。建议为不同输入文件使用不同的 `--output` 目录。

## 停止采样与断点续跑

**前台运行时**，在启动采样的 PowerShell 窗口按一次 **Ctrl+C**。如果命令行没有返回，或任务在后台运行，打开另一个 PowerShell 窗口，按下面的步骤检查。当前脚本按整条轨迹分配线程，收到中断后可能等待正在处理的轨迹结束，期间仍可能发出新请求。

### 1. 查找采样进程

在新窗口执行以下代码。它只列出候选进程，不会停止任务。核对 `CommandLine` 中的项目路径、输入文件、任务范围和输出目录。使用 `run_opus55.ps1` 或 `run.ps1 --format opus55` 启动的任务都可以这样查找。

```powershell
function Get-CoServeOpusProcess {
    Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe' OR Name = 'python3.exe'" |
        Where-Object {
            $_.CommandLine -match '(?:^|[\\/\s"])run_opus55\.py(?=["\s]|$)' -or
            ($_.CommandLine -match '(?:^|[\\/\s"])run\.py(?=["\s]|$)' -and
             $_.CommandLine -match '--format(?:\s+|=)"?opus55"?(?:\s|$)')
        }
}
$opusJobs = @(Get-CoServeOpusProcess)
$opusJobs | Format-List ProcessId, CreationDate, CommandLine
```

如果列表中已没有目标任务，跳过第 2 步。不要按进程名批量停止 Python，也不要沿用上一次采样的进程号。

### 2. 需要立即停止时，按进程号终止并复查

在同一个 PowerShell 窗口执行下面的代码，输入刚才查到的目标 `ProcessId`。代码会再次核对进程创建时间和命令行。确认显示的是目标采样任务后，在提示中选择 `Y`。

```powershell
$opusId = [int](Read-Host '输入要停止的采样 ProcessId')
$selected = $opusJobs | Where-Object { $_.ProcessId -eq $opusId }
$current = Get-CoServeOpusProcess | Where-Object { $_.ProcessId -eq $opusId }
if ($selected -and $current -and $selected.CreationDate -eq $current.CreationDate -and
    $selected.CommandLine -eq $current.CommandLine) {
    $current | Format-List ProcessId, CommandLine
    Stop-Process -Id $opusId -Confirm -ErrorAction Stop
    Start-Sleep -Seconds 1
    Get-CoServeOpusProcess | Where-Object { $_.ProcessId -eq $opusId } |
        Format-List ProcessId, CommandLine
} else {
    Write-Host '目标已退出或进程信息已变化，未执行终止。请重新运行第 1 步。'
}
```


最后一次查询没有列出目标进程，表示该本地采样进程已退出。停止本地进程无法保证服务端取消已提交的请求。

### 3. 保留进度并续跑

已经写入输出目录的 `.checkpoints/` 和 `tasks/` 会保留。强制终止时，尚未写入检查点的位置可能需要重新请求。中断后合并文件和 `last_run.json` 可能仍是上一次的结果。

恢复时使用原来的启动命令，保持原输入、模型、提示词、生成配置和输出目录，省略 `--no-resume`。下面是本机 4 并发全量任务的续跑示例。它使用默认输出目录 `D:\迅雷下载\coserve_delivery_20261128_v2\opus55-gpt-thinking`。如果启动时指定了 `--output`，续跑时也要指定同一路径。

```powershell
Set-Location 'D:\迅雷下载\coserve_delivery_20261128_v2\thinking_simulation'
.\run_opus55.ps1 `
  --input 'D:\迅雷下载\coserve_sft_dataset\train2_opus55_clean_587_msswift.jsonl' `
  --all --target all --workers 4
```

## 图片、上下文和续跑

`images/` 未解压时，程序可直接读取输入文件旁边的 **`images.tar`**，不需要先解压 4 GB 图片。也支持 `--images-root '含images子目录的包目录'` 和 `--images-tar '归档完整路径'`。移动单条 JSON 到其他目录后，应显式指定原数据包的 `--images-root`。

每次请求只附上当前助手消息之前实际出现的图片；当前动作产生的截图、后续消息和工具结果不会发送。所有历史消息完整保留，不自动截断。`--max-context-characters N` 可设置字符数硬上限，超过即停止该任务；这只是字符保护，不是模型 token 计数，仍需选择能够容纳实际上下文的模型。

默认后续位置读取此前新生成的说明；每个 worker 顺序处理一个完整轨迹，`--workers` 控制任务并发。用 `--independent-thinking` 可让每个位置始终基于原始历史。原有 `--depend-on-previous-thinking` 参数也支持，本入口默认已开启。

每成功补写一个位置就保存检查点。中断后用**同一条命令**重跑，输入行、提示词、模型、端点、生成设置、依赖模式及实际上下文和图像哈希一致时复用。失败任务保留此前成功位置的检查点，完整训练行只在全部目标位置成功且校验通过后发布。模型、提示词或目标范围变更会重新生成；`--no-resume` 强制另建一次生成结果。

常用生成参数：`--timeout 600`、`--retries 2`。默认不设置输出 token 上限，也不发送 temperature 或 reasoning_effort。需要主动设置上限时才使用 `--max-output-tokens N`。HTTP 429、服务端错误和连接错误可重试；鉴权、请求参数错误及输出截断会报错，调整配置后再续跑。接口自身的输出与上下文限制仍然适用。

## 输出是什么

默认输出到 `D:\迅雷下载\coserve_delivery_20261128_v2\opus55-gpt-thinking`：

```text
opus55-gpt-thinking/
  opus55_with_thinking.jsonl
  last_run.json
  previews/
    hard100-1059_row_000052.json
  tasks/
    hard100-1059_row_000052/
      <内容哈希>/
        sample.jsonl
        metadata.json
  .checkpoints/
    <任务行>/<配置哈希>/message_<索引>.json
```

- `opus55_with_thinking.jsonl`：**本次命令选择的全部 Opus 行**，保留输入顺序和 ms-swift 的 `id/messages/tools/images` 结构。再次成功执行会用本次选择更新该合并文件；不是自动追加所有历史运行。任一选中任务失败时不更新合并文件，`last_run.json` 会记录失败。
- 输入单条 `.json` 时，输出目录还会生成 `opus55_with_thinking.json`，保留两空格缩进的单对象格式。
- `sample.jsonl`：单条完整的训练数据。清洗版只修改选中的助手消息的 `<think>` 块。所有动作正文、工具调用参数、工具返回、图片路径和非目标消息都经过一致性校验。
- `metadata.json`：原始摘要、合成来源标记、请求模型与响应模型、上下文和图像哈希、校验结果及 API 返回的用量。原始摘要保存在这里，原数据文件也保持原样。生成来源放在旁文件中，避免向标准训练行加入额外字段。
- `.checkpoints`：可恢复的逐位置结果，可能包含未完成任务；不能作为完整训练数据使用。
- `previews`：`--preview` 生成的格式化请求，便于查看提示词和输入边界，不包含密钥。

训练行的 `images` 保留原来的相对路径，因此**训练前需要将新的合并 JSONL 复制到原数据包目录下，以新文件名保存，并确保 `images/` 已解压供训练器读取**，或按训练器规则设置图片根目录。补写程序直接读 tar 的能力不代表训练器也支持 tar。不要覆盖源 JSONL。

## 本地验证

```powershell
python -X utf8 -m unittest discover -s tests -v
```

测试覆盖上下文与图片边界、清洗版单字段与旧版双字段写回、动作原文保持、无图轨迹识别、归档图像读取、GPT 请求参数、续跑、失败隔离及源文件变化保护。HTTP 请求测试只连接本机模拟服务，不使用真实 API 密钥。

2026-12-12 本机验证：59 项测试通过；全量预检识别 587 条 Opus 轨迹、41,687 个位置及 5,007 张所需图片。全部 587 条轨迹都进行了内存中的占位替换与回读一致性校验，未写入源数据，也未发起真实 GPT 请求。
