# 自适应流水线（DB / 报告 / 已有产物）

目标：**无论输入是 opencode DB、benchmark report 目录，还是已有部分产物的 op_dir，最终都产出一份完整看板**；
已有报告直接复用，缺什么补什么，能用并行 subagent 的一律并行。

## 1. 先探测（脚本）

```bash
python3 scripts/plan_pipeline.py --input <db|report_root|op_dir> \
    [--op <OpName>] [--out <project_root>] [--session-id latest] \
    [--source-root <算子源码根>] [--modules fast|conversation|full|列表] \
    [--prompt "中文/英文模糊词"] [--json]
```

输出：
- `mode`：`db` / `report`
- `op_dirs` / `op_name` / `inventories`（result、cases、official_report、task_desc、root_full、dfx_data、dfx_report_body、dfx_report、fracture、ledger、custom）
- `steps[]`：`script`（可直接执行）/ `subagent`（并行派发）/ `manual`（需要用户提供）
- `missing[]`、`notes[]`

## 2. 模块选择

`--modules` 控制只生成哪些部分（默认 `full`）：

| 模块 | 内容 | 依赖 | 成本 |
|---|---|---|---|
| `overview` | 概要/报告链接（始终） | result/task_desc | 秒 |
| `metrics` | 性能+精度 | official/cases | 秒 |
| `conversation` | 耗时/Token/阶段/Agent 泳道/Turns/Context | root_full+extract_dfx | 秒~分钟 |
| `fracture` | 断裂点 | fracture-points | subagent |
| `dfx` | DFX 报告 | dfx/summary+body | subagent |
| `optimization` | 优化表/来源/KB | 台账+4.4/4.5 | subagent |

预设：
- **基础 `fast` = overview+metrics**（概要 + 性能/精度；秒级，不跑 extract、不派 subagent）
- **四个可加项**：`conversation`（+一次 root_full/DFX 提取）、`fracture`、`dfx`、`optimization`（各一个 subagent）
- `conversation` 预设 = fast+conversation；`full` = 全部
- 任何加项都自动包含基础 fast

依赖自动补齐（fracture/dfx→conversation，optimization→metrics）；未启用步骤不会出现在 plan 里。

中文模糊词可用 `--prompt` 自动检索：
`对话/会话/泳道`→conversation，`性能/精度/分析`→metrics（基础），`断裂点`→fracture，
`dfx/报告`→dfx，`优化/优化项`→optimization，`快速/基础`→fast，`全量/完整`→full；
加项自动带基础 fast。
例：`--prompt "分析 对话 断裂点 dfx 优化项"`。

## 3. 决策表

| 输入/现状 | 动作 |
|---|---|
| report 目录且 result/official/cases/task_desc/root_full/fracture/ledger 全有 | 只跑 script：`assemble_dfx`（如缺）→ generate → attach → validate/pages |
| report 目录但缺部分报告 | 只对缺失项派 subagent；已有报告不重做 |
| 只有 opencode DB | `import_opencode_db.py` → `render_session_md.py`（detector 需要 md 转录）→ `extract_dfx.py` → **并行**派 4 类 subagent → assemble → generate |
| op_dir 无 `root_full.json` 但给了 DB | 先 `import_opencode_db.py --session-id <id|latest>`（`latest` = 最近一个有消息的 root，计划与导入共用 `resolve_root_session()`），再按上一条 |
| 多算子 | 每算子一组 subagent 并行；共享输出目录的 script 步骤串行 |

> 判定原则：**有就复用，缺才生成；生成不了的用“未提供”占位，不能失败。**

## 4. 并行 subagent 任务（同一算子内可同时跑）

| ID | 产出 | 依赖 |
|---|---|---|
| A `fracture_report` | `fracture-points/<op>_fracture.md` | root_full / DB / transcripts |
| B `dfx_report_body` | `dfx/report_body.md`（0/1/4 章），随后 assemble | `dfx/summary.txt`、result、task_desc、optimization、official |
| C `optimization_ledger` | `optimization/全部轮次摘要.csv` | transcripts / 轮次记录 / KB 使用记录 |
| D `benchmark_data` | `result.json`、`official_report/*.json`、`cases.csv`、`task_desc` | 会话中的官方评测输出 / 工作区产物 |

- A/B/C/D **同时启动**；不同算子的 A/B/C/D 也同时启动。
- 串行链：`import_db` → `extract_dfx` → **A/B/C/D** → `assemble_report` → `generate_dashboard_data` → `attach_opt_sources` → `validate` → pages/index。

## 5. 子代理提示词模板

### A. 断裂点报告（pypto-fracture-point-detector）

```text
加载 {SKILL_DIR}/../pypto-fracture-point-detector/SKILL.md 并严格遵循。
输入：<op_dir>/pypto_sessions/attempt_01/root_full.json（或 DB/transcripts）。
把主 agent + 全部子 agent 视为同一个对话，不按 attempt 拆分、不逐 attempt 出报告。
输出：<op_dir>/fracture-points/<op>_fracture.md。
每条断裂点必须含：标题（现象式）、断裂点域（框架/工作流/其他）、类别（缺陷/缺失/偶发）、
五段证据链（触发/根因行为/行为片段/验证/产物）、最小复现、Issue 建议、
归属 agent（主 agent / subagent_NN（角色））、优先级、置信度、聚合分类与依据。
优先修复列表表头：| 优先级 | 编号 | 标题 | 域 | 类别 | 类型 | 实体 | 对应阶段 | 解决/绕过耗时 | Issue | 置信度 | 归属 agent |
无断裂点也要出报告（总数 0），不要编造。
```

### B. DFX 报告正文（pypto-session-dfx-report）

```text
加载 {SKILL_DIR}/../pypto-session-dfx-report/SKILL.md 与 templates/report-body-template.md。
输入：<op_dir>/dfx/summary.txt、result.json、.skill_validate/*_task_desc.py、
optimization/rounds_summary.md（若有）、official_report/*.json。
只写 dfx/report_body.md 的 0/1/4 章；2/3/5/6 章由脚本渲染。
4.4 已采纳优化必须 7 列：| # | 阶段 | 优化项 | 修改内容 | 收益 | 开始时间 | 结束时间 |
4.5 已失败优化必须 6 列：| # | 阶段 | 尝试项 | 失败原因 | 开始时间 | 结束时间 |
数据行首列纯数字；阶段列带轮次号（如 结构（r001）），时间写绝对时间或 +N min。
写完运行：python3 {SKILL_DIR}/../pypto-session-dfx-report/scripts/assemble_report.py <op_dir>
```

### C. 优化台账（从会话/轮次记录提取）

```text
读 <op_dir>/pypto_sessions（或 DB）中的优化轮次、profiler 证据、设计文档、KB_USAGE/KB_SELECTION。
输出：<op_dir>/optimization/全部轮次摘要.csv
列：id,change,source,evidence,audited_effect_and_limits,kept_or_reverted,source_attribution_limit
- id 用 r001、r002…；change 写该轮代码改动；source 写来源（自研假设/诊断/API 参考/Skill 正文等）；
- source/evidence 尽量写 KB 卡名（如 patterns/cube-only.md）和轮次记录路径（如 source/optimization/PERF_ROUND_*.md），
  供 attach_opt_sources 生成 KB/轮次链接；
- 只从会话推断时在 source_attribution_limit 注明“由会话推断，未经作者台账确认”。
无法判断的轮次不要编造，留空并在返回里说明。
```

### D. benchmark 数据（从会话/工作区提取）

```text
在会话工具输出/工作区中查找官方评测 JSON（含 overall_score / baseline_perf_us / t_hw_us / perf_score）、
cases.csv、任务描述；复制到 <op_dir>/official_report/、<op_dir>/cases.csv、
<op_dir>/.skill_validate/<op>_task_desc.py，并写 <op_dir>/result.json：
op_name/case_id/level/overall_status/pypto_status/verifier_status/started_at/finished_at/
perf_task_start/perf_target_speedup=1.0/perf_target_source="prompt"/perf_target_desc/
official_report 路径/source_operator_dir/correctness/perf_message。
取不到性能/官方报告时，保留 minimal result（import_opencode_db.py --minimal-result），
在返回中列出缺口，不要编造数字。
```

## 6. 组装与兜底（保证“完整报告”）

1. `assemble_report.py`（B 产出正文后）
2. `generate_dashboard_data.py`（result 缺失也能跑；performance/accuracy 为空时页面显示“未提供”）
3. `attach_opt_sources.py`（台账存在才跑；`--source-root` 用于 KB/轮次记录）
4. `validate` → `generate_operator_page` → `generate_index_page`
5. 收敛 `reports/fracture-points/`、`reports/dfx/`、`kb/`、`reports/optimization/`
6. 在 `process-report.md` 记录：输入模式、复用了哪些产物、由哪些 subagent 生成、仍未取得的缺口

兜底规则：
- 无 `result.json` → `import_opencode_db.py --minimal-result` 或 D 生成；
- 无官方评测 → 性能/精度卡显示“未提供”，不阻塞；
- 无断裂点报告（A 也失败）→ 0 个断裂点，页面标注“未提供”；
- 无台账 → 跳过 attach，来源列显示 `-`，仍生成页面；
- 任何脚本/子代理失败 → 记录错误，继续能做的部分，最终仍产出可打开的看板。

## 7. 一键提示词（opencode run）

```bash
cd <pypto-gym 仓库根目录>
opencode run --model cannbot/DeepSeek-V4.1-Flash --auto --dir <pypto-gym 仓库根目录> "<prompt>"
```

```text
你是编排 agent。先运行：
python3 cannbot-skills/ops/pypto-dashboard-visualizer/scripts/plan_pipeline.py \
  --input <db|report_root|op_dir> [--op <op>] --out <project> [--source-root <src>]
按输出的 steps 执行：
- script 步骤按顺序执行；
- subagent 步骤全部并行派发（同一算子内 A/B/C/D 并行；多算子也并行）；
- 已有报告直接复用，不要重做；
- 缺数据按“未提供”兜底，最终必须生成完整看板（首页 + 算子页 + reports/kb）。
完成后启动 HTTP（端口由我指定），返回：输出路径、各 subagent 产出、数据缺口、计数
（cases/agents/fracture/KB）。
```
