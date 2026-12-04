# dashboard_data.json 数据字典（schema 1.0.0）

所有时间以 **epoch 毫秒**（UTC+8 会话时区）表示，同时保留可读字符串。Token 单位：token；时间单位：秒 / 微秒（按字段）。

## 顶层结构

```jsonc
{
  "schema_version": "1.0.0",
  "generated_at": "2026-08-19 23:17:20",
  "meta": { ... },
  "operator": { ... },
  "performance": { ... },
  "task": { ... },                // 整任务 / 整对话唯一分析单元
  "report_links": { ... },        // 可选：报告链接（fracture 文件名列表 + dfx 文件名）
  "artifacts": [ { ... }, ... ],  // 可选：最终产物（custom 顶层 py/md 文件，运行时 fetch）
  "modules": { "enabled": ["overview","metrics",...], "preset": "full" }  // 可选：启用模块
}
```

> **模块**：`modules.enabled` 控制页面显示哪些章节；旧数据无该键时按全部启用处理。
>
> **体积约束**：JSON 不内嵌任何 markdown / 产物文件内容。报告 md 与产物文件均外置于
> `reports/` 与 `custom/`，由页面运行时 `fetch`。因此 **不得出现 `report_contents` 键**，
> **artifacts 不含 `content` 字段**（页面按 `rel_path` 动态加载）。

## meta

| 字段 | 类型 | 说明 |
|------|------|------|
| op_name | string | 算子名 |
| case_id | string | 用例 id |
| level | string | 层级（pto_case / kernelbench / ...） |
| overall_status / pypto_status / verifier_status | string | 总体 / pypto / 验证 状态（原始字段，保持向后兼容） |
| session_status | string | **会话状态**：只表示开发会话是否跑完（如 `completed`），不代表评测结论 |
| eval_status | string | **评测结论（三态）**：`passed` / `failed` / `untested`。只有明确失败才是 `failed`；仅有会话记录（DB 导入 `--minimal-result`）为 `untested`，首页显示「未评测」而不是 FAIL |
| conversation_available | boolean | 会话提取结果（`dfx/dfx_data.json`）是否可用；为 `false` 时页面顶部出现「数据缺口 / 未提供」横幅，依赖会话的章节标为未提供，其余章节照常渲染 |
| warnings | string[] | 生成期的数据告警（如官方报告含多个算子无法唯一匹配、逐轮报告不足 3 轮、缺会话提取结果），页面在缺口横幅中逐条展示 |
| started_at / finished_at | string | 起止时间 |
| pypto_duration_sec / verifier_duration_sec | number | pypto / verifier 端到端秒数 |
| pypto_duration_human / verifier_duration_human | string | 人类可读时长（如 "5h14m31s"） |

## operator

| 字段 | 类型 | 说明 |
|------|------|------|
| name | string | 算子名 |
| case_id | string | case id |
| model | string | 开发使用的大模型（如 deepseek-v4-flash，来自断裂点报告环境信息） |
| description | string | 任务描述（report_body 第 1 章） |
| formula | string | 计算公式（task_desc.py FORMULA） |
| dynamic_axes | string[] | 动态轴 |
| model_params | object | 模型参数 {name: value} |
| inputs | object[] | {name, shape[], dtype} |
| deliverables | string[] | 最终产物文件名 |
| verification | object | correctness / performance / perf_gen_us / perf_base_us / perf_target_ratio / cheat_multi_kernel |
| env | object | cann / server / python / os / pypto_commit |
| totals | object | sessions / wall_sec / active_sec / wall_human / tokens — 整任务（全部 agent）合计耗时与 token |

## performance

| 字段 | 类型 | 说明 |
|------|------|------|
| target_us | number | 性能目标（us） |
| target_platform | string | 目标平台 |
| baseline_us | number | 入口基线（官方 P0） |
| final_us_min / final_us_max | number | 最终交付区间 |
| final_desc | string | 交付描述 |
| improvement_pct | number | 提升百分比 |
| speedup_x | number | 倍率 |
| target_met | boolean | 目标是否达成 |
| precision | string | 精度说明 |
| verifier | object | gen_us / base_us / ratio / result |
| trend | object[] | 主指标趋势点（向后兼容）：`{label, value, value_us?, note, raw, idx, end_raw, anchor_ms, anchor_rel_min}`；非耗时指标 `value` 为原值 |
| trends | object[] | 多指标趋势序列：`{key, label, unit, points[], primary, synthetic}`；`key` = `latency/score/speedup/hap`，`unit` = `us/分/x/""`；`points[]` 同 `trend` 点结构；`synthetic=true` 表示由 4.1 基线/交付合成（仅单 case；多 case 无官方逐轮报告时由 `prune_multi_case_synthetic_latency` 移除）。当存在 ≥3 份 `*final_eval*.json` 时，`latency/score/speedup` 由官方逐轮报告（`cases[].elapsed_us` / `overall_score` / `avg_speedup`）生成并优先于 4.2 文本与合成点，`synthetic=false`、`points[].anchor_ms` 取报告 `timestamp`（UTC） |
| trend_metric / trend_label / trend_unit | string | 主指标 key / 展示名 / 单位（如 `score/官方总分/分`） |
| trend_synthetic | boolean | 主指标是否为合成趋势 |
| cases | object[] | **逐 case 性能**（多 case 算子没有单一目标）：`{case_id, name, shape, dtype, base_us, cand_us, t_hw_us, speedup, hap, measured, target_met, accuracy_passed, status, perf_collection_failed}`；`measured=false` 表示缺 baseline 或交付耗时（页面显示「未测得」，不计入未达）；`accuracy_passed` 为**三态** `true/false/null`（`null`=未评测） |
| case_summary | object | `{total, met, not_met, unmeasured, avg_speedup, median_speedup, aggregate_speedup, mean_hap, baseline_sum, cand_sum, paired, unpaired, coverage, accuracy_passed, accuracy_failed, accuracy_untested}`；`aggregate_speedup = ΣT_base / ΣT_cand`，**分子分母只取 baseline 与交付都测得的同一组 case**（`paired`），`coverage` 形如 `1/2`，无配对时为 `null` |
| case_count / case_count_source | number / string | 该算子的 case 数与来源（`official_report` / `cases.csv` / `accuracy` / `report_body`）；用于判断是否多 case，从而决定是否允许合成两点耗时趋势 |
| target | object | `{specified, kind, ratio, value_us, desc, source}`；相对目标 `≥N×` 的 `value_us = baseline_us / N`（**不是乘**），首页与详情页共用这一个值 |
| adopted_optims | object[] | {idx, phase, item, detail, gain}；`source` 由 attach_opt_sources 注入：`{category, recorded_source, rounds[], brief, caveat, kb_links[], kb_shared[], record_docs[]}`；`kb_links[]` 为该轮专属卡片，`kb_shared[]` 为算子实现整体卡片（非该轮专属，含 `status`），`record_docs[]` 为轮次记录 md（`path` 形如 `reports/optimization/<op>/<原相对路径>`，**按算子分目录**，
同名文件不会互相覆盖，是否重写按内容 hash 判断）；`kb_links[]` / `kb_shared[]` 元素含
`label/kind/title/excerpt/path/online_url`，其中 `online_url` 已剥离远端地址中的 `user:token@` 凭据与 query/fragment |
| failed_optims | object[] | {idx, phase, item, reason} |
| bottlenecks | string[] | 瓶颈列表 |

## task（整任务 / 整对话，页面消费的唯一分析单元）

一次 benchmark 运行（含全部重试/子 agent 会话）合并成一个 `task`，页面不再有 attempt 概念。

| 字段 | 类型 | 说明 |
|------|------|------|
| id | string | 固定 `"全任务"` |
| sessions | number | agent 会话数（根 + 子 agent） |
| wall_sec / active_sec | number | 全任务墙钟 / 活跃 |
| tokens | object | 全部 agent 的 token 五项合计 |
| stages[] / stages_total | object[] / object | 按 stage 名聚合与合计 |
| nodes[] | object[] | 全部 session 节点 |
| agents[] | object[] | **Agent 泳道数据**：每个 agent 一条 `{id,title,agent,type,is_subagent,parent_id,stage,start_ms,end_ms,created_at_ms,latency_ms,agent_session_id,span:{start,end},active_intervals:[{start,end}],max_single_call_tokens,status,tokens,tool_calls,tool_errors,llm_calls,skill_loads,model,first_prompt}`；`active_intervals` 为逐 turn 原始区间（页面按休眠阈值重聚类） |
| turns[] | object[] | 根会话**逐 message** turn（user / assistant，Context / 阶段拆分使用） |
| agent_turns | object | `{subagent_session_id: turns[]}`，Turns 页内联子 agent 泳道用（逐 message） |
| bridges[] | object[] | 分派桥 `{bridge_id,dispatch_turn_id,dispatch_tool_call_id,dispatch_content,subagent_session_id,subagent_type,subagent_name,response_turn_id,status,subagent_tokens,subagent_turn_count,subagent_latency_ms}` |
| exec_records[] | object[] | 全部事件（工具/推理/文本） |
| context_series[] | object[] | 根会话 Context 曲线点 |
| fracture_points[] | object[] | 断裂点（含归属 agent：`agent` / `agent_id` / `agent_kind` / `agent_role` / `agent_source`） |
| fracture_by_agent[] | object[] | 按归属 agent 聚合的断裂点统计（total/fatal/high/mid） |
| fracture_by_category[] | object[] | 按三类分档聚合：`{category, total, issue_ready}`，category ∈ 缺陷/缺失/偶发/未分档 |
| fracture_by_domain[] | object[] | 按断裂点域聚合：`{domain, total, defect, gap, anomaly}`，domain ∈ 框架/工作流/其他（固定 3 项） |
| tool_calls / events_total / record_reasoning / record_text | object / number | 合计 |
| session_stats | object | 会话指标合计（user_turns/assistant_turns/compactions/parts） |

## task 子结构

### stages[]

| 字段 | 类型 | 说明 |
|------|------|------|
| stage | string | 阶段名（Stage 1 规格规划 ...） |
| session_count | number | 包含 session 数 |
| wall_sec / active_sec | number | 聚合耗时 |
| tokens | object | 聚合 token |
| agents | string[] | 涉及的 agent 名 |

### nodes[]

| 字段 | 类型 | 说明 |
|------|------|------|
| order | number | 顺序 |
| id / title | string | session id / 标题 |
| stage | string | 阶段名 |
| agent | string | 主要 agent |
| msg_count | number | 消息数 |
| wall_sec / active_sec | number | 耗时 |
| tokens | object | token |
| start_ms / end_ms | number | 节点时间窗（由 messages + exec_records 推导） |
| start_time / end_time | string | 可读时间 |

### exec_records[]（事件级，泳道图数据）

**全部具备具体耗时/时间戳的事件全量保留**（工具调用 + 推理/思考 + 有耗时的文本输出），执行轨迹不留空档。

| 字段 | 类型 | 说明 |
|------|------|------|
| agent | string | 执行 agent（泳道） |
| tool | string | 工具名（bash/read/edit/write/skill/task/grep/glob/...）；推理/思考事件为 `reasoning`、文本输出为 `text` |
| kind | string | 事件类型：`tool`（工具调用）/ `reasoning`（模型推理/思考）/ `text`（有耗时的文本输出） |
| category | string | 操作类别（执行命令/读取文件/推理/思考/...）→ 颜色 |
| status | string | completed / error |
| start_ms / end_ms | number | 毫秒时间（epoch ms） |
| duration_sec | number | 耗时（秒） |
| desc | string | 完整说明（不裁剪；推理/思考为模型思考文本） |
| session_id / session_order | string / number | 归属 session |

### fracture_points[]

| 字段 | 类型 | 说明 |
|------|------|------|
| id | string | FP-01 ... |
| type | string | 断裂点类型（C5-意外中断 / A1-API 不存在 / ...） |
| priority | string | 致命 / 高 / 中 |
| root_cause | string | 根因归属（框架 / 文档 / 两者 / ...） |
| stage | string | 对应阶段 |
| time | string | 发生时间（可读） |
| time_ms | number | 发生时间 epoch ms（时间轴定位） |
| issue_type | string | Bug Report / Documentation / Feature Request |
| title | string | 建议 Issue 标题 |
| entity | string | 实体（pypto.cond / Session / 文件路径...） |
| workaround | string | 解决/绕过耗时 |
| confidence | string | 置信度 |
| agg_class | string | Type-1 / Type-2 |
| summary | string | 摘要（问题描述正文） |
| title | string | **现象式标题**（来自报告 `标题`；旧报告的 `建议 Issue 标题` 会自动剥掉 `[Bug-Report|...]:` 前缀） |
| domain | string | **断裂点域（主维度，本工具的目标）**：`框架`（PyPTO-Pro 框架/文档/样例声明支持但实际不符）/ `工作流`（pypto-gym agent 工作流缺指导导致出错）/ `其他`（benchmark/平台/环境）；未标注时页面按 `其他` 展示 |
| category | string | **三类分档（次维度，处置方式）**：`缺陷`（违反声明、可稳定复现）/ `缺失`（缺指导，提通用需求）/ `偶发`（不可复现，不提单）；取值受域约束（框架只能是缺陷） |
| evidence_chain[] | object[] | 五段证据链 `[{step, text}]`，step ∈ 触发 / 根因行为 / 行为片段 / 验证 / 产物（顺序保留，缺失段为空串） |
| minimal_repro | string | 最小复现（缺陷类必填，框架断裂点强制；未取得时写明卡点） |
| issue_advice | string | 报告给出的 Issue 处置原文（可提单 / 通用需求 / 不提单） |
| issue_state | string | **Issue 门禁三态**：`待观察`（偶发 /“暂不可提单”/ 只有普通参考链接 / 缺失类需求文案）/ `可提单`（**仅缺陷类且有最小复现**）/ `已提单`（正式 tracker 链接）；另有 `不提单`、`未提供`。缺失类的 Requirement 文案保留在 `issue_advice` 与 `issue_kind`，但不给正式提单资格（issue #328） |
| issue_ready | boolean | 向后兼容字段：`issue_state ∈ {可提单, 已提单}` 时为 true |
| attempt | string\|null | 该点来自哪次 attempt 的报告；**整对话单份报告为 `null`**（任务级合并，不复制给每个 attempt，避免 `subagent_NN` 被误绑到首个 attempt） |
| issue_link | string | **仅**「已提单」且为正式 tracker 链接（`/issues/N`、`/merge_requests/N`、`/pulls/N`…）时非空，页面渲染为「Issue 链接」 |
| reference_link | string | 普通参考链接（文档/看板/PR 等），页面渲染为「资料链接」，**不会**被当成可提单 Issue |
| issue_kind | string | `Bug Report` / `Requirement` / `Documentation`（正文显式写明时优先于报告表格声明） |
| agent | string | **归属 agent** 原始标签（`主 agent` / `subagent_17（optimizer）`；未标注时为空） |
| agent_id | string | 归属 agent 的**会话 id**（`ses_...`），供泳道槽位定位与列表分组；报告声明 `subagent_NN` 时**在该报告所属 attempt 内**按 `order` 映射（DFX 提取器每个 attempt 从头编号，跨 attempt 不做全局映射），未标注时为 `unassigned`，重名无法唯一命中时保留原标签并标 `待确认` |
| agent_kind | string | `main` / `subagent` / `unknown`（决定时间轴颜色：红=主、紫=子） |
| agent_role | string | 角色（`coder` / `optimizer` / `planner` / `tool` / `verifier` / `主 agent`） |
| agent_source | string | 归属来源：`report`（报告显式声明，**优先且不被覆盖**）/ `time_window`（报告未声明时按发生时间落入的会话窗口兜底）/ `none` |
| agent_confidence | string | 归属可信度标注：`会话 ID`（报告给了真实 session id）/ `编号唯一`（attempt 内 `subagent_NN` 唯一命中）/ `主 agent` / `时间窗推断` / **`待确认`**（编号跨 attempt 重名，列出候选会话）/ **`未匹配`**（编号在会话里找不到对应 agent）；后两者卡片显示「（待确认）/（未匹配）」 |
| agent_candidates | string[] | `agent_confidence="待确认"` 时列出的候选会话 id，供人工确认 |
| report_file | string | 所属断裂点报告文件名（整对话单份如 `pto_case_{op}_fracture.md`；兼容旧 `*_attempt_01.md`，md 查看器定位章节用） |

**归属语义**：分析单元是整个对话（主 agent + 全部子 agent），不按 attempt 切分；每条断裂点归属责任执行方——
调度类（`task` 派发/返回空、子 agent 静默中断、用户介入恢复、主 agent 亲自执行）归**主 agent**，
其余归首个信号所在的子 agent。判定规则见 `../../pypto-fracture-point-detector/references/agent-attribution.md`。
**报告声明优先**：`agent_source="report"` 的断裂点不会被时间窗机械归属覆盖（调度类断裂点常发生在
子 agent 的时间窗内，但责任在主 agent）；仅当报告未声明归属时才用 `time_window` 兜底。

### fracture_by_agent[]（`task` 内，按归属聚合）

| 字段 | 类型 | 说明 |
|------|------|------|
| agent_id | string | 归属 agent 的会话 id（`ses_...`；未标注为 `unassigned`） |
| agent / agent_role | string | 展示标签（`主 agent` / `subagent_17（optimizer）`）与角色 |
| agent_kind | string | `main` / `subagent` / `unknown` |
| total / fatal / high / mid | number | 该归属下的断裂点总数与优先级分布 |

排序：主 agent 在前，其后按 `agent_id` 升序。首页 `operators[].fracture_points.{main,subagent}` 由该聚合汇总。

## report_links / artifacts（可选顶层键）

| 字段 | 类型 | 说明 |
|------|------|------|
| report_links.fracture | string[] | 断裂点报告文件名列表（`reports/fracture-points/` 下）。来源与解析用的是**同一份清单** `find_fracture_reports()`：`<op>/fracture-points/` 与 `<report_root>/fracture-points/` 两种布局都能发现，按算子名整词匹配（`RmsNorm` 不会命中 `RmsNormFwd`），聚合文件（`benchmark_*` / `README*`）排除 |
| report_links.fracture_sources | string[] | 上述报告的源路径（**相对 op_dir**，机器无关），与 `fracture` 同源同序；阶段 8 直接按它复制，`generate_index_page.py --strict-links` 按 `fracture` 校验工程内文件是否齐全 |
| report_links.dfx | string | DFX 报告文件名（`reports/dfx/` 下） |
| artifacts | object[] | 最终产物（custom 顶层 py/md）：`{name, rel_path, type}`，**不含 `content`**；`rel_path` 为工程相对路径（如 `custom/pto_case/{op}/impl.py`）；详情页"最终产物"点击后**运行时 fetch** 该文件（py 代码块 / md 渲染） |

页面点击报告链接 / 产物时，均以 `ROOT + path`（工程根相对）动态 `fetch` 原始文件，
在页内 modal 中以格式化 md / 代码块展示，并附"查看原文"跳转。

**弹窗内的相对链接以被展示 md 的目录为基准**（`mdBaseOf(rawHref)` → 共享渲染器的 `opts.base`）：
`reports/fracture-points/README.md` 里的 `./xxx.md` 指向 `reports/fracture-points/xxx.md`，
不是站点根；`#锚点` 仍在弹窗内跳转；站外 http/https/mailto 照常新开。

## accuracy（精度分析）

| 字段 | 类型 | 说明 |
|------|------|------|
| available | boolean | 是否有可核验的官方精度数据 |
| source | string | 官方评测 JSON 路径（相对 op_dir 或绝对） |
| checker | string | 校验器名（如 `relative_error`） |
| standard | string | 精度标准文本（含各 dtype 阈值） |
| summary | object | `{total, passed, failed, untested}`；`untested` = 官方报告未给出精度结论的 case 数，**不计入 failed** |
| cases[] | object[] | `{case_id, name, dtype, shape, status, passed, threshold, mere, mare, max_abs_diff, max_diff, mean_diff, mismatch_count, total_count, elapsed_us}`；`passed` 为**三态** `true/false/null`，由 `case_accuracy_verdict()` 统一裁决：case 级 `accuracy.passed` 优先 → 否则「任一输出 `passed=false` 即 FAIL、全部 true 才 PASS」→ 无记录为 `null`（未评测）。逐 case 性能表复用同一裁决 |

来源：`official_report/*.json`（result.json `source_operator_dir` / `official_report` 指向）+ `cases.csv` 的 shape/dtype。无数据时 `available=false`，页面显示"未提供"，不臆造。`cases[]` 按 case 编号升序，页面表格默认折叠。

**多算子报告**：官方报告的 `operators[]` 可能含多个具名算子，精度 / 逐 case 性能 / 逐轮趋势三处都通过
`select_operator_entry()` 按 `operator` / `rel_path`（含末段，`level4/lstm` 可匹配 `lstm`）定位当前算子；
只有一项时直接采用，多项且无法唯一匹配时**不采用任何一项**并写入 `meta.warnings[]`（页面显示告警），
绝不默认取 `operators[0]`。相对路径按**算子目录**解析，因此从任何工作目录运行结果一致。

## phase_split（功能实现 vs 性能优化）

| 字段 | 类型 | 说明 |
|------|------|------|
| available | boolean | 是否识别到分界点 |
| impl_phase_end / impl_phase_end_ms | string / number | 分界时刻：**首个官方评测结果载荷在主/子会话中实际返回的时间**（`state.time.end` → message `completed`）。判定要求同时出现 `overall_score` 与 `operators/cases/elapsed_us/avg_speedup` 等测量字段，提示词或工具输入里提到字段名不算；可用 result.json `impl_phase_end` 显式覆盖 |
| rule | string | 拆分规则说明 |
| impl / perf | object | `{wall_sec, active_sec, tokens:{total,input,output,reasoning,cache_read,cache_write}}` |
| per_attempt | object | `{attempt_xx: {impl, perf}}` |

`impl.tokens.total + perf.tokens.total` 等于全部 attempt token 合计。

## turns / context_series（Turns / Context 视图）

`task.turns[]`（根会话逐 message turn，含 `role` / `turn_id` / `tool_calls`）：

| 字段 | 类型 | 说明 |
|------|------|------|
| idx | number | turn 序号（从 1 起） |
| start_ms / end_ms | number | 用户消息创建 → 本 turn 最后一条 assistant 完成 |
| duration_sec | number | 本 turn 时长（秒）；即 latency |
| user_text / assistant_text / reasoning_text | string | 截断文本（4000 字符） |
| tokens | object | `total/input/output/reasoning/cache_read/cache_write` + `total_source`。**total 缺失时按仓内口径汇总**
`input + output + reasoning + cache_read + cache_write`（见 `../../pypto-op-monitor/references/log-schema.md` §3.2），
`total_source` ∈ `provided`（来源显式给出）/ `derived`（按分项汇总）/ `none`（全为空）；
`token_key()` 是唯一实现，Turns / 算子概要 / 首页 / 阶段拆分都复用它，不会再出现"有分项却显示 0"。 |
| context_input | number | 本 turn 上下文大小（input+cache_read+cache_write 最大值） |
| context_cum | number | 截至本 turn 的累计上下文 |
| context_estimated | boolean | 本 turn 无 LLM 调用（仅用户消息）时上下文沿用上一 turn，标记为估算 |
| context_window_limit / context_window_pct | number/null | 上下文窗口上限与占比（**未配置上限时为 null，不臆造**） |
| input_messages_count | number | 本 turn 内消息数（user+assistant） |
| tool_calls[] | object[] | `{id, name, state, start_ms, duration_ms, args, result, error, is_error}`（args/result 截断 2000 字符） |
| tool_count / tools_top | number / object[] | 工具调用数与 TOP 列表 |
| skill_events[] | object[] | `{name, event_type, success}`（`skill` 工具调用） |
| errors[] | object[] | `{tool, message}`（工具调用失败） |
| error_count | number | 错误数 |
| subagent | object/null | `{type, name, session_id}`（`task` 工具调用） |
| agent / agents / model | string / string[] / string | 主 agent、参与的 agent、模型 |
| compaction / compaction_auto | number / boolean | 压缩次数 / 是否 auto |

`task.context_series[]`：`{idx, start_ms, context_input, compaction, estimated, input, cache_read, output, reasoning}`，供 Context 曲线消费。**无 LLM 调用的 turn 沿用上一 turn 的 `context_input`（`estimated=true`），曲线不归零**；仅压缩会造成真实的上下文下降。
`task.exec_records[].turn_idx`：事件归属的 turn 序号（可选）。

## session_stats（会话指标）

| 字段 | 类型 | 说明 |
|------|------|------|
| total | object | `{user_turns, assistant_turns, compactions, parts}` |
| per_attempt | object | 每 attempt 同上四项 |

来源：`pypto_sessions/attempt_*/root_full.json`（role 计数；`parts[].type=="compaction"` 计压缩次数）。

## performance 新增字段

| 字段 | 类型 | 说明 |
|------|------|------|
| target_source | string/null | 目标性能来源（`prompt` / `result.json` / `task_desc`）；**为 null 时页面不绘制目标线、不显示目标结论** |
| target | object | `{specified, kind("relative"|"absolute"|null), ratio, value_us, desc, source}`；`specified=false` 表示任务未指定目标 |
| target_us | number/null | 目标耗时（`target.specified=false` 时为 null） |
| final_us_avg | number/null | 交付平均值（4.4 之外 min/max 合并） |

## index_data.json（generate_index_page.py）

```jsonc
{
  "schema_version": "1.0.0",
  "generated_at": "...",
  "summary": { "total", "passed", "failed", "total_pypto_human", "total_tokens", "total_sessions", "total_fracture_points", "total_fracture_type1", ... },
  "operators": [ { op_name, case_id, formula, statuses, durations, tokens, fracture_points, perf, links.page } ],
  "global_links": [ { label, url } ]   // 不含 content；页面点击时动态 fetch 报告 md
}
```
