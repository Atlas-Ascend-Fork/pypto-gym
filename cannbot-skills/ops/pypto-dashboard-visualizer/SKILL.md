---
name: pypto-dashboard-visualizer
description: >
  PyPTO benchmark 报告 + 可视化看板端到端流水线。将一次 benchmark 的算子日志批量生成
  断裂点报告与 DFX 报告，并产出"综合首页 + 共享算子详情页"的可移植静态站点（数据/报告
  全部外置，页面运行时动态加载，页面文件最小化）。
  触发场景：生成可视化看板、批量断裂点/DFX 分析、综合首页、算子时间轴/泳道图/性能达标看板、
  json 数据生成、dashboard、看板网页、把一次 benchmark 的网页和报告汇总到一个工程目录。
  输入为 benchmark report 目录（含 pto_case/{op}/pypto_sessions、result.json、fracture-points/）。
---

# PyPTO Benchmark 报告 + 可视化看板端到端流水线

一次 PyPTO benchmark 运行会产出大量算子日志（`report/pto_case/{op}/pypto_sessions/attempt_*/root_full.{md,json}`，
单文件可达数百 MB）。本 skill 将它们批量转化为：

1. **断裂点报告**（**每算子一份**：整个对话 = 主 agent + 全部子 agent，不按 attempt 切分；每条断裂点标注归属 agent）
2. **DFX 可观测性报告**（每算子一份，含耗时与 Token / 执行轨迹）
3. **可视化站点**：综合首页 `index.html` + **一份共享算子详情页** `operators/index.html`（所有算子共用），
   页面运行时按 `?op=<算子名>` 动态加载各自 JSON，**页内以格式化 markdown 查看断裂点/DFX 报告**
   （md 运行时从 `reports/` 动态 fetch，含断裂点章节跳转），首页同样页内查看全局报告。
4. 全部产物收敛到**一个工程目录**，一次 HTTP 服务部署即可访问。

**核心原则**：
- 数据提取一律脚本化（LLM 不读 root_full.json 原文、不手算统计）；
- 报告生成（断裂点/DFX）由**并行 subagent** 完成，每算子独立；
- 站点页面是固定模板，LLM 只调用脚本并做端到端调试；
- **页面文件保持最小**：JSON 不内嵌进 HTML、md 不内嵌进 JSON 或 HTML——所有数据（算子 JSON /
  报告 md / 最终产物）均由页面在运行时动态 fetch。
- **重建安全**：重跑任何脚本都不得 `rmtree` 已有产物目录（`reports/`、`dfx/`、`operators/`、
  `optimization/`）；先写临时目录/备份，成功后再替换。断裂点/DFX 报告由 subagent 生成，成本高，
  覆盖前必须可恢复。
- **趋势不从兜底来**：多 case 算子没有单值耗时；有归档官方报告时一律用逐轮 `elapsed_us`，
  没有时宁可不画耗时趋势，也不要把 4.1 的基线/交付两点当成"趋势"。

---

## 部署形态（重要）

- **动态加载，HTTP 服务部署**：数据不内嵌，需在**看板工程根目录**（含 `operators/` 子目录）启动
  `python3 -m http.server 8000 --directory 根目录`，首页与各算子页相对链接全部可访问。
  `file://` 双击打开**不再支持**（fetch 在 file:// 下被浏览器拦截）。
- **对外发布复用既有部署**：若团队已有固定域名/后端，应把新报告同步到既有发布目录并刷新首页索引，
  不要为新报告另起隧道或新端口服务；具体域名与后端路径由部署方配置，不写死在 skill 中。
- 所有算子共用一个详情页 `operators/index.html`，通过 `?op=<算子名>` 区分；
  首页算子卡片链接形如 `operators/index.html?op=<op>`。
- 单个 HTML（首页 / 算子页）仅 ~50–90KB（模板本体），数据与报告全部外置，页面随算子规模增长几乎不变。

## 自适应输入（DB / 报告 / 已有产物）

先运行探测脚本，拿到可执行计划（script / subagent / 缺口）：

```bash
python3 {SKILL_DIR}/scripts/plan_pipeline.py --input <db|report_root|op_dir> \
    [--op <OpName>] [--out <project_root>] [--session-id latest] [--source-root <src>] [--json]
```

按 `references/adaptive-pipeline.md` 执行：
- **已有报告直接复用**，只补缺失项；
- **只有 DB**：`import_opencode_db.py` → `render_session_md.py` → `extract_dfx.py` → **并行**派 4 类 subagent
  （断裂点报告 / DFX 正文 / 优化台账 / benchmark 数据）→ assemble → generate；
- 多算子：每算子一组 subagent 并行；共享输出目录的 script 步骤串行；
- 数据缺失用“未提供”兜底，**最终必须产出完整看板**（首页 + 算子页 + reports/kb），
  并在 `process-report.md` 记录缺口。

## 模块化生成（可选，减少生成时间）

`plan_pipeline.py` 与 `generate_dashboard_data.py` 支持 `--modules`，只生成选中的模块；
未启用模块不跑 subagent、不解析对应数据、页面隐藏对应章节/导航，Turns/Context 页也不生成。

| 模块 | 内容 | 依赖 | 成本 |
|---|---|---|---|
| `overview` | 算子概要、报告链接（始终启用） | result / task_desc | 秒级 |
| `metrics` | 性能分析（逐 case/趋势）+ 精度分析 | official_report / cases.csv | 秒级 |
| `conversation` | 耗时/Token、阶段拆分、Agent 泳道、Turns、Context、执行轨迹 | root_full + extract_dfx | 秒~分钟 |
| `fracture` | 断裂点时间轴 + 列表 | fracture-points/*.md | subagent |
| `dfx` | DFX 报告正文/链接 | dfx/summary + report_body | subagent |
| `optimization` | 已采纳/已失败优化 + 来源/KB | 台账 + report_body 4.4/4.5 | subagent |

预设：
- **基础 `fast` = overview + metrics**（算子概要 + 性能/精度；秒级，不跑 extract、不派 subagent）
- **四个可加项**：`conversation`（+一次 root_full/DFX 提取，秒级）、`fracture`、`dfx`、`optimization`（各一个 subagent）
- `conversation` 预设 = fast + conversation
- `full` = 全部（默认）
- 任何加项都自动包含基础 fast（overview+metrics）；依赖自动补齐：fracture/dfx → conversation，optimization → metrics。
- **fast 不派 subagent**：只用已有材料，缺失的性能/精度/断裂点/优化来源在页面上标为“未提供”，
  计划里给出“加哪个模块可补齐”的提示；只有选了 conversation/fracture/dfx/optimization 才安排补齐任务。
- **缺会话不失败**：`dfx/dfx_data.json` 缺失时不再退出，而是 `meta.conversation_available=false` +
  `meta.warnings[]`；页面顶部出现「数据缺口 / 未提供」横幅，依赖会话的章节各自标“未提供”，
  概要 / 性能 / 精度 / 报告链接照常渲染（`dfx_data.json` 也只在启用 conversation 时才读取）。
- **计划里的 `script` 步骤都可直接执行**：绝对路径 + 已解析参数，不再出现 `<project>` / `<dash.json>` /
  `<from title>` 占位符；末尾固定三条：`validate_dashboard_data.py` → `generate_operator_page.py` →
  `generate_index_page.py`（`tests/test_plan_pipeline.py` 会逐条真实执行并检查首页/详情页产出）。

```bash
# 基础 fast：性能+精度（秒级，不跑 extract、不派 subagent）
python3 {SKILL_DIR}/scripts/plan_pipeline.py --input <op_dir> --modules fast --out <project>
# 加会话（+一次 root_full/DFX 提取）
... --modules conversation
# 按需组合
... --modules conversation,fracture
# 中文模糊词自动检索模块
... --prompt "分析 对话 断裂点 dfx 优化项"
# 生成脚本同样接受
python3 {SKILL_DIR}/scripts/generate_dashboard_data.py <op_dir> --out ... --modules fast
```

### 中文提示词 → 模块（模糊匹配）

`plan_pipeline.py --prompt "<自然语言>"` 会检索关键词并映射：

| 关键词（示例） | 模块 |
|---|---|
| 对话/会话/泳道/执行轨迹/turns/context/agent | conversation |
| 性能/精度/指标/加速比/分析/case | metrics |
| 断裂点/断裂/fracture | fracture |
| dfx/可观测/报告 | dfx |
| 优化/优化项/优化来源/台账/采纳 | optimization |
| 快速/基础/fast | fast（overview+metrics） |
| 全量/完整/全部/full | full |

例：`--prompt "分析 对话 断裂点 dfx 优化项"` → 全部模块；
`--prompt "快速看对话"` → fast + conversation；`--prompt "只看性能"` → fast。

## 输入

benchmark report 目录 `<report_root>`（如 `benchmark_runs/Task_xxx/report`），预期结构：

```
<report_root>/
├── pto_case/                         # 或 level1/level2/... 多级目录
│   ├── {OpName}/
│   │   ├── result.json               # 状态 / 性能数字 / verifier 结果
│   │   ├── .skill_validate/*_task_desc.py   # FORMULA / DYNAMIC_AXIS / perf baseline（可选）
│   │   ├── pypto_sessions/
│   │   │   ├── attempt_01/root_full.json    # 会话导出（数百 MB，勿直接读）
│   │   │   └── attempt_02/...               # 每 attempt 一个子目录（分析时合并为同一对话）
│   │   ├── verifier_session.md       # （可选）验证阶段记录
│   │   └── pypto_run*.log            # （可选）运行日志
│   └── ...
  ├── summary.json / summary.md         # （可选）benchmark 汇总
  └── fracture-points/                  # （可选）若已存在断裂点报告则直接复用
```

此外，`<report_root>` 的**同目录**（`<benchmark_runs>/Task_xxx/`）下通常存在 `custom/` 目录
（`custom/pto_case/{OpName}/*.{py,md}` 为算子开发产物），用于生成"算子概要 → 最终产物"。

> 说明：输入目录名 `attempt_*` 只是 benchmark 的存储布局；**看板没有 attempt 概念**，生成脚本会把
> 根 session 与全部子 agent 会话合并成一个对话（`task`），页面不提供、也不展示 attempt 切换。

若 `<report_root>/fracture-points/` 已存在断裂点报告（含单算子报告 + `benchmark_fracture_report.md` +
`README.md`），**阶段 2 可跳过**（复用已有报告）；否则需要生成。

### 可选：直接从 opencode DB 导入（不依赖预导出 root_full）

若只有对话数据库（opencode.db），可跳过手工导出，直接把一个 root session（含全部子 agent）
写成标准 `pypto_sessions/attempt_01/root_full.json`：

```bash
python3 {SKILL_DIR}/scripts/import_opencode_db.py \
    --db ~/.local/share/opencode/opencode.db \
    --session-id <root session id|latest> --out <op_dir> \
    [--op-name NAME] [--minimal-result]
# detector 的文件输入是 root_full.md（JSON 只用于时间锚点），先渲染转录
python3 {SKILL_DIR}/scripts/render_session_md.py <op_dir>
# 之后照常提取 / 生成
python3 {SKILL_DIR}/../pypto-session-dfx-report/scripts/extract_dfx.py <op_dir>
python3 {SKILL_DIR}/scripts/generate_dashboard_data.py <op_dir> --out <project>/operators/<op>/dashboard_data.json
```

- DB 已含 message 级 `time/tokens` 与 part 级 `state.time/input/output`，时间线/泳道精度与原始会话一致；
- `--list` 列出最近 root session；`latest` 的语义由 `resolve_root_session()` 唯一定义
  = **最近一个"有消息"的 root 会话**，`plan_pipeline.py` 计划期调用同一函数，
  因此计划里的算子名/会话与实际导入的会话必然一致（不会出现"计划用 A 的标题、数据是 B 的 Turns"）；
  解析出的 session id 写进 `plan.session_id` 与 `result.json.source_session_id`；
- **产物按会话隔离**：计划把导入目录写成 `<project>/_input/<op>@<session 前 12 位>/`；
  对同名算子重跑 `latest` 命中另一个会话时，`--minimal-result` 会**刷新**上次遗留的 `result.json`
  （按 `source_session_id` 判定），不会把新会话的数据挂到旧结果上；
- **断裂点取证输入**：`render_session_md.py` 把 `root_full.json` 渲染成 detector 约定的
  `root_full.md`（`## User` / `## Assistant` 分节、`**Created:**/**Completed:**/**Duration:**` 时间行、
  工具 input/output 代码块、子会话按 `subagent_NN（角色）· 会话 <id>` 分节），
  时间锚点仍以同目录 JSON 为准；`--max-chars` 控制单块截断长度（默认 4000）；
- `--minimal-result` 在缺少 `result.json` 时生成最小结果，适合“对话 + DFX + Agent 泳道”看板；
  性能、断裂点、优化来源仍需对应的 benchmark 报告/台账文件，DB 本身不包含。

## 工程目录（全部产物输出到这里）

```
<project_root>/
├── index.html                        # 综合首页（运行时 fetch data/index_data.json）
├── data/index_data.json              # 首页聚合数据（不含任何 md 内容）
├── operators/
│   ├── index.html                    # ★ 共享算子详情页（所有算子共用，读 ?op= 动态加载）
│   └── {OpName}/dashboard_data.json  # 算子看板数据（不含 md 内容、artifacts 不含文件内容）
├── custom/
│   └── pto_case/{OpName}/            # custom 顶层 py/md 主要文件副本（最终产物，运行时 fetch）
├── reports/
│   ├── fracture-points/              # 断裂点报告（10 份单算子 + benchmark_fracture_report.md + README.md）
│   └── dfx/                          # 每算子一份 *_dfx_report.md
└── process-report.md                 # （可选）流水线过程报告
```

建议 `<project_root> = <benchmark_runs>/Task_xxx/analysis`。

---

## 流程总览

| 阶段 | 产出 | 执行方 |
|------|------|--------|
| 0 算子发现 | 算子/attempt 清单 | 主 agent（脚本） |
| 1 DFX 数据提取 | 每算子 `dfx/`（dfx_data.json/summary.txt/sections） | 主 agent（脚本并行） |
| 2 断裂点报告 | 每算子一份（整个对话，含归属 agent） | **并行 subagent** |
| 3 DFX 报告正文 | 每算子 `dfx/report_body.md` + 组装 | **并行 subagent** |
| 4 断裂点聚合 | `benchmark_fracture_report.md` + `README.md` | 单 subagent |
| 5 看板数据 | 每算子 `dashboard_data.json`（不内嵌 md/产物内容）+ `custom/` 最终产物拷贝 | 脚本 |
| 6 共享算子详情页 | 一份 `operators/index.html`（所有算子共用，运行时加载） | 脚本 + 模板 |
| 7 综合首页 | `index.html`（不内嵌）+ `data/index_data.json` | 脚本 + 模板 |
| 8 报告收敛 | 报告复制进 `reports/` | 脚本 |
| 9 端到端调试 | 校验 / 渲染测试 / HTTP smoke | 主 agent |

---

## 阶段 0：算子发现（主 agent）

扫描 `<report_root>/[report/]pto_case/<op>` **与** `<report_root>/[report/]level<N>/<Op>` 两种布局
（`plan_pipeline.find_op_dirs()` 按 realpath 去重，`--op` 仍按目录名过滤；只有一种布局时也能发现），
对每个算子记录：
- attempt 清单（`pypto_sessions/attempt_*/root_full.json` 存在才计）
- 状态（`result.json` 的 `overall_status` / `pypto_status` / `verifier_status`）

无任何 attempt 的算子跳过。产出待分析清单（算子、attempt 数、状态）。

## 阶段 1：DFX 数据提取（脚本并行）

对每个算子运行（可并行，`root_full.json` 数百 MB 为一次性解析，脚本已做流式/内存优化）：

```bash
python3 {SKILL_DIR}/../pypto-session-dfx-report/scripts/extract_dfx.py <report_root>/pto_case/{op}
```

产出 `<op_dir>/dfx/`：`dfx_data.json`、`summary.txt`、`sections/{2_time,3_token,5_exec,6_data}.md`、
`exec_records/attempt_XX/*.md`。**LLM 不直接读 root_full.json**。

> 注意：本 skill 复用 `pypto-session-dfx-report` 的提取/组装脚本与模板（见参考文档）。

## 阶段 2：断裂点报告（并行 subagent，每算子一个）

对每个算子启动一个 `general` subagent，指令要点：

- 加载 `pypto-fracture-point-detector` skill（`{SKILL_DIR}/../pypto-fracture-point-detector/`），
  严格遵循其方法论分析该算子所有 `pypto_sessions/attempt_*/root_full.md`（大文件分段读取 +
  grep 定位错误/超时/重试）。
- **每个算子输出一份报告**到 `<report_root>/pto_case/{op}/fracture-points/{level}_{OpName}_fracture.md`
  （**整对话单份、文件名不含 attempt**；报告写到 op 目录下的 `fracture-points/`，供看板脚本消费）。
  存在多次 attempt 时合并为一次分析，不逐 attempt 出报告。
- 每份报告必须含：摘要（含**按归属 agent 分布**）、环境信息、优先修复列表（含**归属 agent 列**）、
  Session 级断裂点、实体级断裂点详情；每个断裂点含类型/优先级/根因归属/**归属 agent 与归属依据**/
  发生时间/对应阶段/解决耗时/**标题（现象式）**/**类别（缺陷/缺失/偶发）**/**五段证据链**/
  **最小复现**/**Issue 建议（偶发不提单）**/置信度/**聚合分类（Type-1/2/3）与分类依据**；证据引用日志原文。
- **归属 agent 口径**（沿用 `{SKILL_DIR}/../pypto-fracture-point-detector/references/agent-attribution.md`）：
  分析单元是整个对话，但每条断裂点归属责任执行方——调度类（`task` 派发/返回空、子 agent 静默中断、
  用户介入恢复、主 agent 亲自执行）归**主 agent**；其余归首个信号所在的**子 agent**（`subagent_NN（角色）`）。
  看板按该字段分组/着色/筛选。
- **归属可追溯**：报告声明的 `subagent_NN` **在该报告所属 attempt 内**解析为真实 session id
  （DFX 提取器每个 attempt 从头编号），报告直接给 session id 时优先采用；整对话报告里编号跨 attempt
  重名时不猜测，标 `agent_confidence="待确认"` 并列出候选会话，卡片显示“（待确认）”。
- **Issue 门禁三态**：`待观察`（偶发 /“暂不可提单”/ 仅有普通参考链接）、`可提单`（已确认；缺陷类还需最小复现）、
  `已提单`（正式 tracker 链接，如 `/issues/123`）；只有“已提单”才渲染 **Issue 链接**，
  其余可点链接一律显示为 **资料链接**，`不提单` 单独一档。
- **两个正交维度**：主维度 `断裂点域` = `框架`（PyPTO-Pro 框架/文档/样例声明支持但实际不符）/ `工作流`
  （pypto-gym agent 工作流缺指导导致出错）/ `其他`（benchmark/平台/环境）；次维度 `类别`（分档）= `缺陷` / `缺失` / `偶发`。
  框架域只能记缺陷；工作流域默认缺失、承载物违约时为缺陷。看板首屏按**域**分组统计（框架/工作流/其他），分档作次级徽章。
- **标题**写现象本身（≤30 字，不用 `[Bug-Report|...]:` 前缀），Issue 文案与链接另置字段；只有确认可提单的问题才给链接。
- **五段证据链**：`触发`（会话#消息号 + 原文 + 关键词）→ `根因行为` → `行为片段` → `验证` → `产物`；
  四段会话片段必须互不相同，缺失段写"未取得"，禁止推测补位。框架断裂点必须先有完整证据链与最小复现。
  （口径见 `{SKILL_DIR}/../pypto-fracture-point-detector/references/evidence-chain.md`）
- **报告声明优先**：`generate_dashboard_data.py` 只在报告未声明归属时，
  才按"发生时间落入哪个会话窗口"机械兜底（`agent_source=time_window`）；报告声明（`agent_source=report`）
  不会被覆盖——调度类断裂点常落在子 agent 时间窗内，但责任在主 agent。
- 模型能力类单独列出，不计入断裂点总数；无断裂点也要生成报告（总数为 0）。
- 返回摘要：算子名、断裂点总数、按归属 agent 分布（主 / 子）、Type-1/2/3 分布。

**并行度**：全部算子 subagent 同时启动；每个 subagent 内顺序处理该算子的所有 attempt。

## 阶段 3：DFX 报告正文（并行 subagent，每算子一个）

对每个算子启动一个 `general` subagent，指令要点：

- 加载 `pypto-session-dfx-report` skill（`{SKILL_DIR}/../pypto-session-dfx-report/`）。
- `extract_dfx.py` 已在阶段 1 跑完，**无需重跑**；subagent 只读 `dfx/summary.txt`（必读）、
  `result.json`、`*.task_desc.py`（小文件）。
- 按模板写 `dfx/report_body.md`（仅第 0/1/4 章），再运行组装脚本：
  ```bash
  python3 {SKILL_DIR}/../pypto-session-dfx-report/scripts/assemble_report.py <op_dir>
  ```
- task_desc 缺失时（无 `.skill_validate/`）：从 KernelBench 源文件
  `KernelBench/pto_case/{case}.py` 提取 FORMULA/DYNAMIC_AXIS/基线，或如实标注"来自 KernelBench 源文件"。
- 无 tuning_report / 未进入调优时，第 4 章如实说明"未进入调优/未完成"，禁止编造数字。
- 第 4 章须按本文件末尾【附录：4.4/4.5 表格解析约束】输出：4.4 为 7 列、4.5 为 6 列
  （均含**开始时间/结束时间**，相对端到端任务启动、精确到分钟）；4.2 趋势块每行带
  `#N`（对应 4.4 标号）与 `结束 <时间>`，使趋势结点按结束时间对齐横轴。
- 校验生成的 `dfx/{op}_dfx_report.md`（0-6 章齐全、2/3 章按 attempt 递增编号、毫秒时间戳、
  表格管道符转义、dfx_data.json 合法）。
- 返回摘要：算子名、状态、各 attempt 墙钟/token、性能调优关键发现。

**并行度**：全部算子 subagent 同时启动。

## 阶段 4：断裂点聚合（单 subagent）

若阶段 2 新生成断裂点报告（或既有报告需重新聚合），启动一个 `general` subagent：

- 加载 `pypto-benchmark-fracture-aggregator` skill（`{SKILL_DIR}/../pypto-benchmark-fracture-aggregator/`）。
- 读取 `report_root/fracture-points/` 下全部单算子报告（每算子一份整对话报告），执行 Phase 3 综合：
  - **仅统计 Type-1**；Type-2/Type-3/模型能力剔除或单独列出；
  - 跨算子共性断裂点归并、Top10 类型、建议优先级矩阵、各算子明细表、总结。
- 输出：
  - `<project_root>/reports/fracture-points/benchmark_fracture_report.md`
  - `<project_root>/reports/fracture-points/README.md`（单算子报告链接改用**本地相对链接** `./xxx.md`）
- 返回：Type-1 总数、严重度分布、共性断裂点数量。

## 阶段 5：看板数据（脚本）

对每个算子生成 `dashboard_data.json`（`--custom` 指向 `<Task_xxx>/custom/pto_case/{op}`，
脚本会把该算子目录**顶层**的 `.py` / `.md` 主要文件拷贝进 `<project_root>/custom/pto_case/{op}/`
作为"最终产物"供详情页**运行时 fetch** 展示；**不内嵌文件内容**，子目录内容不拷贝）：

```bash
python3 {SKILL_DIR}/scripts/generate_dashboard_data.py <report_root>/pto_case/{op} \
    --out <project_root>/operators/{op}/dashboard_data.json \
    --custom <Task_xxx>/custom/pto_case/{op}
```

脚本自动：读 `dfx/dfx_data.json`、`fracture-points/*.md`（兼容 `FP-01` 与 `FP-A01-3` 编号）、
`report_body.md` 第 4 章、`result.json` + task_desc，产出稳定 schema（含 `report_links` 报告链接、
`operator.model` 开发大模型、`operator.totals` 整任务合计耗时/token、`artifacts` 最终产物）。
**产出不包含 `report_contents`（md 内容不内嵌），artifacts 不含 `content`。**

**优化来源注入（让"已采纳 / 已失败优化"可点击查看来源）**：从算子台账
`<op_dir>/optimization/optimization_ledger_final.json`（缺失时回退 `全部轮次摘要.csv`）按
`phase` 文本中的轮次号（如 `结构（r002）`、`BF16 路由（r033/r037）`、旧版 `r01`）为
`performance.adopted_optims[]` / `failed_optims[]` 注入 `source`（来源分类、作者记录来源、
台账轮次/改动/结论、证据路径、审计说明、来源限制），并从台账文本中**自动定位知识库（KB）卡片**：
`kb_links[]` 含库文件相对路径、类型（模式/手册/参考/约束/样例）、标题、摘录、页内查看路径与
GitCode 原文链接；命中的 KB 文件会复制到 `<project_root>/kb/`（保持库内路径），详情页点击
「来源」后可按「库文件 → 原文」两级查看（左上角「返回来源」逐级返回）。
- 轮次号兼容 `r01` / `r001`：按 phase 文本查找，未命中时自动在两位/三位格式间归一化；
- `online_url` 只由 **协议 + 主机 + 端口 + 仓库路径** 组成：`git remote get-url origin` 或 `--repo-url`
  里的 `user:token@` 凭据、query、fragment 一律剥离（非 https 直接丢弃），因此分享出去的
  `dashboard_data.json` / 离线包不会带出访问令牌；
- KB 索引默认覆盖 `pypto-pro-op-kb`、`pypto-pro-kernel` 与
  `{SKILL_DIR}/../pypto-pro-op-perf-tune/references`（含 `knowledge-cards`）；短卡号 `cube-09` / `mem-04/05`
  按文件前缀匹配，不再要求写全文件名；
- 来源分类是中英双语：`卡/PYTO_KB/知识卡/perf-tune` → 知识库卡片，`references/`/`pypto-pro-kernel`
  → API 参考，`自建/profiler/微基准` → 自研假设/实验，`官方/反作弊/精度规则` → 官方规则/约束。

为避免只有部分轮次能挂到 KB 卡片，脚本还会：
- 从 `design/KB_SELECTION.json` / `KB_USAGE.json` 读取**算子实现整体使用的知识卡**写入
  `source.kb_shared[]`（标注 implemented / deviated，并明确“非该轮专属”）；这样每条优化
  的来源页都至少有一组可打开的库链接；
- 把台账 evidence 里引用到的轮次记录（`PERF_ROUND_*.md` / `OPT_LOG.md`）复制到
  `<project_root>/reports/optimization/<op>/<原相对路径>` 并写入 `source.record_docs[]`
  （**按算子分目录**：两个算子同名的 `r01.md` 不会互相覆盖或复用旧正文，是否覆盖按内容 hash 判断），
  可页内打开、逐级返回：

```bash
python3 {SKILL_DIR}/scripts/attach_opt_sources.py <report_root>/pto_case/{op} \
    <project_root>/operators/{op}/dashboard_data.json \
    [--ledger <optimization_ledger_final.json 路径>] [--custom <Task_xxx>/custom/pto_case/{op}] \
    [--kb-root <知识库目录>] [--repo-url <仓库 web URL>] [--repo-branch <分支>] \
    [--source-root <算子源码根目录，用于 design/KB_*.json 与轮次记录>]
```

> 台账查找顺序：`--ledger` 指定 → `<op_dir>/optimization/` → `<op_dir>/../optimization/`
> → `<op_dir>/../../optimization/` → `--custom` 及其父目录下的 `optimization/`。
> 算子交付包通常把台账放在包根的 `optimization/`，而 report 的 op_dir 不含它，
> 此时用 `--ledger` 显式指定最稳。
>
> **KB 根目录**：默认自动发现 `<repo>/cannbot-skills/ops/{pypto-pro-op-kb,pypto-pro-kernel,pypto-op-knowledge}`，
> 也可用 `--kb-root` 或环境变量 `PYTO_KB_ROOTS`（`:` 分隔）追加；在线链接默认从仓库
> `origin` 与 `origin/HEAD` 推导（可用 `--repo-url` / `--repo-branch` 覆盖）。

> 详情页「已采纳优化 / 已失败优化」表格据此新增「来源」列并以整行可点击方式弹出来源详情；
> 无台账时不注入、不报错，页面「来源」列显示 `-`。来源为台账作者自述记录，
> 不宣称使用了某个具体知识卡片（台账 `source_attribution_limit` 已声明）。

> task_desc 缺失时：先在 op_dir 放置最小 `{op}_task_desc.py`（从 KernelBench 提取
> FORMULA/DYNAMIC_AXIS/基线），脚本即能解析。

每份 JSON 校验：

```bash
python3 {SKILL_DIR}/scripts/validate_dashboard_data.py <project_root>/operators/{op}/dashboard_data.json
```

## 阶段 6：共享算子详情页（脚本 + 模板）

**所有算子共用一份详情页** `operators/index.html`（从 `templates/dashboard.html` 复制，不内嵌任何数据），
页面读取 URL `?op=<算子名>`，运行时动态 fetch 对应算子 JSON / 报告 md / 最终产物：

```bash
python3 {SKILL_DIR}/scripts/generate_operator_page.py <project_root>
```

- 详情页区块按**两级章节**组织：
  - **一级章节（`sec-title-l1`，更大字号，简洁无分割线）**：`算子概要`；`ATTEMPT分析` 章节已删除（没有 attempt 概念）；
  - **二级章节（`sec-title`，常规字号）**：`耗时与Token分析`、`断裂点分析`、`性能分析`、`Agent 泳道`（事件级执行轨迹收进折叠区）。
- **相关报告拆为算子概要的两项属性**（`断裂点报告` / `DFX 报告`，均位于**左分栏**、两行**挨在一起**，
  与其它属性同格式的 kv 行 + `artifact-link` 芯片样式，不再单独成章节）：从 `report_links` 渲染，点击时
  **运行时 fetch `reports/` 下的原始 md 文件，在页内 modal 中以格式化 markdown 展示**，modal 提供"查看原文"跳转。
- 算子概要左右分栏条目数接近（左 10 / 右 9 项），高度尽量平衡。
- **数据不内嵌**：页面始终 `fetch('operators/<op>/dashboard_data.json')`；报告 md / 最终产物在点击时按需 fetch。
- **加载与主题（约定）**：数据加载期间页面标题显示"数据加载中，请稍后……"，加载完成后恢复为
  `<算子名> — 可视化看板`；头部提供"返回首页"，右上角提供深色/浅色切换（**默认深色**、选择持久化、
  切换后按主题重绘全部图表与泳道）。
- **分析单元 = 一个对话**：没有 attempt 概念，`dashboard_data.json` 只有顶层 `task`（整任务 / 整对话）：
  stages / nodes / agents / turns / agent_turns / bridges / exec_records / context_series /
  fracture_points / tokens / session_stats 全部收敛到 `task`。页面所有视图（耗时、Token、断裂点、性能、
  Turns、Context、Agent 泳道）都消费 `task`；不再输出 `attempts[]`。
- **时间轴 / 泳道 / 执行轨迹（交互约定）**：断裂点在时间轴上以竖线标记，与列表卡片**双向高亮**，
  点击后打开对应报告并定位到该断裂点章节；Agent 泳道与断裂点时间轴同源（主 agent + 并发槽，
  可按 agent 展开）；执行轨迹保留**所有具备耗时的事件**（含推理/思考），矩形可选中、缩放以选中矩形
  为中心，并在章节右上角提供 DFX 报告入口与"在报告中定位"；提示窗只显示**摘要**（超长截断），
  完整内容以 DFX 报告为准；推理/思考事件额外生成逐事件不同的"总结"项（正在做什么 / 现状 /
  已做 / 正在分析 / 接下来 / 涉及文件）。
  DOM 结构与像素对齐、色板取值、截断阈值、总结生成的匹配规则等**实现细节**见
  `references/ui-rendering.md`（本文只保留流程与决策口径）。
- "已失败优化"（`<details>`）**默认展开**。
- **数据口径（页面与脚本必须一致，改一处就要同步另一处）**：
  - 相对目标 `≥N×` 换算为 `target_us = baseline_us / N`（不是乘）；首页“目标÷交付”与详情页达成度
    共用 `performance.target.value_us` 一个结果。
  - 聚合加速比只对 **baseline 与交付都测得** 的同一组 case 求 `ΣT_base / ΣT_cand`，并给出配对覆盖数
    （`case_summary.paired/unpaired/coverage`，如 `1/2`）；无配对显示“未提供”；未测得的 case 计入
    `unmeasured`，不算“未达”。
  - 精度按 **case 级裁决**：case 级 `accuracy.passed` 优先，否则“任一输出 false 即 FAIL、全部 true 才 PASS”，
    无记录为 **未评测**（三态，不计入失败）；精度表与逐 case 表共用 `case_accuracy_verdict()`。
  - 官方报告含多个算子时按 `operator` / `rel_path` 定位当前算子（`select_operator_entry()`），
    匹配不到或有歧义就 **不采用任何一项** 并写入 `meta.warnings[]`；逐轮趋势用同一报告项的 `score`，
    整批 `overall_score` 只在结点注记里单独标注。
  - 逐轮报告路径按 **算子目录** 解析（`result.json` 里的相对路径不再受运行目录影响），
    搜索范围覆盖 `<op>/official_report/`、`<src>/official_report|reports/`。
  - 多 case 判定用可信 case 清单（官方 cases → `cases.csv` → 精度表 → 报告正文“N case”），
    只有确认单 case 才允许用 4.1 基线/交付合成两点趋势。
  - Token 缺 `total` 时按仓内口径 `input + output + reasoning + cache_read + cache_write` 汇总，
    并标 `total_source=provided|derived|none`；Turns / 算子 / 首页复用同一函数（`token_key()`）。
  - 阶段分界只认 **官方评测结果载荷**（含 `overall_score` 且带 `operators/cases/elapsed_us` 等测量字段）
    在主/子会话中 **实际返回的时刻**；提示词或工具输入里提到字段名不算，`result.json.impl_phase_end` 仍可显式覆盖。
  - **采集失败不是达标**：`elapsed_us=0` 且 `perf_collection_failed=true`（或任一值 ≤0/缺失）由
    `valid_perf_measurement()` 统一判为无效，逐 case 显示"未测得"、不进 `met`、不进平均与聚合、
    该轮逐轮耗时点直接跳过（宁缺不假）。
  - **显式交付报告优先**：`result.json.official_report` 能解析就直接用；目录发现（取最新 mtime）
    只作兜底与逐轮归档，避免把更晚的候选轮当成交付轮。
  - **相对目标最后换算**：`build_perf_target()` 在 4.1 行、全文回退、趋势入口点三种基线来源都尝试完
    之后才计算，避免出现"基线有值但目标为 null"。
  - **正式提单门禁**：只有 `缺陷` 且有最小复现才可判 `可提单`；`缺失` 类保留 Requirement 文案与
    `issue_kind`，但状态是 `待观察`、`issue_ready=false`（issue #328 口径）。
  - **报告时间戳按来源时区**：官方报告写的是 `datetime.now().isoformat()`（无偏移的本地时间），
    无偏移一律按 UTC+8 解析，带显式偏移的原样保留；否则逐轮横轴会整体偏移 8 小时。
  - **整对话断裂点报告在任务级合并**（`attempt=null`），不复制给每个 attempt：复制会让去重只留第一份，
    并把 `subagent_NN` 误绑到首个 attempt 的会话。
  - **优化表可回退**：没有 `dfx/report_body.md` 时从成品 `*_dfx_report.md` 解析第 4 章；
    两张表都空但台账有内容时，`attach_opt_sources.py` 直接按台账建行（`from_ledger=true`）。

## 阶段 7：综合首页（脚本 + 模板）

```bash
python3 {SKILL_DIR}/scripts/generate_index_page.py <project_root>
```

- 扫描 `operators/*/dashboard_data.json` 聚合：运行汇总（总数/通过/失败/总耗时/总 token/断裂点）
  + 每算子卡片（状态徽章/耗时/token/性能调优/断裂点 + "进入算子看板 →" 链接，
  指向 `operators/index.html?op=<op>`）
  + **全局报告链接**（`reports/fracture-points/benchmark_fracture_report.md`、README.md，
  点击时**运行时 fetch** md，在**页内 modal 中以格式化 markdown 展示**，含"查看原文"跳转）。
- 输出 `index.html`（不内嵌数据）+ `data/index_data.json`（不含任何 md 内容）。
  **默认同时生成共享算子详情页**（`operators/index.html` / `turns.html` / `context.html`，
  复用 `generate_operator_page.build_operator_pages()`），只有显式 `--no-operator-page` 才跳过
  （跳过时打印 WARNING 指出死链），因此单独运行本脚本不会留下点不开的算子链接。
- **状态三态**：`eval_status` 把“会话跑完”和“官方评测结论”分开——只有明确失败才计入 `failed`，
  仅有会话记录（如 DB 导入的 `--minimal-result`）计入 `untested`；首页汇总与卡片徽章显示
  `PASS / FAIL / 未评测`，不再把未评测当成 benchmark 失败。
- 首页同样在右上角提供**深色/浅色模式切换按钮**（默认深色，两页共用同一 `localStorage` 键）。

## 阶段 8：报告收敛（脚本）

把断裂点报告与 DFX 报告复制进工程目录：

```bash
cp <report_root>/pto_case/*/fracture-points/*.md <project_root>/reports/fracture-points/
cp <report_root>/pto_case/*/dfx/*_dfx_report.md       <project_root>/reports/dfx/
```

> 若既有报告位于 `<report_root>/fracture-points/`（而非各 op 目录），直接复制该目录内容，
> 并确保 README 中单算子报告链接为本地相对链接（`./xxx.md`）。
>
> **两种布局都要覆盖**：计划器、看板生成器与页面链接共用 `generate_dashboard_data.find_fracture_reports()`
> 这一份清单（`<op>/fracture-points/` 与 `<report_root>/fracture-points/` 都识别，同名以算子目录优先，
> 按算子名**整词**匹配所以 `RmsNorm` 不会命中 `RmsNormFwd`，`benchmark_*` / `README*` 等聚合文件
> 不当作算子数据）。生成器把同一份清单写进 `report_links.fracture`（文件名）与
> `report_links.fracture_sources`（相对 op_dir 的源路径），复制步骤按 `fracture_sources` 执行即可。

复制完必须做**交付校验**（页面运行时会 fetch 的每个文件都要真实存在）：

```bash
python3 {SKILL_DIR}/scripts/generate_index_page.py <project_root> --strict-links
```

`check_delivery_links()` 会核对每个算子的 `report_links`（断裂点 / DFX）、`artifacts`、
以及优化来源里的 `kb_links` / `kb_shared` / `record_docs`；缺失时打印 WARNING 并在
`--strict-links` 下以非零码退出。校验通过后才进入阶段 9 导出，否则离线包里的报告链接打不开。

## 阶段 9：离线可打开导出（推荐文件夹，必须在报告收敛之后）

```bash
python3 {SKILL_DIR}/scripts/export_offline_site.py <project_root> \
    --out <project>_offline --zip          # 只导出某个算子： --ops MLA
```

生成一个完整目录：`index.html`（目录页）→ 点击算子 → `operators/index.html?op=<op>` →
概览 / Turns / Context 页面导航；`assets/embed.js` 内嵌 `data/index_data.json`、各算子
`dashboard_data.json`、`reports/`、`kb/`、`custom/`，并注入 `fetch` shim。整个目录可直接
双击 `index.html` 用浏览器打开（`file://`，无需 HTTP 服务），也适合打包外发。默认输出到源目录
旁边的 `<project>_offline/`，`--zip` 同时生成压缩包；不会覆盖源工程。

> 单文件版仍可用 `scripts/export_standalone.py`（全部内容塞进一个 HTML，适合只发一个文件）。

## 阶段 10：端到端调试（强制）

1. **JS 语法**：提取每页 `<script>` 内容 `node --check`（综合首页 + 共享算子页模板）。
2. **JSON 校验**：所有 `dashboard_data.json` 通过 validate；`data/index_data.json` 合法；
   确认 JSON 中**不含 `report_contents`、artifacts 不含 `content`**。
3. **渲染测试**：jsdom 加载共享算子页模板（`?op=<op>`，URL 感知 fetch shim 提供 JSON/md/产物）
   确认各区块渲染正常（`#h1-title`、`#ag-body .ag-bar`、`#turn-timeline .tvturn`、
   `#stage-table tbody tr`、`#sec-op a[data-md-path]` 等），并断言 `#theme-toggle` 位于右上角、默认 `data-theme="dark"`、
   点击后切到 `light` 且图表/泳道按浅色调色板重绘；同样渲染综合首页模板。
4. **HTTP smoke**：`python3 -m http.server 8000 --directory <project_root>`，
   curl 首页、`operators/index.html?op=<op>`、各报告路径均 200。
5. **链接完整性（交付校验）**：`generate_index_page.py <project_root> --strict-links` 必须零 WARNING——
   它覆盖首页算子链接（缺详情页时打印死链 WARNING）与每个算子的 `report_links` / `artifacts` /
   `kb_links` / `kb_shared` / `record_docs` 是否真实存在于工程内。
6. **单元测试**（修改脚本/模板后必须重跑；jsdom 用 `JSDOM_PATH=<node_modules 父目录>` 指定）：
   ```bash
   python3 {SKILL_DIR}/tests/test_generate_dashboard_data.py   # 解析/生成边缘用例
   python3 {SKILL_DIR}/tests/test_review_fixes.py              # 评审口径回归（精度/目标/聚合/多 case/轮次报告/归属/状态/token/Issue/阶段分界/首页详情页）
   python3 {SKILL_DIR}/tests/test_attach_opt_sources.py        # 优化来源与 KB 解析（含凭据剥离、同名记录隔离）
   python3 {SKILL_DIR}/tests/test_plan_pipeline.py             # 自适应计划：步骤可直接执行、levelN 发现、fast 不派 subagent
   python3 {SKILL_DIR}/tests/test_export_offline_site.py       # 离线导出：不删无关目录 + 只打包被引用资产
   node {SKILL_DIR}/tests/test_md_safety.js                    # markdown 渲染防 XSS，两模板实现一致
   node {SKILL_DIR}/tests/test_dashboard.js {SKILL_DIR}/templates/dashboard.html <某算子>/dashboard_data.json
   node {SKILL_DIR}/tests/test_index_page.js {SKILL_DIR}/templates/index.html <project_root>/data/index_data.json
   ```
7. **离线包验收**：从最终 ZIP 解压后双击 `index.html`，进入算子页并各打开一份断裂点报告与一份 DFX 报告
   （阶段 9 必须在阶段 8 报告收敛之后执行，否则包里的报告链接打不开）。

---

## 附录：4.4/4.5 表格解析约束

`generate_dashboard_data.py` 的 `parse_optims_table()` 从 `report_body.md` 第 4 章解析"已采纳优化"和"已失败优化"表格。该函数对表格格式有硬性要求，违反会导致 dashboard 中"性能分析"章节的优化列表为空：

| 要求 | 说明 |
|------|------|
| 章节标题与表格之间 | 必须有空行（`\n\n`） |
| 表格首行 | 表头行（`| # | 阶段 | ... |`） |
| 表格第二行 | 分隔行（`|---|------|...`） |
| **数据行首列** | **必须是纯数字序号（1, 2, 3, …）**，禁止 `#1`、`基准`、`—` |
| 4.4 「已采纳优化」列数 | **7 列**：`| # | 阶段 | 优化项 | 修改内容 | 收益 | 开始时间 | 结束时间 |` |
| 4.5 「已失败优化」列数 | **6 列**：`| # | 阶段 | 尝试项 | 失败原因 | 开始时间 | 结束时间 |` |
| 无采纳/无失败时 | 省略表格并写明"无记录"，或写 `| 1 | 无 | 无 | 无 | 无 | - | - |`（7 列） |

### 时间列（开始时间 / 结束时间）口径

- 语义：**相对整个端到端任务启动时刻（0 点）的相对时间，展示精确到分钟**。
- 单元格可写以下任一种形式，`generate_dashboard_data.py::parse_time_token()` 均可解析：
  - 绝对时间 `2026-10-20 14:53` / `2026-10-20 14:53:20` / ISO `2026-10-20T14:53:20+08:00`；
  - 当日时刻 `14:53`（日期取任务启动当天）；
  - 相对偏移 `+40 min` / `40分` / `40 分钟`（相对任务启动）。
- **0 点（任务启动）来源**：`result.json` 的 `perf_task_start` → `started_at` → 最早 attempt `created_ms`/节点/事件时间。
  建议算子报告在 `result.json` 写明 `perf_task_start`（如 `"2026-10-20T14:13:00+08:00"`）以对齐报告中的"距离任务开始的时间"。
- 缺列/无法解析时该格渲染 `-`，不影响其他列与整体解析（旧报告向后兼容）。

### 4.2 性能趋势代码块（推荐格式，非硬要求）

`parse_perf_trends()` 会从 `4.2 性能趋势` 或任意含 `入口基线`/`基线` 的代码块中提取**多指标序列**：
耗时（`us/µs/μs`）、官方总分（`总分/score`）、加速比（`平均 x/加速比`）、HAP。单指标缺失不影响其他指标；
没有逐轮序列时，仅耗时指标允许用 4.1 基线/交付合成 2 点，并标记 `synthetic`。推荐格式如下
（每行可选携带两个标注，**顺序不限，均在 `（说明）` 括号之外**）：

```
入口基线（A5 官方目标 62.46us）
  └─ #1 v1 首版 exit        97.47us  结束 14:53  （正确性基线，达成 64.1%）
  └─ #2 v2 DMA 粒度 exit     64.86us  结束 14:57  （达成 96.3%）
  └─ #3 v3 负载均衡 exit     52.94us  结束 15:05  （达成 118.0%，最终采纳）
  └─ 最终交付               52.94us  结束 15:25  （5 轮中位）
```

- `#N`：**与 4.4「已采纳优化」的标号一一对应**，趋势结点据此显示 `#N` 并支持与表格对照；
- `结束 <时间>`（或 `完成`/`end`）：该优化结点的**结束时间**，趋势横轴按它把结点对齐到
  "相对任务启动时间（分钟）"坐标系；
- 两者都可缺省：缺 `结束` 时该点回退为按序号等距（横轴自动降级为序号轴，`svg[data-axis="index"]`），
  缺 `#N` 时结点标签回退为标题首词。
- 多 case 算子可写**总分**而非耗时：`入口基线（官方总分 62.60）`、`└─ #1 ... 总分 62.99 结束 +349 min`、
  `└─ 最终交付 总分 65.71 结束 +2983 min`；页面主图自动切到「官方总分」并在下方注明多 case 口径。
- **官方逐轮报告优先（多 case 推荐）**：当 `op_dir`、`source_operator_dir` 或其 `reports/` 下存在
  **≥3 份 `*final_eval*.json`** 时，`build_official_round_trends()` 会直接从每份报告的
  **匹配到的那个 operator 项**的 `cases[].elapsed_us` 生成三条逐轮序列——`latency`（逐 case 平均耗时，仅取全部 case
  都有 elapsed 的轮次）、`score`（`overall_score`）、`speedup`（`avg_speedup`），并按报告
  `timestamp`（UTC）锚定横轴。**官方序列优先于 4.2 手写节点与 4.1 合成的两点**，多 case 算子因此
  不会再退化成“仅基线+交付两点”；只有没有 `*final_eval*.json` 时才回退到 `*eval*.json`，再回退到 4.2 文本。
  原始官方序列会保留真实回落（如某轮总分低于前一轮），不做人工精选。
- **合成趋势只用于单 case**：多 case 算子没有单值耗时；若既无官方逐轮报告、4.2 也没有逐轮耗时，
  不再用 4.1 的基线/交付合成“两点趋势”（`prune_multi_case_synthetic_latency` 会移除），
  改画总分趋势或仅保留逐 case 性能卡片。

当前 `parse_optims_table()` 已内置以下容错：
- 表格前无空行 → 仍可解析
- 首列 `#N` → 自动归一化为 `N`
- 首列 `—` / `-` → 跳过（占位行）
- Markdown 加粗 `**text**` → 自动去除
- 只有 5 列（旧格式，无时间列）→ 时间字段为 `None`，表格时间列显示 `-`

子代理撰写 `report_body.md` 时，务必按 `{SKILL_DIR}/../pypto-session-dfx-report/templates/report-body-template.md` 中的 4.4/4.5 硬性格式输出，且数据行首列必须为纯数字。

---

## 看板内容（算子详情页 — 两级章节）

| 章节层级 | 区块 | 数据来源 | 展示方式 |
|------|------|----------|----------|
| **一级** | 算子概要 | operator + report_links | 卡片式 key-value，左右分栏高度平衡（描述/公式/参数/环境/验证 + **开发大模型**；**性能目标/性能验证不在概要重复**，统一放性能页的逐 case 目标/交付 + **整任务合计耗时/token** + **最终产物** py/md 运行时 fetch 后页内查看 + **断裂点报告** / **DFX 报告** 两项属性——均位于**左分栏**且**挨在一起**，md 运行时 fetch 后页内 modal 查看） |
| 二级 | 耗时与Token分析 | task.stages / nodes | 顶部汇总卡（`#att-summary`，与下方图表区留有间距）+ 横向条形图 + Token 堆叠条 + 明细表（含合计行）；总耗时以"xx时xx分xx秒"展示（附秒数） |
| 二级 | 断裂点分析 | task.agents + task.fracture_points + 机械归属 | **与 Agent 泳道同源的并发槽时间轴**（主 agent + 5 槽，阈值/缩放一致）：每条 = 浅色整段 + 深色活跃段；断裂点按**机械归属**（发生时间落在哪个 agent 会话窗内，优先最具体子 agent）画在对应小槽内，**竖线占满槽高、不跨全图**；「显示断裂点」开关打开后**加宽每条并发槽**（22px→32px）并显示 `FP-xx` 编号（按时间错行）；另有「按 agent 展开/收起为并发槽」开关，展开后每个 subagent 一条道，可直接看出断裂点属于哪个 subagent；阈值按钮与 Agent 泳道共用同一套样式；悬停卡片/标记双向高亮、归属筛选 chips 淡化非当前组；点击卡片/标记→fetch 报告 md 后 modal 定位章节 |
| 二级 | 性能分析 | performance（含 `cases` / `case_summary`） | **相对性能**（目标耗时÷**交付平均值**，保留 2 位小数，大号数字 + ≥1 绿 / ≥0.8 黄 / <0.8 红高亮，`#perf-rel`）+ 目标/基线/交付（**交付 = 4.4 之外 min/max 合并后的平均值**，单条 meter，可选副标"平均 x–y"）meter + **趋势折线（多指标：耗时/官方总分/加速比/HAP；优先解析 report_body 4.2，支持 us/µs/μs、多 case 值取均值、入口/最终分行、`+N min` 锚点；4.2 缺耗时序列时：单 case 用 4.1 基线/交付生成 2 点“合成趋势”，多 case 优先用官方逐轮报告、否则不合成耗时；指标均缺则图内显示“无趋势数据”；多指标时图上方提供切换 chips，主指标自动选择：显式耗时 > 官方总分 > 合成耗时）（横轴 = 相对任务启动时间（分钟），**自首个结点对应时间起绘**（不保留 0 点～首结点之间的空白），刻度为纯分钟数、不带正负号，横轴在图表下方注明为「相对任务启动时间（分钟）」；各优化结点按结束时间对齐，结点标签 `#N` 与 4.4 表逐项对应；**折线下方阴影自第一个结点起绘至末结点**；无结束时间时降级为序号轴）** + 优化表（已采纳 7 列 / 已失败 6 列，**时间列为相对任务启动的分钟数（纯数字 + 分）**，悬停显示绝对时间）+ 瓶颈（已失败优化默认展开）；**多 case 算子显示“逐 case 性能”卡片**：达标数、平均/聚合加速比、平均 HAP + 逐 case 横向柱状图（绿=≤baseline、红=未达、虚线=1.0×）+ 明细表（T_base/T_cand/T_hw/speedup/HAP/精度）；上方聚合 meter 明确标注“N case 平均参考”，避免把单一目标当成全部 case 的目标 |
| 二级 | Agent 泳道 | task.agents / bridges | **cannbot-insight AgentCallGraph 1:1 移植**：**休眠阈值** 1/5/15/30min 预设（单 turn 最多算阈值活跃、相邻活跃间隔 >阈值判休眠，前端重聚类；活跃区间来自**每条 assistant message 的真实 created→completed**，机械口径与 insight 一致）；**缩放** 1–64×（按钮 + Ctrl/⌘ 滚轮，横向滚动平移，缩放保持视口中心）；泳道默认 = 主 agent 一条 + 5 条并发槽（按开始时间装槽、重叠再分轨），点「按 agent 展开」切换为**每个 agent 一条道**（保留阈值/缩放/虚实），再点「收起为并发槽」还原；每条 = **浅色整段 turns 跨度（含休眠）+ 深色活跃段**（error 桥半透明）；悬停 tooltip（max/total token、时长、起止、工具、模型、泳道）；点击泳道条跳到 Turns 并展开对应子 agent。工具/推理事件级旧泳道收进 `<details>` 折叠区（保留缩放、选中、DFX 定位）。 |
| 二级 | Turns（独立页面） | task.turns / agent_turns / bridges | **cannbot-insight TurnTimeline 移植**：**每个 message 一个 turn**（user / assistant，与 insight 的 Turn 口径一致，非 user→assistant 合并）；纵向 turn 卡片（角色徽章 / 工具数 / 子 agent / 偏移时间 / Token）；分派了子 agent 的 turn 内联可展开橙色子 agent 泳道（逐 turn 可点）；文本搜索 + 有工具/有错误/有子 agent 过滤 + `#turn` 跳转。 |
| 二级 | 执行轨迹（折叠） | task.exec_records | 泳道图：agent 分泳道、矩形=耗时、颜色=类别（各类型色相区分，**推理/思考=醒目金色**）；**工具调用间的推理/思考等具备耗时的事件全量绘制**（不留空档）；右上角 **DFX 报告链接**（页内 modal，md 运行时 fetch）；悬停矩形 tooltip **可光标选中**，含**毫秒级触发时间 + 原始 epoch 时间戳**、**推理/思考事件的中文叙事总结**（≤9行，连贯说明该事件正在做什么→现状（用例/基线·目标·差距）→已采纳回退→正在分析的瓶颈→**接下来将做什么**→涉及文件，逐事件不同）与**截断说明**（≤约20行、省略号；完整信息见 DFX 报告，报告不截断）；**点击矩形选中**→仅青色高亮（无固定提示框）+「在 DFX 报告中定位」**跳转报告对应事件行**，**缩放以选中矩形为中心** |

综合首页区块：运行汇总统计卡 + 算子一览表（**末列含"相对性能"** = 目标耗时÷交付耗时，保留 2 位小数）+ 全局报告链接（点击时 fetch md，页内 modal 查看）+ 算子卡片网格。
各算子页（共享 `operators/index.html`）顶部提供**"返回首页"**按钮（`../index.html`）。
首页与算子页头部右上角均提供**深色/浅色模式切换按钮**（默认深色，浅色复用同一套浅色配色）。

## JSON Schema 稳定性约定

- `dashboard_data.json` 的 `schema_version` 固定 `"1.0.0"`（`report_links`、`artifacts`
  为可选顶层键，validate 通过）。**禁止 `report_contents` 键**，**artifacts 不含 `content`**
  ——md / 产物文件一律运行时 fetch。
- `data/index_data.json` 的 `schema_version` 固定 `"1.0.0"`，顶层键
  `schema_version/generated_at/summary/operators/global_links`（`global_links[]` 仅含 label/url，
  md 内容不内嵌）。
- Token 键固定 `total/input/output/reasoning/cache_read`。
- 时间一律 `ms` epoch（UTC+8 换算），同时保留可读字符串。
- 见 `references/data-schema.md` 获取完整字段字典。

## 参考文档

- 数据字典与字段说明：`references/data-schema.md`（断裂点归属 agent：`agent` / `agent_id` / `agent_kind` / `agent_role`，聚合 `task.fracture_by_agent`）
- **Markdown 安全渲染（两个模板共用同一份实现）**：报告 / 会话内容属于外部输入——围栏代码块按原文
  转义显示（不解析成元素），链接只放行相对路径与 `http/https/mailto`（`javascript:`、`data:` 等丢弃只留文字）；
  `tests/test_md_safety.js` 断言两个模板的渲染实现逐字一致且 payload 不会被执行。
- 共享算子详情页模板：`templates/dashboard.html`（读 `?op=` 动态 fetch JSON/报告/产物 + 报告链接页内 md 查看 + 断裂点章节跳转 + 返回首页 + **右上角深色/浅色切换（默认深色）**，不内嵌数据）
- 综合首页模板：`templates/index.html`（fetch data/index_data.json + 全局报告页内 md 查看 + **右上角深色/浅色切换（默认深色）**，不内嵌数据）
- 生成脚本：`scripts/generate_dashboard_data.py`（断裂点编号兼容 `FP-01` / `FP-A01-3`；报告文件名兼容整对话单份与 `attempt_NN`；解析并归一化归属 agent；不内嵌 md/产物内容）
- 自适应计划脚本：`scripts/plan_pipeline.py`（探测输入并给出 script/subagent 步骤）
- opencode DB 导入脚本：`scripts/import_opencode_db.py`（root session + 子 agent → root_full.json）
- 自适应流水线与子代理提示词：`references/adaptive-pipeline.md`
- 优化来源注入脚本：`scripts/attach_opt_sources.py`（从优化台账按轮次号注入 `source`，供详情页「来源」列与点击弹窗使用）
- 校验脚本：`scripts/validate_dashboard_data.py`（禁止 `report_contents` / artifacts `content`）
- 算子页脚本：`scripts/generate_operator_page.py`（生成 3 个独立页面 `operators/index.html` / `turns.html` / `context.html`，注入 `window.__PAGE__` 只渲染本页，顶部导航互通）
- 首页聚合脚本：`scripts/generate_index_page.py`
- 离线目录导出：`scripts/export_offline_site.py`（保留目录页/Turns/Context 多页结构，内嵌数据 + fetch shim，支持 file:// 打开与 zip 打包；只打包被引用资产，`--ops` 子集导出会用包内算子重算 `index_data.json` 并省略跨算子全局报告；输出目录用唯一临时目录 + 原子替换，绝不删非本工具产物）
- 会话转录渲染：`scripts/render_session_md.py`（`root_full.json` → detector 约定的 `root_full.md`，DB 路径做断裂点取证的前置步骤）
- 共享 Markdown 渲染：`templates/mdrender.js`（转义 / 链接白名单 / 相对链接基准的**唯一实现**，由两个页面生成器内联注入）
- 离线单文件导出：`scripts/export_standalone.py`（所有内容塞进一个 HTML，适合只发一个文件）
- 无头渲染测试：`tests/test_dashboard.js`（共享算子页；URL 感知 fetch shim，模拟动态加载，含主题切换断言）
- 无头渲染测试：`tests/test_index_page.js`（综合首页；fetch shim + 全局报告 modal + 主题切换断言）
- 边缘用例单元测试：`tests/test_generate_dashboard_data.py`、`tests/test_attach_opt_sources.py`（KB 引用解析 / 凭据剥离 / 同名记录隔离）、`tests/test_plan_pipeline.py`（自适应计划：步骤可执行、levelN 发现、fast 不派 subagent、同名算子输出隔离）、`tests/test_export_offline_site.py`（导出安全与范围）、`tests/test_review_fixes.py` 与 `tests/test_review_round2.py`（评审意见逐条回归）

## 上游依赖 skill

- `pypto-session-dfx-report`：DFX 提取（`extract_dfx.py`）与组装（`assemble_report.py`）、正文模板。
- `pypto-fracture-point-detector`：单算子断裂点分析方法论与报告模板。
- `pypto-benchmark-fracture-aggregator`：断裂点综合汇总方法论。

---

## 扩展观测（accuracy / phase_split / session_stats / turns / context / target / 多页面）

> 本节约定的字段与页面已由 `scripts/*.py` 实现；按下方命令可直接复现同样结果。

### 1. 独立页面 + 顶部导航

`generate_operator_page.py` 从同一模板生成 3 个页面（每个页面注入 `window.__PAGE__`，只渲染本页；导航链接自动带 `?op=`）：

- `operators/index.html` — 概览（算子概要 / 耗时与Token / 阶段拆分 / 精度分析 / 断裂点时间轴 / 性能 / **Agent 泳道** + 折叠的事件级执行轨迹）
- `operators/turns.html` — Turns（逐 turn 表 + 详情；下方"事件检索"支持关键词与类型过滤）
- `operators/context.html` — Context（上下文增长曲线 + 压缩点 + 逐 turn + 输入构成）

### 2. 新增数据块（详见 `references/data-schema.md`）

| 块 | 内容 | 来源 |
|----|------|------|
| `accuracy` | 精度标准、逐 case 阈值/MERE/MARE/max_abs/mismatch/passed；页面表格默认折叠、按 case 编号升序 | `result.json.source_operator_dir/official_report/*.json` + `cases/cases.csv` |
| `phase_split` | 功能实现 / 性能优化的墙钟、活跃、Token | 分界=首个含 `overall_score` 的官方结果；`result.json.impl_phase_end` 可覆盖 |
| `session_stats` | user_turns / assistant_turns / compactions / parts（全对话） | `pypto_sessions/attempt_*/root_full.json` |
| `task.turns[]` / `task.agent_turns{}` | **逐 message** turn（user/assistant）：tokens(含 cache_write)、context、tool_calls(args/result/error/is_error)、skill_events、errors、dispatches、compaction、reasoning；`agent_turns` 为各子 agent 会话的逐 message turn | 同上 |
| `task.context_series[]` | Context 曲线点（含 `estimated`）；**无 LLM 调用的 turn 沿用上一 turn 上下文，曲线不归零**，仅压缩造成真实下降 | 同上 |
| `performance.target` | `{specified, kind(relative\|absolute\|null), ratio, value_us, desc, source}` | `result.json` |

### 3. 可复现所需的输入（写入 `result.json`）

- `source_operator_dir`：原始算子包路径（用于定位 `official_report/` 与 `cases/cases.csv`）
- `perf_task_start`：任务启动时刻（性能时间轴 0 点）
- `perf_target_speedup` + `perf_target_source: "prompt"` + `perf_target_desc`：**提示词给出的相对目标**（如 `≥1.0× baseline`）
  - 若无目标：不写这些字段，`performance.target.specified=false`，页面不绘制目标线/不显示目标结论
- 可选 `impl_phase_end`：覆盖功能实现/性能优化分界

### 4. 真实性约束

- 只展示真实目标与基线；**没有目标就不写目标**。
- 上下文窗口上限未提供时 `context_window_pct=null`，不臆造百分比。
- Context 曲线：只有用户消息、无本 turn LLM 调用的 turn，`context_input` **沿用上一 turn** 并标记 `context_estimated=true`（页面显示 `≈`/空心点），**不允许掉到 0**；压缩造成的下降是真实值，保留并在曲线上标注。
- 精度阈值/误差必须来自官方评测 JSON，缺失则 `accuracy.available=false`。

### 5. 一次跑完（命令）

```bash
SKILL_DIR=<本 skill 目录>
python3 "$SKILL_DIR/../pypto-session-dfx-report/scripts/extract_dfx.py" <op_dir>
# 编写 dfx/report_body.md：4.4 为 7 列、4.5 为 6 列（含开始/结束时间）
python3 "$SKILL_DIR/../pypto-session-dfx-report/scripts/assemble_report.py" <op_dir>
python3 "$SKILL_DIR/scripts/generate_dashboard_data.py" <op_dir> \
    --out <project_root>/operators/<op>/dashboard_data.json --custom <custom_dir>
python3 "$SKILL_DIR/scripts/validate_dashboard_data.py" <project_root>/operators/<op>/dashboard_data.json
python3 "$SKILL_DIR/scripts/generate_operator_page.py" <project_root>
python3 "$SKILL_DIR/scripts/generate_index_page.py" <project_root>
```
