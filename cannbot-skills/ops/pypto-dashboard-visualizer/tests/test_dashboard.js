/*
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
/* Headless render test for the PyPTO dashboard (shared operator page).
 * Loads templates/dashboard.html into jsdom with ?op=<op>, serves the operator
 * JSON / report markdown / artifact content via a URL-aware fetch shim, then
 * asserts each section rendered with expected content.
 *
 * jsdom is not vendored: run from a dir where jsdom is installed, or pass it via
 * NODE_PATH=/path/to/node_modules or JSDOM_PATH=/path/to/jsdom.
 *   npm install jsdom   (once)
 */
const fs = require("fs");
const vm = require("vm");
const path = require("path");

const jsdomPath = process.env.JSDOM_PATH || path.join(process.cwd(), "node_modules");
const { JSDOM } = require(path.join(jsdomPath, "jsdom"));

const htmlPath = process.argv[2];
const jsonPath = process.argv[3];

if (!htmlPath || !jsonPath) {
  console.error("usage: node test_dashboard.js <dashboard.html> <dashboard_data.json>");
  process.exit(2);
}

const html = fs.readFileSync(htmlPath, "utf8");
const data = JSON.parse(fs.readFileSync(jsonPath, "utf8"));
const OP = data.meta.op_name;

// Sample markdown returned for any report fetch (runtime dynamic loading).
const mdSample = "# 断裂点报告\n\n## 3. 优先修复列表\n\n" + ("正文内容 ".repeat(40));
const pySample = "def edge():\n    return 1\n";

// URL-aware fetch shim: dashboard JSON / reports md / custom artifacts.
function fetchShim(url) {
  const u = String(url);
  if (u.includes("dashboard_data.json")) return { ok: true, json: async () => data };
  if (u.includes("reports/")) return { ok: true, text: async () => mdSample };
  if (u.includes("custom/")) return { ok: true, text: async () => pySample };
  return { ok: false, status: 404, text: async () => "" };
}
global.fetch = fetchShim;

const dom = new JSDOM(html, {
  runScripts: "outside-only",
  pretendToBeVisual: true,
  url: `http://localhost/operators/index.html?op=${OP}`,
});
const { window } = dom;

// inject fetch shim into the window context (page script uses window.fetch)
window.fetch = fetchShim;
global.fetch = window.fetch;

// expose minimal getBoundingClientRect / scroll stuff
window.HTMLElement.prototype.getBoundingClientRect = function () {
  return { left: 0, top: 0, right: 800, bottom: 600, width: 800, height: 600 };
};
window.HTMLElement.prototype.scrollIntoView = function () {};
window.Event = window.Event;

const errors = [];
window.addEventListener("error", (e) => errors.push(e.message));

// run inline script (there is no embedded JSON block anymore)
const scripts = [...window.document.querySelectorAll("script")];
for (const s of scripts) {
  if (s.type === "application/json") continue;
  // templates reference the shared renderer as <script src="mdrender.js">;
  // generated pages inline it, so handle both
  let code = s.textContent;
  if (!code.trim() && (s.getAttribute("src") || "").endsWith("mdrender.js")) {
    code = fs.readFileSync(path.join(__dirname, "..", "templates", "mdrender.js"), "utf8");
  }
  if (!code.trim()) continue;
  try {
    vm.runInContext(code, dom.getInternalVMContext(), { filename: "dashboard-inline.js" });
  } catch (e) {
    errors.push("script eval error: " + e.message);
  }
}

const sleep = ms => new Promise(r => setTimeout(r, ms));

// wait for async boot()
setTimeout(async () => {
  const doc = window.document;
  const checks = [];

  const g = (sel) => doc.querySelector(sel);
  const has = (sel) => !!g(sel);

  checks.push(["header title", has("#h1-title") && g("#h1-title").textContent.includes(data.operator.name)]);
  checks.push(["badges", has("#h1-badges .badge")]);
  checks.push(["op name", g("#op-name") && g("#op-name").textContent === data.operator.name]);
  checks.push(["op formula", g("#op-formula") && g("#op-formula").textContent.length > 0]);
  checks.push(["op env", g("#op-env") && g("#op-env").textContent.includes("CANN")]);
  // attempts 概念已移除：整任务 / 整对话单一视图，DOM 中不再有 attempt 切换区
  checks.push(["attempt switcher removed", !g("#sec-attempt")]);
  // section renames + level-1/2 hierarchy (requirements 4 & 3)
  const allTitles = [...doc.querySelectorAll(".sec-title")].map(t => t.textContent);
  checks.push(["sec 算子概要", allTitles.some(t => t.includes("算子概要"))]);
  checks.push(["sec 耗时与Token分析", allTitles.some(t => t.includes("耗时与Token分析"))]);
  checks.push(["sec 断裂点分析", allTitles.some(t => t.includes("断裂点分析"))]);
  checks.push(["sec 性能分析", allTitles.some(t => t.includes("性能分析"))]);
  // 一级章节：算子概要 更大字号；其他为二级（保持原字号）
  const l1Titles = [...doc.querySelectorAll(".sec-title.sec-title-l1")].map(t => t.textContent);
  checks.push(["one level-1 title", l1Titles.length === 1]);
  checks.push(["l1 includes 算子概要", l1Titles.some(t => t.includes("算子概要"))]);
  const l1Font = parseFloat(window.getComputedStyle(doc.querySelector(".sec-title.sec-title-l1")).fontSize);
  const l2Font = parseFloat(window.getComputedStyle(doc.querySelectorAll(".sec-title")[2]).fontSize);
  checks.push(["l1 font > l2 font", l1Font > l2Font]);
  // L1 titles are simple — no blue divider line under them (requirement 1)
  const l1BorderStyle = window.getComputedStyle(doc.querySelector(".sec-title.sec-title-l1")).borderBottomStyle;
  checks.push(["l1 no divider line", l1BorderStyle === "none" || l1BorderStyle === ""]);

  // 整任务合并视图
  const att0 = data.task;
  // summary cards
  checks.push(["summary cards", doc.querySelectorAll("#att-summary .tok-card").length === 4]);
  // wall bars
  checks.push(["wall bars", doc.querySelectorAll("#bar-wall .bar-row").length === att0.stages.length]);
  // token bars
  const tokenRowCount = doc.querySelectorAll("#bar-token .bar-row").length;
  const expectPhaseRows = (data.phase_split && data.phase_split.available) ? 2 : att0.stages.length;
  checks.push(["token bars", tokenRowCount === expectPhaseRows]);
  // stage table rows (stages + total row)
  const stageRows = doc.querySelectorAll("#stage-table tbody tr");
  checks.push(["stage table rows", stageRows.length === att0.stages.length + 1]);
  checks.push(["stage table total", stageRows.length > 0 && stageRows[stageRows.length-1].classList.contains("total")]);
  // agent swimlane (cannbot-insight AgentCallGraph port): one span per agent
  checks.push(["agent swimlane spans", doc.querySelectorAll("#ag-lanes .ag-span-bg").length === att0.agents.length]);
  checks.push(["agent swimlane axis", doc.querySelectorAll("#ag-ticks .ag-tick").length >= 1]);
  checks.push(["agent swimlane legend", doc.querySelectorAll("#ag-legend .sw").length >= 1]);
  checks.push(["agent swimlane thresholds", doc.querySelectorAll("#ag-thresholds button").length === 4]);
  checks.push(["agent swimlane root lane", !!doc.querySelector('#ag-lanes .ag-lane[data-lane="__root"] .ag-span-bg')]);
  checks.push(["agent swimlane active segments", doc.querySelectorAll("#ag-lanes .ag-seg").length >= att0.agents.length]);
  checks.push(["agent swimlane zoom controls", !!doc.querySelector("#ag-zoom-in") && !!doc.querySelector("#ag-zoom-out") && !!doc.querySelector("#ag-zoom-fit")]);
  checks.push(["agent swimlane slot lanes", doc.querySelectorAll('#ag-lanes .ag-lane[data-lane^="slot-"]').length === 5]);
  if (att0.agents.length) {
    g("#ag-expand").click();
    checks.push(["agent swimlane expanded one-lane-per-agent", doc.querySelectorAll("#ag-lanes .ag-lane").length === att0.agents.length]);
    g("#ag-expand").click();
    checks.push(["agent swimlane collapsed back to slots", doc.querySelectorAll('#ag-lanes .ag-lane[data-lane^="slot-"]').length === 5]);
  }
  // insight-style turns timeline (root turns + inline subagent lanes)
  checks.push(["turn timeline cards", doc.querySelectorAll("#turn-timeline .tvturn").length === att0.turns.length]);
  if ((att0.bridges || []).length) {
    checks.push(["turn subagent lanes", doc.querySelectorAll("#turn-timeline .tv-lane").length >= 1]);
  }
  checks.push(["turn detail panel", !!doc.querySelector("#turn-detail")]);
  // fracture swimlane = agent swimlane (slots) + FP overlay
  checks.push(["fracture swimlane lanes", doc.querySelectorAll("#tl-wrap .ag-lane").length === 6]);
  checks.push(["fracture swimlane bars", doc.querySelectorAll("#tl-wrap .ag-span-bg").length === att0.agents.length]);
  checks.push(["fp markers hidden by default", doc.querySelectorAll("#tl-wrap .tl-fp").length === 0]);
  checks.push(["fp toggle exists", !!doc.querySelector("#fp-toggle")]);
  if (doc.querySelector("#fp-toggle")) {
    doc.querySelector("#fp-toggle").click();
    checks.push(["fp markers after toggle", doc.querySelectorAll("#tl-wrap .tl-fp[data-fp]").length === att0.fracture_points.length]);
    checks.push(["fp marker inside lane", doc.querySelectorAll("#tl-wrap .ag-lane .tl-fp").length === att0.fracture_points.length]);
    checks.push(["fp lane widened", parseInt(doc.querySelector("#tl-wrap .ag-lane").style.height, 10) > 22]);
    checks.push(["fp threshold buttons", doc.querySelectorAll("#fp-thresholds button").length === 4]);
    if (doc.querySelector("#fp-expand")) {
      doc.querySelector("#fp-expand").click();
      checks.push(["fp expanded one-lane-per-agent", doc.querySelectorAll("#tl-wrap .ag-lane").length === att0.agents.length]);
      checks.push(["fp markers follow owner lane", doc.querySelectorAll("#tl-wrap .ag-lane .tl-fp").length === att0.fracture_points.length]);
      doc.querySelector("#fp-expand").click();
      checks.push(["fp collapsed back to slots", doc.querySelectorAll("#tl-wrap .ag-lane").length === 6]);
    }
  }
  if (data.accuracy && data.accuracy.available) {
    const ad = doc.querySelector("#acc-details");
    checks.push(["accuracy details collapsed", !!ad && ad.open === false]);
    const ids = [...doc.querySelectorAll("#acc-table tbody tr td:first-child")].map(td => td.textContent.trim());
    const nums = ids.map(x => parseInt(x, 10));
    checks.push(["accuracy cases sorted", nums.length > 0 && nums.every((n, i) => i === 0 || n >= nums[i - 1])]);
    checks.push(["accuracy case count", doc.querySelector("#acc-count").textContent === String(ids.length)]);
  }
  // fracture list
  checks.push(["fracture cards", doc.querySelectorAll("#fp-list .fp-card").length === att0.fracture_points.length]);
  // fracture points are attributed to the owning agent (whole-conversation analysis):
  // one filter chip per agent group + "全部", one group header per chip, agent badge per card
  const fpAll = att0.fracture_points || [];
  const fpAgents = [...new Set(fpAll.map(fp => fp.agent_id || "unassigned"))];
  checks.push(["fp chips count", doc.querySelectorAll("#fp-filter .fp-chip").length === fpAgents.length + 1]);
  // no bulky per-agent group header rows: attribution lives on the card badge + chips
  checks.push(["no fp group header rows", doc.querySelectorAll("#fp-list .fp-group-head").length === 0]);
  checks.push(["fp agent badge per card", doc.querySelectorAll("#fp-list .fp-card .fp-agent").length === fpAll.length]);
  // 三类分档 + 五段证据链 + Issue 门禁（只有确认可提单的才出现链接）
  checks.push(["fp category badge per card", doc.querySelectorAll("#fp-list .fp-card .fp-cat").length === fpAll.length]);
  // 主维度：断裂点域（框架/工作流/其他）——本工具的目标
  checks.push(["fp domain badge per card", doc.querySelectorAll("#fp-list .fp-card .fp-dom").length === fpAll.length]);
  const domUniverse = ["框架", "工作流", "其他"].filter(k => fpAll.some(fp => (fp.domain || "其他") === k));
  checks.push(["fp domain chips", doc.querySelectorAll("#fp-filter-dom .fp-chip").length === domUniverse.length + 1]);
  const withEv = fpAll.filter(fp => (fp.evidence_chain || []).length);
  checks.push(["fp evidence blocks", doc.querySelectorAll("#fp-list .fp-evid").length === withEv.length]);
  // Issue 门禁三态（review #22）：只有"已提单 + 正式链接"才叫 Issue 链接，
  // 其余可点链接都是"资料链接"，且只在有状态标注时出现。
  const stateOf = fp => fp.issue_state || (fp.issue_ready ? "可提单" : ((fp.category || "") === "偶发" ? "待观察" : ""));
  const withBlock = fpAll.filter(stateOf);
  const expectedLinks = withBlock.reduce((n, fp) => n + ((fp.issue_link || fp.reference_link) ? 1 : 0), 0);
  const filedLinks = [...doc.querySelectorAll("#fp-list .fp-issue a")].filter(a => a.textContent === "Issue 链接");
  checks.push(["fp link count matches the tri-state gate", doc.querySelectorAll("#fp-list .fp-issue a").length === expectedLinks]);
  checks.push(["fp issue links only when formally filed",
    filedLinks.length === fpAll.filter(fp => fp.issue_state === "已提单" && fp.issue_link).length]);
  checks.push(["fp reference links are labelled 资料链接",
    [...doc.querySelectorAll("#fp-list .fp-issue a")].filter(a => a.textContent === "资料链接").length
      === withBlock.filter(fp => !fp.issue_link && fp.reference_link).length]);
  const catUniverse = ["缺陷", "缺失", "偶发"].filter(k => fpAll.some(fp => (fp.category || "未分档") === k));
  checks.push(["fp category chips", doc.querySelectorAll("#fp-filter-cat .fp-chip").length === (catUniverse.length ? catUniverse.length + 1 : 0)]);
  checks.push(["fp marker owner attr", doc.querySelectorAll("#tl-wrap .tl-fp[data-owner]").length === fpAll.length]);
  // back-home button — shared page lives at operators/index.html
  checks.push(["back home button", has(".back-home") && g(".back-home").getAttribute("href") === "../index.html"]);
  // theme toggle — top-right of the header, default dark, light re-renders themed SVG
  const tBtn = g("#theme-toggle");
  checks.push(["theme toggle exists", !!tBtn]);
  checks.push(["theme toggle in header actions", !!g(".header-actions #theme-toggle")]);
  checks.push(["default theme is dark", doc.documentElement.getAttribute("data-theme") === "dark"]);
  checks.push(["toggle shows current theme", !!tBtn && tBtn.textContent.includes("深色")]);
  const trendData = data.performance.trend || [];
  const darkPl = g("#trend-svg polyline");
  if (trendData.length) checks.push(["dark chart accent", !!darkPl && darkPl.getAttribute("stroke") === "#58a6ff"]);
  if (tBtn) {
    tBtn.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
    checks.push(["toggle switches to light", doc.documentElement.getAttribute("data-theme") === "light"]);
    checks.push(["toggle label after switch", tBtn.textContent.includes("浅色")]);
    const lightPl = g("#trend-svg polyline");
    if (trendData.length) checks.push(["light chart accent", !!lightPl && lightPl.getAttribute("stroke") === "#0969da"]);
    checks.push(["light re-renders timeline", doc.querySelectorAll("#tl-wrap .ag-lane").length === 6]);
    checks.push(["light re-renders swimlane", doc.querySelectorAll("#sl-svg rect").length > 0]);
    tBtn.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
    checks.push(["toggle switches back to dark", doc.documentElement.getAttribute("data-theme") === "dark"]);
    const backPl = g("#trend-svg polyline");
    if (trendData.length) checks.push(["dark chart accent restored", !!backPl && backPl.getAttribute("stroke") === "#58a6ff"]);
  }
  // operator info additions: model / totals / artifacts (requirements 3 & 5)
  checks.push(["op model", g("#op-model") && g("#op-model").textContent.length > 0]);
  checks.push(["op total time", g("#op-totaltime") && g("#op-totaltime").textContent !== ""]);
  checks.push(["op total tokens", g("#op-totaltok") && g("#op-totaltok").textContent !== ""]);
  const art = data.artifacts || [];
  const artLinks = doc.querySelectorAll("#op-deli .artifact-link");
  checks.push(["artifact links", art.length ? artLinks.length === art.length : artLinks.length === 0]);
  // workaround time shown prominently on fracture cards (requirement 2)
  const withWorkaround = att0.fracture_points.filter(fp => fp.workaround);
  checks.push(["fp workaround shown", doc.querySelectorAll("#fp-list .fp-card .fp-work").length === withWorkaround.length]);
  // hover-highlight wiring: markers & cards both carry data-fp (requirement 2)
  const markerFps = [...doc.querySelectorAll("#tl-wrap .tl-fp[data-fp]")].map(m => m.getAttribute("data-fp"));
  const cardFps = [...doc.querySelectorAll("#fp-list .fp-card[data-fp]")].map(c => c.getAttribute("data-fp"));
  const fpCount = att0.fracture_points.length;
  checks.push(["fp marker data-fp", fpCount ? markerFps.length === fpCount : markerFps.length === 0]);
  checks.push(["fp card data-fp", cardFps.length === fpCount]);
  if (fpCount) {
    const firstCard = doc.querySelector(`#fp-list .fp-card[data-fp="${cardFps[0]}"]`);
    firstCard.dispatchEvent(new window.MouseEvent("mouseenter", { bubbles: true }));
    checks.push(["fp highlight marker", !!doc.querySelector(`#tl-wrap .tl-fp[data-fp="${cardFps[0]}"].hl`)]);
    checks.push(["fp highlight card", !!doc.querySelector(`#fp-list .fp-card[data-fp="${cardFps[0]}"].hl`)]);
    firstCard.dispatchEvent(new window.MouseEvent("mouseleave", { bubbles: true }));
  }
  // md viewer wiring (requirement 3/4): modal exists; report links are modal triggers
  checks.push(["md modal", has("#md-modal") && has("#md-modal-close")]);
  // 相关报告 split into two kv attributes inside 算子概要 (requirement 2)
  checks.push(["fp reports in operator", !!g("#sec-op #op-fp-reports") && g("#op-fp-reports").textContent !== ""]);
  checks.push(["dfx report in operator", !!g("#sec-op #op-dfx-reports") && g("#op-dfx-reports").textContent !== ""]);
  checks.push(["no standalone reports section", !doc.querySelector("#sec-links")]);
  // 执行轨迹章节提供 DFX 报告链接（跳转查看事件详细信息）
  checks.push(["trace dfx link exists", !!g("#sec-trace #trace-dfx-link")]);
  checks.push(["trace dfx link wired", g("#trace-dfx-link") && !!g("#trace-dfx-link").getAttribute("data-md-path")]);
  checks.push(["locate button exists", !!g("#sl-locate")]);
  // 提示窗可用光标选中（pointer-events:auto + user-select:text）
  const ttStyle = window.getComputedStyle(g("#tt"));
  checks.push(["tooltip cursor-selectable", ttStyle.pointerEvents === "auto" && ttStyle.userSelect === "text"]);
  // 提示窗"总结"项：仅推理/思考事件展示（中文要点 ≤5 行，在"说明"之前），其他事件不展示；
  // 且总结针对**当前事件**的说明生成——说明不同的推理事件，总结应逐事件不同（非笼统概括）
  (function(){
    const swimRects = [...doc.querySelectorAll("#sl-svg rect.sl-rect")];
    if (!swimRects.length) return;
    const att = data.task;
    let gotSum = false, noSumOnTool = false, hoverShown = false;
    const sumByDesc = new Map();   // desc -> summary 文本，验证逐事件不同
    let reasoned = 0;
    for (let k = 0; k < Math.min(swimRects.length, 400); k++) {
      const r = swimRects[k];
      r.dispatchEvent(new window.MouseEvent("mousemove", { clientX: 120, clientY: 120, bubbles: true }));
      const ttHtml = (g("#tt") && g("#tt").innerHTML) || "";
      if (ttHtml.indexOf("Agent") < 0) continue;
      if (!hoverShown) { checks.push(["tooltip shows on hover", true]); hoverShown = true; }
      const idx = parseInt(r.getAttribute("data-idx"), 10);
      const rec = att.exec_records[idx];
      const isReason = rec && rec.kind === "reasoning";
      if (isReason && /总结/.test(ttHtml) && /说明/.test(ttHtml)) {
        const m = ttHtml.match(/<span class="k">总结<\/span><span class="v">([\s\S]*?)<\/span>/);
        const sumTxt = m ? m[1].replace(/<[^>]+>/g, "").replace(/&[a-zA-Z0-9#]+;/g, " ") : "";
        if (!gotSum) {
          checks.push(["reasoning 总结 is Chinese", /[\u4e00-\u9fff]/.test(sumTxt)]);
          checks.push(["reasoning 总结 ≤9 lines", sumTxt.split("\n").length <= 9]);
          checks.push(["reasoning 总结 before 说明", ttHtml.indexOf("总结") < ttHtml.indexOf("说明")]);
          gotSum = true;
        }
        if (rec.desc && rec.desc.trim()) { sumByDesc.set(rec.desc, sumTxt); reasoned++; }
      }
      if (!isReason && ttHtml.indexOf("总结") < 0) noSumOnTool = true;
      if (gotSum && reasoned >= 3 && noSumOnTool) break;
    }
    // message 级会话导出（如 opencode DB 导入）不含 reasoning 事件，无从校验总结项：
    // 跳过而不是判失败；有 reasoning 事件的数据集仍必须逐事件生成总结。
    const hasReasoning = (att.exec_records || []).some(r => r && r.kind === "reasoning");
    if (hasReasoning) {
      checks.push(["reasoning has 总结 row", gotSum]);
    } else {
      checks.push(["reasoning 总结 skipped (源数据无 reasoning 事件)", true]);
    }
    checks.push(["non-reasoning has no 总结", noSumOnTool]);
    // 说明不同的推理事件，总结应逐事件不同（内容来自当前事件，而非对所有事件的笼统概括）
    if (sumByDesc.size >= 2) {
      const allSame = new Set(sumByDesc.values()).size === 1;
      checks.push(["reasoning 总结 per-event distinct", !allSame]);
    }
  })();
  // 两个报告均位于算子概要**左分栏**且挨在一起（相邻 kv 行）
  const cols = doc.querySelectorAll("#sec-op .cols2 > div");
  const fpCol = g("#op-fp-reports") ? g("#op-fp-reports").closest(".cols2 > div") : null;
  const dfxCol = g("#op-dfx-reports") ? g("#op-dfx-reports").closest(".cols2 > div") : null;
  checks.push(["reports same left column", !!fpCol && fpCol === dfxCol && fpCol === cols[0]]);
  if (fpCol) {
    // DFX 报告紧跟断裂点报告之后（相邻）
    const rows = [...fpCol.querySelectorAll(".kv")];
    const fpIdx = rows.findIndex(r => r.querySelector("#op-fp-reports"));
    const dfxIdx = rows.findIndex(r => r.querySelector("#op-dfx-reports"));
    checks.push(["dfx adjacent after fp", fpIdx >= 0 && dfxIdx === fpIdx + 1]);
  }
  checks.push(["report links wired", doc.querySelectorAll("#sec-op a[data-md-path]").length > 0]);
  // performance
  const hasPerf = data.performance.baseline_us != null || data.performance.final_us_min != null;
  // meter rows: at least 1 if any value (target) present; >=2 when tuning data exists
  const meterRows = doc.querySelectorAll("#perf-meter .meter-row").length;
  checks.push(["perf meter", hasPerf ? meterRows >= 2 : meterRows >= 1]);
  const pc = data.performance.cases || [];
  if (pc.length) {
    checks.push(["perf case table rows", doc.querySelectorAll("#perf-case-table tbody tr").length === pc.length]);
    checks.push(["perf case chart bars", doc.querySelectorAll("#perf-case-svg rect").length >= pc.length]);
    checks.push(["perf case summary cards", doc.querySelectorAll("#perf-case-summary .stat").length === 4]);
    checks.push(["perf case met summary", doc.querySelector("#perf-met").textContent.includes(`${data.performance.case_summary.met}/${pc.length}`)]);
  } else {
    checks.push(["perf case card hidden", doc.querySelector("#perf-case-card").style.display === "none"]);
  }
  checks.push(["trend svg circles", doc.querySelectorAll("#trend-svg circle").length >= data.performance.trend.length]);
  const trendSeries = data.performance.trends || [];
  if (trendSeries.length > 1) {
    const tabs = [...doc.querySelectorAll("#trend-metrics button")];
    checks.push(["trend metric tabs", tabs.length === trendSeries.length]);
    checks.push(["trend metric active", doc.querySelector("#trend-metrics button.on") != null]);
    if (tabs.length > 1) {
      tabs[1].click();
      const t2 = trendSeries[1];
      checks.push(["trend switch updates title", (doc.querySelector("#trend-title")?.textContent || "").includes(t2.label)]);
      checks.push(["trend switch redraws", doc.querySelectorAll("#trend-svg circle").length === (t2.points || []).length]);
      tabs[0].click();
    }
  }
  checks.push(["adopted table", doc.querySelectorAll("#adopted-table tbody tr").length === data.performance.adopted_optims.length]);
  checks.push(["failed table", doc.querySelectorAll("#failed-table tbody tr").length === data.performance.failed_optims.length]);
  // ---- performance section upgrades: merged 交付 average + time columns + trend time axis ----
  const meterLabels = [...doc.querySelectorAll("#perf-meter .meter-row .meter-lbl")].map(e => e.textContent.trim());
  checks.push(["delivery meter merged to one", meterLabels.filter(t => t.startsWith("交付")).length === 1]);
  checks.push(["delivery meter labelled 交付", meterLabels.includes("交付")]);
  checks.push(["no delivery min/max meters", !meterLabels.some(t => t.includes("(min)") || t.includes("(max)"))]);
  const avg = data.performance.final_us_avg;
  const shownDeliv = [...doc.querySelectorAll("#perf-meter .meter-row")].map(r => r.textContent).find(t => t.includes("交付")) || "";
  checks.push(["delivery meter shows average", avg == null ? true : shownDeliv.includes(String(Math.round(avg * 100) / 100).slice(0, 4)) || shownDeliv.includes(avg.toFixed(2))]);
  const aTh = doc.querySelectorAll("#adopted-table thead th").length;
  const aFirst = doc.querySelector("#adopted-table tbody tr");
  checks.push(["adopted table 8 cols (#/阶段/优化项/修改内容/收益/开始/结束/来源)", aTh === 8 && !!aFirst && aFirst.children.length === 8]);
  const fTh = doc.querySelectorAll("#failed-table thead th").length;
  const fFirst = doc.querySelector("#failed-table tbody tr");
  checks.push(["failed table 7 cols (#/阶段/尝试项/失败原因/开始/结束/来源)", fTh === 7 && !!fFirst && fFirst.children.length === 7]);
  checks.push(["optim source column present", [...doc.querySelectorAll("#adopted-table thead th,#failed-table thead th")].filter(t => t.textContent.trim() === "来源").length === 2]);
  const timeBase = g("#perf-time-base");
  checks.push(["perf time base hint", !!timeBase && timeBase.textContent.includes("任务启动")]);
  const adopedTimeCells = [...doc.querySelectorAll("#adopted-table tbody tr")].map(tr => tr.children[5].textContent.trim() + "|" + tr.children[6].textContent.trim());
  const expectedTimes = (data.performance.adopted_optims || []).map(r => (r.start_rel_min == null ? "-" : r.start_rel_min + " 分") + "|" + (r.end_rel_min == null ? "-" : r.end_rel_min + " 分"));
  checks.push(["adopted time cells are relative minutes", JSON.stringify(adopedTimeCells) === JSON.stringify(expectedTimes)]);
  checks.push(["relative minutes have no sign", !adopedTimeCells.some(t => t.split("|").some(v => v.startsWith("+")))]);
  const axis = g("#trend-svg").getAttribute("data-axis");
  const trendArr = data.performance.trend || [];
  const anchored = trendArr.filter(t => t.anchor_ms != null).length;
  checks.push(["trend axis mode", axis === (trendArr.length && anchored >= 2 ? "time" : "index")]);
  if (axis === "time") {
    const tags = [...doc.querySelectorAll("#trend-svg text")].map(t => t.textContent);
    const want = trendArr.filter(t => t.idx != null).map(t => "#" + t.idx);
    checks.push(["trend points tagged #N (matches 已采纳优化)", want.every(w => tags.includes(w))]);
    checks.push(["no axis caption text", !tags.some(t => t.includes("横轴"))]);
    const xs = [...doc.querySelectorAll("#trend-svg circle")].map(c => parseFloat(c.getAttribute("cx")));
    const ascending = xs.every((v, i) => i === 0 || v >= xs[i - 1] - 0.01);
    checks.push(["trend x ordered by end time", ascending]);
    checks.push(["trend axis ticks have no sign", ![...doc.querySelectorAll("#trend-svg text")].some(t => /^\+\d+$/.test(t.textContent))]);
    // 横轴自第一个结点对应时间起绘（而非 0 点/任务启动）
    const tickNums = [...doc.querySelectorAll("#trend-svg text")].map(t => t.textContent).filter(s => /^\d+$/.test(s)).map(Number);
    const firstNodeMin = Math.round(trendArr[0].anchor_rel_min);
    checks.push(["time axis starts at first node (" + firstNodeMin + ")", tickNums.length > 0 && tickNums[0] === firstNodeMin]);
    checks.push(["time axis not forced to 0", firstNodeMin === 0 || tickNums[0] !== 0]);
  }
  // 时间轴/序号轴均不再输出"横轴：…"说明文字
  checks.push(["no trend axis description inside svg", ![...doc.querySelectorAll("#trend-svg text")].some(t => (t.textContent || "").includes("横轴"))]);
  const axisNote = doc.querySelector("#trend-axis-note");
  checks.push(["trend axis note names the x-axis", !!axisNote && axisNote.textContent.includes("横轴") && axisNote.textContent.includes("分钟")]);
  // 阴影区域应自第一个结点起绘（而非左侧 0 点/坐标轴起点）
  const trendPoly = g("#trend-svg polygon");
  const trendCircles = [...doc.querySelectorAll("#trend-svg circle")];
  if (trendPoly && trendCircles.length) {
    const polyPts = trendPoly.getAttribute("points").trim().split(/\s+/);
    const polyFirstX = parseFloat(polyPts[0].split(",")[0]);
    const firstCx = parseFloat(trendCircles[0].getAttribute("cx"));
    const lastCx = parseFloat(trendCircles[trendCircles.length - 1].getAttribute("cx"));
    checks.push(["trend area starts at first node", Math.abs(polyFirstX - firstCx) < 0.6]);
    checks.push(["trend area ends at last node", Math.abs(parseFloat(polyPts[polyPts.length - 1].split(",")[0]) - lastCx) < 0.6]);
  }
  checks.push(["bottlenecks", doc.querySelectorAll("#bottlenecks li").length === data.performance.bottlenecks.length]);
  // swimlane
  const svgEl = g("#sl-svg");
  const swimW = svgEl ? Number(svgEl.getAttribute("width")) : 0;
  checks.push(["swimlane svg", has("#sl-svg") && swimW > 100]);
  checks.push(["swimlane name col", doc.querySelectorAll("#sl-body .sl-name-cell").length > 0]);
  checks.push(["swimlane axis text", doc.querySelectorAll("#sl-svg text").length >= 5]);
  // SVG namespace check: elements must be in the SVG ns or browsers render nothing (black screen)
  const SVG_NS = "http://www.w3.org/2000/svg";
  const slRect = svgEl ? svgEl.querySelector("rect") : null;
  const trendPl = g("#trend-svg polyline");
  checks.push(["swimlane rect SVG ns", slRect ? slRect.namespaceURI === SVG_NS : false]);
  checks.push(["trend polyline SVG ns", data.performance.trend.length > 0 ? (trendPl ? trendPl.namespaceURI === SVG_NS : false) : true]);
  checks.push(["cat legend", doc.querySelectorAll("#cat-legend .lg").length > 0]);
  checks.push(["cat stats rows", doc.querySelectorAll("#cat-stats tbody tr").length >= 3]);
  // FP marker headroom: the FP toggle widens lanes so FP ids fit
  const fpLane = doc.querySelector("#tl-wrap .ag-lane");
  checks.push(["fp lane headroom", !!fpLane && parseInt(fpLane.style.height, 10) >= 30]);
  // swimlane rect selection (requirement 3): rects clickable, highlight only — NO pinned tooltip
  checks.push(["no pinned tooltip el", !has("#tt-pinned")]);
  const slRects = doc.querySelectorAll("#sl-svg .sl-rect");
  checks.push(["swim rects selectable", slRects.length > 0 && !!slRects[0].getAttribute("data-idx")]);
  // footer
  checks.push(["footer schema", g("#footer") && g("#footer").textContent.includes(data.schema_version)]);

  let failed = 0;
  for (const [name, ok] of checks) {
    if (!ok) { failed++; console.log("FAIL:", name); }
    else console.log("ok  :", name);
  }

  // ---- async interaction checks (md report viewer via runtime fetch) ----
  let mdOpened = false;
  if (slRects.length) {
    slRects[0].dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
    checks.push(["rect select highlights", !!g("#sl-svg rect.sel")]);
    checks.push(["rect select no tooltip", !has("#tt-pinned.open")]);
    checks.push(["locate enabled on select", g("#sl-locate") && g("#sl-locate").disabled === false]);
    // clicking a wired report link opens the modal after async fetch
    const firstMdLink = doc.querySelector("#sec-op a[data-md-path]");
    if (firstMdLink) {
      firstMdLink.click();
      await sleep(80);
      mdOpened = !!doc.querySelector("#md-modal.open");
      checks.push(["md modal opens on click (fetch)", mdOpened]);
      if (mdOpened) {
        const bodyTxt = doc.querySelector("#md-modal-body").textContent || "";
        checks.push(["md modal renders content", bodyTxt.length > 20]);
        doc.querySelector("#md-modal-close").click();
        checks.push(["md modal closes", !doc.querySelector("#md-modal.open")]);
      }
    }
    // 选中后"在 DFX 报告中定位"打开 DFX 报告 modal（md 运行时 fetch）
    const dfxPath = "reports/dfx/" + data.report_links.dfx;
    g("#sl-locate").click();
    await sleep(100);
    checks.push(["locate opens dfx modal", !!g("#md-modal.open")]);
    if (g("#md-modal.open")) {
      const evtRow = doc.querySelector('#md-modal-body tr[id^="evt-"]');
      checks.push(["dfx report has event anchors", !!evtRow]);
      g("#md-modal-close").click();
    }
    // clicking the same rect again deselects
    slRects[0].dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
    checks.push(["rect deselect clears highlight", !g("#sl-svg rect.sel")]);
    checks.push(["locate disabled on deselect", g("#sl-locate") && g("#sl-locate").disabled === true]);
  }

  if (errors.length) {
    console.log("\nJS ERRORS:");
    errors.forEach(e => console.log("  ", e));
    failed += errors.length;
  }

  // attempt tabs must not exist any more
  if (doc.querySelectorAll("#attempt-tabs .tab").length !== 0) failed++;

  console.log(failed === 0 ? "\nALL CHECKS PASSED" : `\n${failed} CHECKS FAILED`);
  process.exit(failed === 0 ? 0 : 1);
}, 500);
