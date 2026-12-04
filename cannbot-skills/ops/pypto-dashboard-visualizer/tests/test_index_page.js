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
/* Headless render test for the PyPTO benchmark dashboard INDEX page (index.html).
 *
 * Loads templates/index.html into jsdom with a URL-aware fetch shim that serves
 * data/index_data.json, then asserts the summary / table / cards / global report
 * links rendered and that the theme toggle works (default dark, top-right).
 *
 * jsdom is not vendored: run from a dir where jsdom is installed, or pass it via
 * NODE_PATH=/path/to/node_modules or JSDOM_PATH=/path/to/jsdom.
 *   npm install jsdom   (once)
 *
 * usage: node test_index_page.js <index.html> <index_data.json>
 */
const fs = require("fs");
const vm = require("vm");
const path = require("path");

const jsdomPath = process.env.JSDOM_PATH || path.join(process.cwd(), "node_modules");
const { JSDOM } = require(path.join(jsdomPath, "jsdom"));

const htmlPath = process.argv[2];
const jsonPath = process.argv[3];

if (!htmlPath || !jsonPath) {
  console.error("usage: node test_index_page.js <index.html> <index_data.json>");
  process.exit(2);
}

const html = fs.readFileSync(htmlPath, "utf8");
const index = JSON.parse(fs.readFileSync(jsonPath, "utf8"));

// URL-aware fetch shim: index data + report markdown (runtime dynamic loading).
const mdSample = "# 断裂点综合报告\n\n## 1. 前置说明\n\n" + ("正文内容 ".repeat(40));
function fetchShim(url) {
  const u = String(url);
  if (u.includes("index_data.json")) return { ok: true, json: async () => index };
  if (u.includes("reports/")) return { ok: true, text: async () => mdSample };
  return { ok: false, status: 404, text: async () => "" };
}
global.fetch = fetchShim;

const dom = new JSDOM(html, {
  runScripts: "outside-only",
  pretendToBeVisual: true,
  url: "http://localhost/index.html",
});
const { window } = dom;

window.fetch = fetchShim;
global.fetch = window.fetch;

window.HTMLElement.prototype.getBoundingClientRect = function () {
  return { left: 0, top: 0, right: 800, bottom: 600, width: 800, height: 600 };
};
window.HTMLElement.prototype.scrollIntoView = function () {};

const errors = [];
window.addEventListener("error", (e) => errors.push(e.message));

for (const s of [...window.document.querySelectorAll("script")]) {
  // shared renderer: <script src="mdrender.js"> in the template, inlined in pages
  let code = s.textContent;
  if (!code.trim() && (s.getAttribute("src") || "").endsWith("mdrender.js")) {
    code = fs.readFileSync(path.join(__dirname, "..", "templates", "mdrender.js"), "utf8");
  }
  if (!code.trim()) continue;
  try {
    vm.runInContext(code, dom.getInternalVMContext(), { filename: "index-inline.js" });
  } catch (e) {
    errors.push("script eval error: " + e.message);
  }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

setTimeout(async () => {
  const doc = window.document;
  const checks = [];
  const g = (sel) => doc.querySelector(sel);
  const has = (sel) => !!g(sel);

  checks.push(["h1 title", has(".header h1") && g(".header h1").textContent.includes("综合看板")]);
  checks.push(["subtitle", has("#h1-sub") && g("#h1-sub").textContent.length > 0]);
  checks.push(["stat cards", doc.querySelectorAll("#stats .stat").length >= 6]);
  checks.push(["summary table rows", doc.querySelectorAll("#summary-tbody tr").length === index.operators.length + 1]);
  checks.push(["summary total row", !!g("#summary-tbody tr.total")]);
  checks.push(["operator cards", doc.querySelectorAll("#op-grid .card").length === index.operators.length]);
  checks.push(["card operator name", has("#op-grid .card .mono")]);
  checks.push(["global report links", doc.querySelectorAll("#global-links a[data-md-url]").length === (index.global_links || []).length]);
  checks.push(["operator page links", doc.querySelectorAll('#op-grid a[href*="operators/index.html?op="]').length === index.operators.length]);
  checks.push(["footer", has("#footer") && g("#footer").textContent.includes(index.schema_version)]);
  // 相对性能 = 目标 ÷ 交付（交付为 4.4 min/max 合并后的平均值）
  const op0 = (index.operators || [])[0];
  if (op0 && op0.perf && op0.perf.target_us != null && op0.perf.final_us_avg != null) {
    const exp = (op0.perf.target_us / op0.perf.final_us_avg).toFixed(2);
    const relCells = [...doc.querySelectorAll("#summary-tbody tr")].map((tr) => tr.children.length ? tr.children[tr.children.length - 1].textContent.trim() : "");
    checks.push(["relative perf uses delivery average (" + exp + ")", relCells.includes(exp)]);
    const cardTxt = (g("#op-grid .card") || {}).textContent || "";
    checks.push(["card shows 交付 均值", cardTxt.includes("均值") || cardTxt.includes("交付")]);
  }

  // theme toggle — top-right, default dark
  const tBtn = g("#theme-toggle");
  checks.push(["theme toggle exists", !!tBtn]);
  checks.push(["theme toggle in header actions", !!g(".header-actions #theme-toggle")]);
  checks.push(["default theme is dark", doc.documentElement.getAttribute("data-theme") === "dark"]);
  checks.push(["toggle shows current theme", !!tBtn && tBtn.textContent.includes("深色")]);
  if (tBtn) {
    tBtn.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
    checks.push(["toggle switches to light", doc.documentElement.getAttribute("data-theme") === "light"]);
    checks.push(["toggle label after switch", tBtn.textContent.includes("浅色")]);
    tBtn.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
    checks.push(["toggle switches back to dark", doc.documentElement.getAttribute("data-theme") === "dark"]);
  }

  // global report link opens the in-page markdown modal (runtime fetch)
  const gl = doc.querySelector("#global-links a[data-md-url]");
  if (gl) {
    gl.click();
    await sleep(80);
    checks.push(["global report modal opens (fetch)", !!g("#md-modal.open")]);
    if (g("#md-modal.open")) {
      checks.push(["global report modal renders md", (g("#md-modal-body").textContent || "").length > 20]);
      g("#md-modal-close").click();
      checks.push(["global report modal closes", !g("#md-modal.open")]);
    }
  }

  if (errors.length) {
    console.log("\nJS ERRORS:");
    errors.forEach((e) => console.log("  ", e));
  }

  let failed = errors.length;
  for (const [name, ok] of checks) {
    if (!ok) { failed++; console.log("FAIL:", name); }
    else console.log("ok  :", name);
  }
  console.log(failed === 0 ? "\nALL CHECKS PASSED" : `\n${failed} CHECKS FAILED`);
  process.exit(failed === 0 ? 0 : 1);
}, 600);
