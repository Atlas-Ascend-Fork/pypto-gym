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
/* Review #4 / R2-20 / R2-16: one shared, safe Markdown renderer for both pages.
 *
 * Checks
 *   1. neither template carries its own copy any more — both reference
 *      templates/mdrender.js, and the generators inline it into shipped pages;
 *   2. escaping: fenced code and inline HTML are shown as text, never parsed;
 *   3. links: only relative / http(s) / mailto survive, javascript: and data:
 *      are dropped but keep their text;
 *   4. relative links resolve against the directory of the md being displayed.
 *
 * run: JSDOM_PATH=/path/to/node_modules node tests/test_md_safety.js
 */
const fs = require("fs");
const vm = require("vm");
const path = require("path");
const { execFileSync } = require("child_process");
const os = require("os");

const jsdomPath = process.env.JSDOM_PATH || path.join(process.cwd(), "node_modules");
const { JSDOM } = require(path.join(jsdomPath, "jsdom"));

const HERE = __dirname;
const SKILL = path.join(HERE, "..");
const SHARED = path.join(SKILL, "templates", "mdrender.js");
const TEMPLATES = [path.join(SKILL, "templates", "dashboard.html"),
                   path.join(SKILL, "templates", "index.html")];

const checks = [];
const ok = (name, cond) => checks.push([name, !!cond]);

const shared = fs.readFileSync(SHARED, "utf8");

// ---- 1. single implementation, referenced by both templates -----------------
for (const tpl of TEMPLATES) {
  const html = fs.readFileSync(tpl, "utf8");
  const name = path.basename(tpl);
  ok(`${name} references the shared renderer`, html.includes('<script src="mdrender.js"></script>'));
  ok(`${name} has no local mdRender copy`, !/function mdRender\(md\)\s*\{/.test(html));
  ok(`${name} has no local mdEscape copy`, !/function mdEscape\(s\)\s*\{/.test(html));
  ok(`${name} has no local mdSafeUrl copy`, !/function mdSafeUrl\(u\)\s*\{/.test(html));
}
ok("shared renderer escapes fenced code", /mdEscape\(inFence\.buf\.join/.test(shared));
ok("shared renderer has a link allowlist", /function mdSafeUrl/.test(shared)
   && /https?:|mailto:/i.test(shared));

// ---- 2/3/4. behaviour -------------------------------------------------------
const PAYLOAD = [
  "# 报告",
  "",
  "```html",
  '<img src=x onerror="window.__PWNED__=1">',
  "<script>window.__PWNED2__=1<\/script>",
  "```",
  "",
  "普通段落 <b onmouseover=alert(1)>bold</b>",
  "",
  "[点我](javascript:alert(1))",
  "[数据](data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==)",
  "[正常](https://gitcode.com/cann/pypto-gym)",
  "[同级](./MLA_fracture.md)",
  "[跨目录](../dfx/MLA_dfx_report.md)",
  "[邮件](mailto:a@b.com)",
  "[锚点](#h3)",
].join("\n");

const dom = new JSDOM("<!doctype html><html><body></body></html>",
                      { runScripts: "outside-only", pretendToBeVisual: true, url: "http://localhost/" });
const w = dom.window;
vm.runInContext(shared + "\n;window.__api = {mdRender, mdBaseOf, mdSafeUrl, mdResolveBase};",
                dom.getInternalVMContext(), { filename: "mdrender.js" });
const api = w.__api;
const out = api.mdRender(PAYLOAD, { base: "reports/fracture-points", fpChips: true, evtAnchors: true });

ok("no live <img> from fenced html", !/<img/i.test(out));
ok("no live <script> from fenced html", !/<script/i.test(out));
ok("fenced payload shown as text", out.includes("&lt;img src=x onerror="));
ok("inline html escaped", !/<b onmouseover/i.test(out) && out.includes("&lt;b onmouseover"));
ok("javascript: link dropped", !/javascript:/i.test(out));
ok("data: link dropped", !/data:text\/html/i.test(out));
ok("dropped links keep their text", out.includes("点我") && out.includes("数据")
   && !/<a[^>]*>\s*点我/.test(out));
ok("https link kept", /href="https:\/\/gitcode\.com\/cann\/pypto-gym"/.test(out));
ok("mailto kept", /href="mailto:a@b\.com"/.test(out));
ok("fragment-only link kept", /href="#h3"/.test(out));
// R2-16: relative links resolve against the displayed md's own directory
ok("./x.md resolves against md dir", /href="reports\/fracture-points\/MLA_fracture\.md"/.test(out));
ok("../x.md resolves against md dir", /href="reports\/dfx\/MLA_dfx_report\.md"/.test(out));
ok("mdBaseOf gives the md directory", api.mdBaseOf("reports/fracture-points/README.md") === "reports/fracture-points");
ok("mdSafeUrl rejects javascript:", api.mdSafeUrl("javascript:alert(1)") === "");
ok("mdSafeUrl rejects protocol-relative", api.mdSafeUrl("//evil.com/x") === "");

// nothing executes when the rendered html is inserted
const holder = w.document.createElement("div");
holder.innerHTML = out;
ok("nothing executed on insert", w.__PWNED__ === undefined && w.__PWNED2__ === undefined);
ok("no element nodes from the fence", holder.querySelectorAll("img,script").length === 0);
w.close();

// ---- generators inline the shared renderer ---------------------------------
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "mdinline_"));
try {
  const opDir = path.join(tmp, "operators", "OpM");
  fs.mkdirSync(opDir, { recursive: true });
  fs.writeFileSync(path.join(opDir, "dashboard_data.json"), JSON.stringify({
    schema_version: "1.0.0", generated_at: "2026-01-01 00:00:00",
    meta: { op_name: "OpM", conversation_available: true, warnings: [] },
    operator: { name: "OpM" }, performance: { trend: [], trends: [], adopted_optims: [], failed_optims: [], bottlenecks: [] },
    task: { id: "t", sessions: 0, wall_sec: 0, tokens: {}, stages: [], nodes: [], exec_records: [],
            fracture_points: [], tool_calls: { total: 0, error: 0 }, turns: [], agent_turns: {}, agents: [], bridges: [] },
    accuracy: { available: false, cases: [], summary: {} }, phase_split: { available: false },
    session_stats: { total: {}, per_attempt: {} }, report_links: { fracture: [], dfx: "" },
    modules: { enabled: ["overview", "metrics", "conversation"], preset: "full" },
  }));
  const PY = process.env.PYTHON || "python3";
  execFileSync(PY, [path.join(SKILL, "scripts", "generate_operator_page.py"), tmp]);
  execFileSync(PY, [path.join(SKILL, "scripts", "generate_index_page.py"), tmp,
                    "--no-operator-page"]);
  for (const rel of ["operators/index.html", "index.html"]) {
    const html = fs.readFileSync(path.join(tmp, rel), "utf8");
    ok(`${rel} inlines the shared renderer`, html.includes("function mdSafeUrl(u)"));
    ok(`${rel} keeps no external mdrender.js reference`, !html.includes('src="mdrender.js"'));
  }
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}

let failed = 0;
for (const [name, pass] of checks) {
  console.log(`${pass ? "ok  " : "FAIL"}: ${name}`);
  if (!pass) failed++;
}
console.log(failed ? `${failed} CHECKS FAILED` : "ALL CHECKS PASSED");
process.exit(failed ? 1 : 0);
