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
/* Shared Markdown renderer — ONE implementation for both dashboard pages.
 *
 * Why this file exists (review R2-20 / #4): the directory page and the operator
 * page each carried a byte-identical copy of the escaping / link / block renderer,
 * so a security fix had to be applied twice and a test had to prove they had not
 * drifted. The generators (generate_operator_page.py / generate_index_page.py)
 * inline this file verbatim into every page they write, so shipped pages stay
 * single static files with no extra request.
 *
 * Safety rules (review #4):
 *   - report/session markdown is EXTERNAL input: fenced code is escaped and shown
 *     verbatim, never parsed as HTML;
 *   - links only allow relative paths and http/https/mailto — javascript:, data:
 *     and protocol-relative URLs are dropped, keeping their text.
 *
 * Relative links (review R2-16) are resolved against the directory of the markdown
 * file being displayed (`opts.base`), so `./MLA_fracture.md` inside
 * reports/fracture-points/README.md points at reports/fracture-points/MLA_fracture.md
 * instead of the site root. Fragment-only links (#section) are left untouched so
 * in-document anchors keep working.
 */
var mdHeadingSeq = 0;   // var: stays reachable from the page script under any loader
function mdResetHeadingSeq(){ mdHeadingSeq = 0; }

function mdEscape(s){ return String(s==null?"":s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;"); }
function mdUnescape(s){ return String(s==null?"":s).replace(/&quot;/g,'"').replace(/&gt;/g,">").replace(/&lt;/g,"<").replace(/&amp;/g,"&"); }

function mdSafeUrl(u){
  const t = String(u==null?"":u).trim();
  if(!t) return "";
  if(/^(https?:|mailto:)/i.test(t)) return t;
  if(/^[a-z][a-z0-9+.\-]*:/i.test(t)) return "";   // javascript:, data:, vbscript: …
  if(t.startsWith("//")) return "";                 // protocol-relative
  return t;
}

/* join a relative href onto the directory of the markdown being displayed */
function mdResolveBase(base, url){
  const u = String(url||"");
  if(!u || u.startsWith("#")) return u;
  if(/^(https?:|mailto:)/i.test(u)) return u;
  const b = String(base||"").replace(/\/+$/,"");
  if(!b) return u.replace(/^\.\//,"");
  const stack = b.split("/");
  for(const seg of u.split("/")){
    if(!seg || seg === ".") continue;
    if(seg === "..") stack.pop();
    else stack.push(seg);
  }
  return stack.join("/");
}

function mdInline(s, base){
  // escape first, then apply inline rules on the escaped text
  s = mdEscape(s);
  s = s.replace(/`([^`]+)`/g, (m,c)=>`<code>${c}</code>`);
  s = s.replace(/\*\*([^*]+)\*\*/g, (m,c)=>`<b>${c}</b>`);
  s = s.replace(/\*([^*]+)\*/g, (m,c)=>`<i>${c}</i>`);
  s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (m,t,u)=>{
    const url = mdSafeUrl(mdUnescape(u));
    if(!url) return t;                              // unsafe scheme: keep text only
    return `<a href="${mdEscape(mdResolveBase(base, url))}" target="_blank" rel="noopener noreferrer">${t}</a>`;
  });
  return s;
}

/* opts: { base, fpChips, evtAnchors } — page-specific behaviour stays opt-in so
   both pages share the escaping/link rules but keep their own section locating. */
function mdRender(md, opts){
  const o = opts || {};
  const base = o.base || "";
  const inline = t => mdInline(t, base);
  if(!md) return '<span class="hint">（无内容）</span>';
  const lines = md.replace(/\r\n/g,"\n").split("\n");
  let html = "", i = 0;
  const inFence = {active:false, buf:[]};
  function fence(){
    if(inFence.active){
      // fenced code is shown verbatim: escaping is mandatory, otherwise HTML
      // examples inside a report become live elements (review #4)
      html += "<pre><code>"+mdEscape(inFence.buf.join("\n"))+"</code></pre>";
      inFence.active=false; inFence.buf=[];
    }
  }
  while(i<lines.length){
    const line = lines[i];
    const t = line.trim();
    if(/^```/.test(t)){ if(!inFence.active){fence(); inFence.active=true; i++; continue;} else {fence(); i++; continue;} }
    if(inFence.active){ inFence.buf.push(line); i++; continue; }
    if(!t){ html += "\n"; i++; continue; }
    // heading
    let m = t.match(/^(#{1,6})\s+(.*)$/);
    if(m){
      fence();
      const lvl = m[1].length;
      const rest = m[2];
      let chip = "";
      if(o.fpChips){
        const fpid = rest.match(/\[(FP?[\w-]*)\]/);
        if(fpid) chip = `<span class="fp-id-chip">${mdEscape(fpid[1])}</span>`;
      }
      let txt = rest.replace(/\[(FP?[\w-]*)\]\s*/,"").replace(/^\s*\d+(\.\d+)*\s*/, "").split("|").map(s=>s.trim()).filter(Boolean).join(" · ");
      const id = "h"+mdHeadingSeq++;
      html += `<h${lvl} id="${id}">${chip}${chip?" ":""}${inline(txt)}</h${lvl}>`;
      i++; continue;
    }
    // table
    if(t.startsWith("|")){
      fence();
      const rows=[]; while(i<lines.length && lines[i].trim().startsWith("|")){ rows.push(lines[i].trim().replace(/^\|/,"").replace(/\|$/,"").split("|").map(c=>c.trim())); i++; }
      if(rows.length>=2){
        const sepIdx = rows.findIndex(r=>r.length>0 && r.every(c=>/^:?-+:?$/.test(c)));
        const bodyStart = sepIdx>=0 ? sepIdx+1 : 1;
        // rows of a table with a 原始时间 column get id="evt-<epoch_ms>" so the
        // trace view can jump to the matching DFX report line
        const rawIdx = o.evtAnchors ? rows[0].findIndex(c=>/原始时间/.test(c)) : -1;
        html += "<table>";
        html += "<thead><tr>"+rows[0].map(c=>`<th>${inline(c)}</th>`).join("")+"</tr></thead><tbody>";
        for(let r=bodyStart;r<rows.length;r++){
          const cells = rows[r];
          let rowId = "";
          if(rawIdx>=0 && cells[rawIdx]){
            const raw = String(cells[rawIdx]).replace(/\D/g,"");
            if(raw) rowId = ` id="evt-${raw}"`;
          }
          html += `<tr${rowId}>`+cells.map(c=>`<td>${inline(c)}</td>`).join("")+"</tr>";
        }
        html += "</tbody></table>";
      }
      continue;
    }
    // list
    m = t.match(/^([-*+])\s+(.*)$/);
    if(m){
      fence();
      html += "<ul>";
      while(i<lines.length){ const mm=lines[i].trim().match(/^([-*+])\s+(.*)$/); if(!mm) break; html += `<li>${inline(mm[2])}</li>`; i++; }
      html += "</ul>";
      continue;
    }
    m = t.match(/^\d+\.\s+(.*)$/);
    if(m){
      fence();
      html += "<ol>";
      while(i<lines.length){ const mm=lines[i].trim().match(/^\d+\.\s+(.*)$/); if(!mm) break; html += `<li>${inline(mm[1])}</li>`; i++; }
      html += "</ol>";
      continue;
    }
    // blockquote
    if(t.startsWith(">")){
      fence();
      html += "<blockquote>"+inline(t.replace(/^>\s?/,""))+"</blockquote>";
      i++; continue;
    }
    // hr
    if(/^(-{3,}|\*{3,}|_{3,})$/.test(t)){
      fence();
      html += "<hr>";
      i++; continue;
    }
    // paragraph
    fence();
    const para=[];
    while(i<lines.length){
      const lt=lines[i].trim();
      if(!lt || lt.startsWith("|") || /^(#{1,6})\s/.test(lt) || /^```/.test(lt) || /^([-*+]|\d+\.)\s/.test(lt) || lt.startsWith(">") || /^(-{3,}|\*{3,}|_{3,})$/.test(lt)) break;
      para.push(inline(lt)); i++;
    }
    if(para.length) html += "<p>"+para.join(" ")+"</p>";
  }
  fence();
  return html;
}

/* directory of a project-relative path, used as the base for relative links */
function mdBaseOf(path){
  const p = String(path||"");
  const i = p.lastIndexOf("/");
  return i > 0 ? p.slice(0, i) : "";
}
