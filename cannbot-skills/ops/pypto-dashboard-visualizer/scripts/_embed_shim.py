# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared browser fetch shim embedded in exported offline/standalone dashboards."""

FETCH_SHIM = """  function norm(u){
    let s = String(u == null ? "" : u);
    s = s.replace(/^[a-z]+:\\/\\/[^/]+\\//i, "");
    s = s.replace(/[?#].*$/, "");
    s = s.replace(/^(\\.\\.\\/)+/, "").replace(/^\\.\\//, "");
    return s;
  }
  window.fetch = function(url){
    const k = norm(url);
    if(Object.prototype.hasOwnProperty.call(window.__EMBED__, k)){
      const v = window.__EMBED__[k];
      return Promise.resolve({
        ok:true, status:200, url:String(url),
        text:function(){ return Promise.resolve(v); },
        json:function(){ return Promise.resolve(JSON.parse(v)); }
      });
    }
    return Promise.resolve({
      ok:false, status:404, url:String(url), text:function(){ return Promise.resolve(""); },
      json:function(){ return Promise.reject(new Error("404 " + k)); }
    });
  };"""
