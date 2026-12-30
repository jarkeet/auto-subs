"""Smooth-scrolling, crisp grid subtitle editor using Streamlit Components v2 (Shadow DOM)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

import streamlit as st

from auto_sub.media import VideoInfo
from auto_sub.subtitle import (
    format_srt_time_range,
    parse_srt_time_range,
    read_srt,
    write_bilingual_ass,
    write_srt,
)
from auto_sub.transcribe import SubtitleCue, _is_cjk_heavy

_COMPONENT_HTML = """
<div class="sub-ed-root">
  <div class="sub-ed-toolbar">
    <input class="sub-ed-search" type="search" placeholder="🔍 搜索中文 / 英文 / 时间..." />
    <span class="sub-ed-stats"></span>
    <button class="sub-ed-btn sub-ed-reset" type="button" hidden>↩ 重置</button>
    <button class="sub-ed-btn sub-ed-save" type="button"></button>
  </div>
  <div class="sub-ed-scroll">
    <table class="sub-ed-table">
      <thead>
        <tr>
          <th class="col-idx">#</th>
          <th class="col-time">时间轴</th>
          <th class="col-sub"></th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
    <div class="sub-ed-empty" hidden>未找到匹配的字幕条目</div>
  </div>
</div>
"""

_COMPONENT_CSS = """
:host {
  display: block;
  width: 100%;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Helvetica Neue", sans-serif;
  color: #1f2937;
}
* {
  box-sizing: border-box;
}
.sub-ed-root {
  width: 100%;
  border: 1px solid #d7dce3;
  border-radius: 8px;
  background: #ffffff;
  overflow: hidden;
}
.sub-ed-toolbar {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px 10px;
  background: #f8f9fb;
  border-bottom: 1px solid #dfe3ea;
}
.sub-ed-search {
  flex: 1 1 220px;
  max-width: 320px;
  height: 32px;
  padding: 0 10px;
  border: 1px solid #d0d5dd;
  border-radius: 6px;
  background: #ffffff;
  font-size: 13px;
  color: #1f2937;
  outline: none;
}
.sub-ed-search:focus {
  border-color: #ff4b4b;
  box-shadow: 0 0 0 2px rgba(255, 75, 75, 0.14);
}
.sub-ed-stats {
  margin-left: auto;
  font-size: 12px;
  color: #667085;
  white-space: nowrap;
}
.sub-ed-stats strong {
  color: #344054;
}
.sub-ed-stats .dirty-badge {
  color: #d92d20;
  font-weight: 600;
}
.sub-ed-btn {
  height: 32px;
  padding: 0 12px;
  border-radius: 6px;
  border: 1px solid #d0d5dd;
  background: #ffffff;
  color: #344054;
  font-size: 12.5px;
  font-weight: 500;
  cursor: pointer;
  white-space: nowrap;
  transition: background 0.12s, border-color 0.12s, color 0.12s;
}
.sub-ed-btn:hover {
  background: #f2f4f7;
}
.sub-ed-save.is-dirty {
  background: #ff4b4b;
  border-color: #ff4b4b;
  color: #ffffff;
}
.sub-ed-save.is-dirty:hover {
  background: #e03e3e;
  border-color: #e03e3e;
}
.sub-ed-scroll {
  max-height: 540px;
  overflow-y: auto;
  overflow-x: auto;
  background: #ffffff;
}
.sub-ed-table {
  width: 100%;
  border-collapse: collapse;
  table-layout: fixed;
}
.sub-ed-table thead th {
  position: sticky;
  top: 0;
  z-index: 2;
  background: #f4f6f9;
  color: #475467;
  font-size: 12px;
  font-weight: 600;
  text-align: left;
  padding: 7px 10px;
  border-bottom: 1px solid #d0d5dd;
  border-right: 1px solid #dfe3ea;
}
.sub-ed-table thead th:last-child {
  border-right: none;
}
.sub-ed-table thead th.col-idx {
  width: 48px;
  text-align: center;
  padding: 7px 4px;
}
.sub-ed-table thead th.col-time {
  width: 215px;
  text-align: center;
  padding: 7px 6px;
}
.sub-ed-table tbody tr {
  background: #ffffff;
}
.sub-ed-table tbody tr:hover td.cell-idx,
.sub-ed-table tbody tr:hover td.cell-time {
  background: #f9fafb;
}
.sub-ed-table tbody td {
  padding: 0;
  border-bottom: 1px solid #dfe3ea;
  border-right: 1px solid #dfe3ea;
  vertical-align: middle;
}
.sub-ed-table tbody td:last-child {
  border-right: none;
}
.sub-ed-table tbody tr:last-child td {
  border-bottom: none;
}
.sub-ed-table td.cell-idx {
  width: 48px;
  text-align: center;
  font-size: 12px;
  font-weight: 600;
  color: #667085;
  font-variant-numeric: tabular-nums;
  user-select: none;
  padding: 0 4px;
  background: #fcfcfd;
}
.sub-ed-table td.cell-time {
  width: 215px;
}
.cell-input {
  display: block;
  width: 100%;
  border: none;
  outline: none;
  background: transparent;
  margin: 0;
  color: #101828;
  font-family: inherit;
  line-height: 1.3;
  transition: background 0.1s, box-shadow 0.1s;
}
.cell-input:hover {
  background: #f9fafb;
}
.cell-input:focus {
  position: relative;
  z-index: 1;
  background: #fff6f6 !important;
  box-shadow: inset 0 0 0 1.5px #ff4b4b;
}
.cell-input.is-dirty {
  background: #fffbf0;
}
.time-input {
  height: 54px;
  padding: 0 6px;
  text-align: center;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 11.5px;
  color: #344054;
}
.time-input.single-row {
  height: 32px;
}
.sub-view {
  display: flex;
  flex-direction: column;
  width: 100%;
}
.sub-input-top {
  height: 28px;
  padding: 0 10px;
  font-size: 13px;
  font-weight: 500;
  color: #101828;
  border-bottom: 1px solid #eceff4;
}
.sub-input-bot {
  height: 26px;
  padding: 0 10px;
  font-size: 12px;
  font-weight: 400;
  color: #4b5563;
  background: #fafbfd;
}
.sub-input-single {
  height: 32px;
  padding: 0 10px;
  font-size: 13px;
  color: #101828;
}
.sub-ed-empty {
  padding: 28px 12px;
  text-align: center;
  color: #667085;
  font-size: 13px;
}
"""

_COMPONENT_JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  if (!data || !parentElement) return;

  const root = parentElement.querySelector('.sub-ed-root');
  if (!root) return;

  // Preserve in-progress unsaved edits across unrelated Streamlit reruns
  if (root.dataset.version === data.version && root.__subEdState) {
    return;
  }
  root.dataset.version = data.version;

  const searchEl = root.querySelector('.sub-ed-search');
  const statsEl = root.querySelector('.sub-ed-stats');
  const resetBtn = root.querySelector('.sub-ed-reset');
  const saveBtn = root.querySelector('.sub-ed-save');
  const tbody = root.querySelector('tbody');
  const emptyEl = root.querySelector('.sub-ed-empty');
  const subHeader = root.querySelector('th.col-sub');

  const isBilingual = Boolean(data.is_bilingual);
  const saveBaseLabel = data.save_label || '💾 保存修改';
  const origRows = (data.rows || []).map(r => ({
    index: r.index,
    time: r.time || '',
    top: r.top || '',
    bottom: r.bottom || '',
  }));
  let draftRows = origRows.map(r => ({ ...r }));

  subHeader.textContent = data.sub_label || '字幕内容';

  const rowRefs = [];

  function countDirty() {
    let n = 0;
    for (let i = 0; i < draftRows.length; i++) {
      const a = draftRows[i];
      const b = origRows[i];
      if (a.time !== b.time || a.top !== b.top || a.bottom !== b.bottom) n++;
    }
    return n;
  }

  function updateStats(visibleCount) {
    const dirty = countDirty();
    const total = draftRows.length;
    statsEl.textContent = '';
    const s1 = document.createElement('span');
    s1.textContent = visibleCount < total ? `显示 ${visibleCount} / ${total} 条` : `共 ${total} 条`;
    statsEl.appendChild(s1);
    if (dirty > 0) {
      const sep = document.createTextNode(' · ');
      const s2 = document.createElement('span');
      s2.className = 'dirty-badge';
      s2.textContent = `已修改 ${dirty} 条`;
      statsEl.appendChild(sep);
      statsEl.appendChild(s2);
    }
    saveBtn.textContent = dirty > 0 ? `${saveBaseLabel} (${dirty})` : saveBaseLabel;
    saveBtn.classList.toggle('is-dirty', dirty > 0);
    resetBtn.hidden = dirty === 0;
  }

  function applyFilter() {
    const q = (searchEl.value || '').trim().toLowerCase();
    let visible = 0;
    for (const ref of rowRefs) {
      const r = draftRows[ref.idx];
      const match = !q
        || r.time.toLowerCase().includes(q)
        || r.top.toLowerCase().includes(q)
        || r.bottom.toLowerCase().includes(q)
        || String(r.index) === q;
      ref.tr.hidden = !match;
      if (match) visible++;
    }
    emptyEl.hidden = visible > 0;
    updateStats(visible);
  }

  function renderRows() {
    tbody.textContent = '';
    rowRefs.length = 0;
    const frag = document.createDocumentFragment();

    draftRows.forEach((row, idx) => {
      const tr = document.createElement('tr');

      const tdIdx = document.createElement('td');
      tdIdx.className = 'cell-idx';
      tdIdx.textContent = String(row.index);
      tr.appendChild(tdIdx);

      const tdTime = document.createElement('td');
      tdTime.className = 'cell-time';
      const timeInput = document.createElement('input');
      timeInput.type = 'text';
      timeInput.className = isBilingual ? 'cell-input time-input' : 'cell-input time-input single-row';
      timeInput.value = row.time;
      timeInput.spellcheck = false;
      timeInput.addEventListener('input', () => {
        draftRows[idx].time = timeInput.value;
        timeInput.classList.toggle('is-dirty', timeInput.value !== origRows[idx].time);
        applyStatsOnly();
      });
      tdTime.appendChild(timeInput);
      tr.appendChild(tdTime);

      const tdSub = document.createElement('td');
      const box = document.createElement('div');
      box.className = 'sub-view';

      const topInput = document.createElement('input');
      topInput.type = 'text';
      topInput.className = isBilingual ? 'cell-input sub-input-top' : 'cell-input sub-input-single';
      topInput.value = row.top;
      topInput.addEventListener('input', () => {
        draftRows[idx].top = topInput.value;
        topInput.classList.toggle('is-dirty', topInput.value !== origRows[idx].top);
        applyStatsOnly();
      });
      box.appendChild(topInput);

      let botInput = null;
      if (isBilingual) {
        botInput = document.createElement('input');
        botInput.type = 'text';
        botInput.className = 'cell-input sub-input-bot';
        botInput.value = row.bottom;
        botInput.addEventListener('input', () => {
          draftRows[idx].bottom = botInput.value;
          botInput.classList.toggle('is-dirty', botInput.value !== origRows[idx].bottom);
          applyStatsOnly();
        });
        box.appendChild(botInput);
      }

      tdSub.appendChild(box);
      tr.appendChild(tdSub);

      rowRefs.push({ idx, tr, timeInput, topInput, botInput });
      frag.appendChild(tr);
    });

    tbody.appendChild(frag);
    applyFilter();
  }

  function applyStatsOnly() {
    let visible = 0;
    for (const ref of rowRefs) {
      if (!ref.tr.hidden) visible++;
    }
    updateStats(visible);
  }

  searchEl.oninput = applyFilter;
  resetBtn.onclick = () => {
    draftRows = origRows.map(r => ({ ...r }));
    renderRows();
  };
  saveBtn.onclick = () => {
    setTriggerValue('saved_rows', draftRows.map(r => ({
      index: r.index,
      time: r.time,
      top: r.top,
      bottom: r.bottom,
    })));
  };

  root.__subEdState = true;
  renderRows();
}
"""

_SUBTITLE_TABLE = st.components.v2.component(
    "auto_sub_subtitle_table",
    html=_COMPONENT_HTML,
    css=_COMPONENT_CSS,
    js=_COMPONENT_JS,
    isolate_styles=True,
)


def _detect_srt_layout(cues: list[SubtitleCue]) -> tuple[bool, bool, str]:
    """Return `(is_bilingual, first_is_zh, order)` directly from parsed SRT lines."""
    bilingual_count = sum(1 for c in cues if c.source_text.strip() and c.translated_text.strip())
    is_bilingual = bilingual_count * 2 >= max(1, len(cues))
    sample_first = " ".join(c.source_text for c in cues[:20])
    first_is_zh = _is_cjk_heavy(sample_first)
    order = "zh-en" if first_is_zh else "en-zh"
    return is_bilingual, first_is_zh, order


def _safe_key(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", raw)


def _rows_to_cues(
    rows: list[dict[str, Any]],
    is_bilingual: bool,
    first_is_zh: bool,
    file_order: str,
) -> tuple[list[SubtitleCue], str | None]:
    updated: list[SubtitleCue] = []
    for row in rows:
        seq = int(row["index"])
        try:
            start_s, end_s = parse_srt_time_range(str(row.get("time", "")))
        except ValueError as exc:
            return [], f"第 {seq} 行时间轴格式错误：{exc}"

        top = str(row.get("top") or "").strip()
        bottom = str(row.get("bottom") or "").strip()
        if is_bilingual:
            if file_order == "en-zh":
                en_txt, zh_txt = top, bottom
            else:
                zh_txt, en_txt = top, bottom
            src_txt, tgt_txt = (zh_txt, en_txt) if first_is_zh else (en_txt, zh_txt)
        else:
            src_txt, tgt_txt = top, ""

        updated.append(
            SubtitleCue(
                index=seq,
                start=start_s,
                end=end_s,
                source_text=src_txt,
                translated_text=tgt_txt,
            )
        )
    return updated, None


def render_srt_editor(
    srt_path: Path,
    video_info: VideoInfo,
    burn_cfg: dict[str, Any],
    editor_key: str,
    *,
    sync_bilingual_siblings: bool = False,
    on_saved: Callable[[list[SubtitleCue]], None] | None = None,
) -> None:
    """Render a smooth-scrolling stacked SRT editor with crisp borders and red focus indicator."""
    try:
        cues = read_srt(srt_path, split_bilingual=True)
    except Exception as exc:
        st.warning(f"无法解析字幕文件 `{srt_path.name}`: {exc}")
        return

    is_bilingual, first_is_zh, file_order = _detect_srt_layout(cues)
    safe_key = _safe_key(editor_key)
    mtime_ns = srt_path.stat().st_mtime_ns
    version_token = f"{srt_path.resolve()}:{mtime_ns}"

    if is_bilingual:
        sub_label = (
            "字幕内容（上：中文/译文 · 下：英文/原文，点击对应文字独立修改）"
            if file_order == "zh-en"
            else "字幕内容（上：英文/原文 · 下：中文/译文，点击对应文字独立修改）"
        )
    else:
        sub_label = "字幕内容（点击文字直接修改）"

    save_label = "💾 保存修改到 SRT / ASS" if (sync_bilingual_siblings and is_bilingual) else "💾 保存修改到 SRT"
    initial_rows = [
        {
            "index": c.index,
            "time": format_srt_time_range(c.start, c.end),
            "top": c.source_text.strip(),
            "bottom": c.translated_text.strip() if is_bilingual else "",
        }
        for c in cues
    ]

    result = _SUBTITLE_TABLE(
        data={
            "version": version_token,
            "filename": srt_path.name,
            "is_bilingual": is_bilingual,
            "sub_label": sub_label,
            "save_label": save_label,
            "rows": initial_rows,
        },
        key=f"{safe_key}_{mtime_ns}",
        on_saved_rows_change=lambda: None,
    )

    saved_rows = getattr(result, "saved_rows", None)
    if saved_rows:
        updated, parse_error = _rows_to_cues(saved_rows, is_bilingual, first_is_zh, file_order)
        if parse_error:
            st.error(parse_error)
            return

        if is_bilingual:
            write_srt(updated, srt_path, mode="bilingual", order=file_order, src_is_zh=first_is_zh)
            if sync_bilingual_siblings and srt_path.name.endswith(".bilingual.srt"):
                stem_prefix = srt_path.name[: -len(".bilingual.srt")]
                parent = srt_path.parent
                write_srt(updated, parent / f"{stem_prefix}.zh.srt", mode="zh", order=file_order, src_is_zh=first_is_zh)
                write_srt(updated, parent / f"{stem_prefix}.en.srt", mode="en", order=file_order, src_is_zh=first_is_zh)
                write_bilingual_ass(
                    updated,
                    parent / f"{stem_prefix}.bilingual.ass",
                    video_info=video_info,
                    order=file_order,
                    src_is_zh=first_is_zh,
                    font_zh=burn_cfg["font_zh"],
                    font_en=burn_cfg["font_en"],
                    font_size_zh=int(burn_cfg["font_size_zh"]),
                    font_size_en=int(burn_cfg["font_size_en"]),
                    margin_v=int(burn_cfg["margin_v"]),
                    margin_h=int(burn_cfg["margin_h"]),
                )
        else:
            write_srt(updated, srt_path, mode="zh" if first_is_zh else "en", order=file_order, src_is_zh=first_is_zh)

        if on_saved is not None:
            on_saved(updated)
        st.toast(f"已保存 {len(updated)} 条字幕到 {srt_path.name}", icon="✅")
        st.rerun()
