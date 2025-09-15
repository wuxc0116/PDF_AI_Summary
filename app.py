#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import io
import textwrap
from pathlib import Path
from typing import List, Tuple

from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename

import ollama
from pypdf import PdfReader

# ---------------------------
# Helpers (ported from script)
# ---------------------------

def read_pdf_pages(pdf_path: str) -> List[Tuple[int, str]]:
    reader = PdfReader(pdf_path)
    pages = []
    for idx, page in enumerate(reader.pages):
        txt = page.extract_text() or ""
        pages.append((idx + 1, txt.strip()))
    return pages


def chunk_pages(
    pages: List[Tuple[int, str]],
    pages_per_chunk: int = 6,
) -> List[Tuple[Tuple[int, int], str]]:
    chunks = []
    for i in range(0, len(pages), pages_per_chunk):
        group = pages[i : i + pages_per_chunk]
        start_p = group[0][0]
        end_p = group[-1][0]
        body_parts = []
        for pno, txt in group:
            if txt:
                body_parts.append(f"[Page {pno}]\n{txt}")
        chunk_text = "\n\n".join(body_parts).strip()

        if not chunk_text:
            chunk_text = f"[Pages {start_p}-{end_p}]\n(No extractable text. This may be a scanned/image-only PDF.)"

        if len(chunk_text) > 18000:
            chunk_text = chunk_text[:18000] + "\n...[truncated to fit model context]..."

        chunks.append(((start_p, end_p), chunk_text))
    return chunks


def ask_ollama_summary(
    model: str,
    prompt: str,
    num_ctx: int = 8192,
    temperature: float = 0.1,
) -> str:
    resp = ollama.chat(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a rigorous, reliable document analysis assistant. "
                    "Produce clear, well-structured, concise outputs suitable for reviews."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        options={"num_ctx": num_ctx, "temperature": temperature},
    )
    return resp["message"]["content"].strip()


def summarize_chunk_text(
    model: str, chunk_text: str, lang: str, page_span: Tuple[int, int], num_ctx: int, temperature: float
) -> str:
    start_p, end_p = page_span
    if lang.lower().startswith("zh"):
        ask = textwrap.dedent(
            f"""
            以下是 PDF 第 {start_p}-{end_p} 页的内容。请输出“要点式中文摘要”，并遵循：
            1) 用条目列出关键结论/事实/数字；
            2) 概括主题与逻辑脉络；
            3) 对术语/缩写做简短释义；
            4) 如有表格/图形/列表痕迹，概括其意图；
            5) 中立精炼（每条 ≤2 行），允许小标题。

            文本:
            ---
            {chunk_text}
            """
        ).strip()
    else:
        ask = textwrap.dedent(
            f"""
            Below is text from pages {start_p}-{end_p} of a PDF.
            Produce a concise bullet-point SUMMARY in English:
            1) Key conclusions, facts, and numbers;
            2) Main themes and logical flow;
            3) Brief definitions for terms/acronyms;
            4) If there are signs of tables/figures/lists, summarize their intent;
            5) Neutral, terse bullets (≤2 lines each); small headings allowed.

            Text:
            ---
            {chunk_text}
            """
        ).strip()

    return ask_ollama_summary(model, ask, num_ctx=num_ctx, temperature=temperature)


def merge_summaries(model: str, partials: List[str], lang: str, num_ctx: int, temperature: float) -> str:
    joined = "\n\n".join(f"[Chunk Summary {i+1}]\n{p}" for i, p in enumerate(partials))
    if lang.lower().startswith("zh"):
        prompt = textwrap.dedent(
            f"""
            我将给你来自同一份 PDF 的多段“分块摘要”。请合并为“最终中文总结”，要求：
            - 先给 5–10 条 TL;DR 要点；
            - 然后按主题分节，合并去重、化解矛盾；
            - 保留关键数字、结论与前提；
            - 最后给出“术语/缩写速查表”和“行动建议/待确认问题”。

            分块摘要：
            ---
            {joined}
            """
        ).strip()
    else:
        prompt = textwrap.dedent(
            f"""
            Please merge the following chunk summaries (from the same PDF) into one FINAL SUMMARY (English):
            - Start with a 5-10 bullet TL;DR;
            - Then organize sections by themes; deduplicate and resolve conflicts;
            - Preserve key numbers, conclusions, and assumptions;
            - End with a “Glossary of Terms/Acronyms” and “Action Items / Open Questions”.

            Chunk summaries:
            ---
            {joined}
            """
        ).strip()

    return ask_ollama_summary(model, prompt, num_ctx=num_ctx, temperature=temperature)


def build_markdown(pdf_filename: str, final_summary: str, partials: List[str]) -> str:
    md_body = (
        f"# Summary: {pdf_filename}\n\n"
        "## Final Summary\n\n"
        + final_summary
        + "\n\n---\n\n## Chunk Summaries (verbatim)\n\n"
        + "\n\n".join(f"### Chunk {i+1}\n\n{p}" for i, p in enumerate(partials))
        + "\n"
    )
    return md_body


# ---------------------------
# Flask App
# ---------------------------

def create_app():
    app = Flask(__name__)

    # Health check
    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    # Core endpoint: summarize an uploaded PDF
    @app.post("/summarize")
    def summarize():
        """
        Multipart form-data:
          - file: (required) PDF file
          - model: (optional) default 'deepseek-r1:1.5b'
          - lang:  (optional) 'en' or 'zh', default 'zh'
          - pages_per_chunk: (optional) int, default 6
          - num_ctx: (optional) int, default 8192
          - temperature: (optional) float, default 0.1
          - return_markdown: (optional) 'true' | 'false' (default 'false')
        Returns JSON with final summary, chunk summaries, and metadata.
        """
        if "file" not in request.files:
            return jsonify({"error": "Missing 'file' in form-data"}), 400

        f = request.files["file"]
        if not f or f.filename == "":
            return jsonify({"error": "Empty upload"}), 400

        filename = secure_filename(f.filename)
        if not filename.lower().endswith(".pdf"):
            return jsonify({"error": "Only PDF files are supported"}), 400

        model = request.form.get("model", "deepseek-r1:1.5b")
        lang = request.form.get("lang", "zh")
        pages_per_chunk = int(request.form.get("pages_per_chunk", 6))
        num_ctx = int(request.form.get("num_ctx", 8192))
        temperature = float(request.form.get("temperature", 0.1))
        return_markdown = request.form.get("return_markdown", "false").lower() == "true"

        # Save to a temp location
        tmp_dir = Path(os.getenv("PDF_SUMMARY_TMP", "/tmp"))
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = tmp_dir / filename
        f.save(tmp_path)

        try:
            pages = read_pdf_pages(str(tmp_path))
            if not pages:
                return jsonify({"error": "Could not read any pages from PDF"}), 422

            non_empty = sum(1 for _, t in pages if t)
            scanned_hint = (non_empty == 0)

            chunks = chunk_pages(pages, pages_per_chunk=pages_per_chunk)

            partial_summaries: List[str] = []
            for (start_p, end_p), chunk_text in chunks:
                try:
                    partial = summarize_chunk_text(
                        model=model,
                        chunk_text=chunk_text,
                        lang=lang,
                        page_span=(start_p, end_p),
                        num_ctx=num_ctx,
                        temperature=temperature,
                    )
                except Exception as e:
                    partial = f"[ERROR] Failed to summarize pages {start_p}-{end_p}: {e}"
                partial_summaries.append(partial)

            try:
                final_summary = merge_summaries(
                    model=model,
                    partials=partial_summaries,
                    lang=lang,
                    num_ctx=num_ctx,
                    temperature=temperature,
                )
            except Exception as e:
                final_summary = (
                    "## [Merge Failed]\n"
                    "Try lowering pages_per_chunk or using a larger model / bigger num_ctx.\n\n"
                    f"Error: {e}\n\n"
                    "=== Raw Chunk Summaries Below ===\n\n"
                    + "\n\n".join(partial_summaries)
                )

            response = {
                "meta": {
                    "filename": filename,
                    "pages_total": len(pages),
                    "model": model,
                    "lang": lang,
                    "pages_per_chunk": pages_per_chunk,
                    "num_ctx": num_ctx,
                    "temperature": temperature,
                    "scanned_pdf_hint": scanned_hint,
                },
                "final_summary": final_summary,
                "chunk_summaries": partial_summaries,
            }

            if return_markdown:
                response["markdown"] = build_markdown(filename, final_summary, partial_summaries)

            return jsonify(response)

        finally:
            # Best-effort cleanup of uploaded file
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass

    return app


app = create_app()

if __name__ == "__main__":
    # You can change host/port as needed. For production, use a WSGI server (e.g., gunicorn/uvicorn).
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
