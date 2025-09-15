#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
summarize_pdf_with_ollama.py

Summarize a PDF using a local Ollama model:
1) Split the PDF into page groups (chunks)
2) Summarize each chunk
3) Merge chunk summaries into a final summary
4) Save everything as a Markdown file

Example:
    python summarize_pdf_with_ollama.py --pdf "D:/docs/file.pdf" \
        --model "llama3.1:8b" --lang en --pages-per-chunk 6 --out summary.md

Requirements:
    pip install ollama pypdf
Notes:
    - Install and run Ollama locally first (https://ollama.com)
      e.g. `ollama pull llama3.1:8b` then `ollama serve`
    - If your PDF is image-only/scanned, see the optional OCR section below.
"""

import argparse
from pathlib import Path
from typing import List, Tuple
import sys
import textwrap

import ollama
from pypdf import PdfReader


def read_pdf_pages(pdf_path: str) -> List[Tuple[int, str]]:
    """
    Extract text from each page of the PDF.

    Returns:
        A list of (page_number starting at 1, page_text).
    """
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
    """
    Group pages into chunks.

    Returns:
        A list of ((start_page, end_page), chunk_text).
    """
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

        # Keep an empty placeholder if we couldn't extract text at all (likely scanned)
        if not chunk_text:
            chunk_text = f"[Pages {start_p}-{end_p}]\n(No extractable text. This may be a scanned/image-only PDF.)"

        # Hard cap to reduce context overflow for smaller models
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
    """
    Call the local Ollama server for a single prompt/response.
    """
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
    model: str, chunk_text: str, lang: str, page_span: Tuple[int, int]
) -> str:
    """
    Summarize a single chunk into bullet points while keeping page references.
    """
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

    return ask_ollama_summary(model, ask)


def merge_summaries(model: str, partials: List[str], lang: str) -> str:
    """
    Merge chunk summaries into a single final summary.
    """
    joined = "\n\n".join(
        f"[Chunk Summary {i+1}]\n{p}" for i, p in enumerate(partials)
    )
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
            - Start with a 5–10 bullet TL;DR;
            - Then organize sections by themes; deduplicate and resolve conflicts;
            - Preserve key numbers, conclusions, and assumptions;
            - End with a “Glossary of Terms/Acronyms” and “Action Items / Open Questions”.

            Chunk summaries:
            ---
            {joined}
            """
        ).strip()

    return ask_ollama_summary(model, prompt)


def main():
    ap = argparse.ArgumentParser(description="Summarize a PDF with a local Ollama model.")
    ap.add_argument("--pdf", required=True, help="Path to the PDF file")
    ap.add_argument("--model", default="deepseek-r1:1.5b", help="Ollama model name")
    ap.add_argument("--lang", default="en", help="Output language: en or zh")
    ap.add_argument("--pages-per-chunk", type=int, default=6, help="Number of pages per chunk")
    ap.add_argument("--num-ctx", type=int, default=8192, help="Ollama context window (num_ctx)")
    ap.add_argument("--temperature", type=float, default=0.1, help="Sampling temperature")
    ap.add_argument("--out", default="", help="Output Markdown file path (default: <pdf>_summary.md)")
    args = ap.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"❌ File not found: {pdf_path}", file=sys.stderr)
        sys.exit(1)

    print(f"🔎 Reading PDF: {pdf_path}")
    pages = read_pdf_pages(str(pdf_path))
    if not pages:
        print("❌ Could not read any pages.", file=sys.stderr)
        sys.exit(1)

    non_empty_pages = sum(1 for _, t in pages if t)
    if non_empty_pages == 0:
        print(
            "⚠️ No extractable text detected (likely scanned). See OCR section in the source code.",
            file=sys.stderr,
        )

    print("📦 Chunking pages ...")
    chunks = chunk_pages(pages, pages_per_chunk=args.pages_per_chunk)

    partial_summaries: List[str] = []
    for (start_p, end_p), chunk_text in chunks:
        print(f"🤖 Summarizing chunk: pages {start_p}-{end_p} ...")
        try:
            partial = summarize_chunk_text(
                model=args.model,
                chunk_text=chunk_text,
                lang=args.lang,
                page_span=(start_p, end_p),
            )
        except Exception as e:
            partial = f"[ERROR] Failed to summarize this chunk: {e}"
        partial_summaries.append(partial)

    print("🧩 Merging final summary ...")
    try:
        final_summary = merge_summaries(args.model, partial_summaries, args.lang)
    except Exception as e:
        final_summary = (
            "## [Merge Failed]\n"
            "Try lowering --pages-per-chunk or using a larger model / bigger --num-ctx.\n\n"
            f"Error: {e}\n\n"
            "=== Raw Chunk Summaries Below ===\n\n"
            + "\n\n".join(partial_summaries)
        )

    # Write to file
    out_path = Path(args.out) if args.out else pdf_path.with_suffix("").with_name(pdf_path.stem + "_summary.md")
    md_body = (
        f"# Summary: {pdf_path.name}\n\n"
        "## Final Summary\n\n"
        + final_summary
        + "\n\n---\n\n## Chunk Summaries (verbatim)\n\n"
        + "\n\n".join(f"### Chunk {i+1}\n\n{p}" for i, p in enumerate(partial_summaries))
        + "\n"
    )
    out_path.write_text(md_body, encoding="utf-8")
    print(f"✅ Saved to: {out_path.resolve()}\n")

    # Print a preview to console
    print("====== Final Summary (preview) ======")
    preview = "\n".join(final_summary.splitlines()[:60])
    print(preview)
    print("\n(See the output file for full content.)")


if __name__ == "__main__":
    main()
