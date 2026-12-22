# Copyright 2026 Invarcore Organization
# SPDX-License-Identifier: Apache-2.0

"""Structure-aware chunking service for Markdown, HTML, PDF/pages, and fallback text."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any

from knowledge_fabric.chunking.case_guard import classify_code_chunk_security
from knowledge_fabric.ingestion.models import Chunk, Document, SourceFormat

_HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_CODE_BLOCK_PATTERN = re.compile(r"(```[\s\S]*?```)")
_TABLE_PATTERN = re.compile(r"((?:^\|.*?\|\s*$\n?)+)", re.MULTILINE)
_PAGE_MARKER_PATTERN = re.compile(r"(?:\f|---\s*Page\s+(\d+)\s*---)", re.IGNORECASE)
_CODE_FORMATS = frozenset(
    {
        SourceFormat.PYTHON,
        SourceFormat.JAVASCRIPT,
        SourceFormat.TYPESCRIPT,
        SourceFormat.GO,
        SourceFormat.RUST,
    }
)
_CODE_URI_EXTENSIONS = (".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs")


_POLYGLOT_SYMBOL_RE = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?(?:function\s+([A-Za-z_]\w*)"
    r"|(?:const|let|var)\s+([A-Za-z_]\w*)\s*="
    r"|func\s+(?:\([^)]+\)\s*)?([A-Za-z_]\w*)"
    r"|(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*))",
    re.MULTILINE,
)


def _extract_polyglot_symbol(chunk_text: str) -> str:
    """Extract the leading function/symbol identifier for non-Python code chunks."""
    match = _POLYGLOT_SYMBOL_RE.search(chunk_text)
    if not match:
        return ""
    for group in match.groups():
        if group:
            return group
    return ""


def _security_metadata_fields(
    chunk_text: str, symbol_name: str = "", source_uri: str | None = None
) -> dict[str, Any]:
    """Build CASE-Bench security classification metadata for a code chunk."""
    is_safe, is_insec, safe_sigs, insec_sigs = classify_code_chunk_security(
        chunk_text, symbol_name=symbol_name, source_uri=source_uri
    )
    return {
        "is_security_safeguard": is_safe,
        "has_insecure_exemplar": is_insec,
        "safeguard_signals": list(safe_sigs),
        "insecure_signals": list(insec_sigs),
    }


@dataclass(slots=True)
class ChunkingConfig:
    """Configuration parameters for document chunking."""

    max_chars: int = 1200
    overlap_chars: int = 150
    preserve_code_blocks: bool = True
    preserve_tables: bool = True
    min_chunk_chars: int = 30


class DocumentChunkingService:
    """Split ingested documents into structure-preserving chunks."""

    def __init__(
        self,
        max_chars: int = 1200,
        overlap_chars: int = 150,
        config: ChunkingConfig | None = None,
    ) -> None:
        if config is not None:
            resolved_max = config.max_chars
            resolved_overlap = config.overlap_chars
        else:
            resolved_max = max_chars
            resolved_overlap = overlap_chars
        if resolved_max <= 0:
            raise ValueError("max_chars must be greater than 0")
        if resolved_overlap < 0:
            raise ValueError("overlap_chars must be >= 0")
        if resolved_overlap >= resolved_max:
            raise ValueError("overlap_chars must be smaller than max_chars")
        self._config = config if config is not None else ChunkingConfig(
            max_chars=resolved_max,
            overlap_chars=resolved_overlap,
        )

    @property
    def max_chars(self) -> int:
        return self._config.max_chars

    @property
    def overlap_chars(self) -> int:
        return self._config.overlap_chars

    def chunk_document(self, document: Document) -> list[Chunk]:
        """Chunk document content with structure-aware logic according to format."""
        if document.source_format is SourceFormat.MARKDOWN:
            chunks = self._chunk_markdown_structure(document)
            if chunks:
                return chunks

        # Page-aware chunking for PDFs and presentations
        if document.source_format in (SourceFormat.PDF, SourceFormat.PPTX):
            page_chunks = self._chunk_page_aware(document)
            if page_chunks:
                return page_chunks

        if document.source_format is SourceFormat.PYTHON or document.source_uri.endswith(".py"):
            ast_chunks = self._chunk_python_ast(document)
            if ast_chunks:
                return ast_chunks

        fallback_chunks = self._chunk_fallback(document)
        if self._is_code_document(document):
            return self._annotate_code_chunks(fallback_chunks)
        return fallback_chunks

    def _is_code_document(self, document: Document) -> bool:
        if document.source_format in _CODE_FORMATS:
            return True
        return document.source_uri.lower().endswith(_CODE_URI_EXTENSIONS)

    def _annotate_code_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        for chunk in chunks:
            symbol = str(
                chunk.metadata.get("symbol_name") or _extract_polyglot_symbol(chunk.chunk_text)
            )
            if symbol and "symbol_name" not in chunk.metadata:
                chunk.metadata["symbol_name"] = symbol
            chunk.metadata.update(
                _security_metadata_fields(
                    chunk.chunk_text, symbol_name=symbol, source_uri=chunk.document_uri
                )
            )
        return chunks

    def _chunk_markdown_structure(self, document: Document) -> list[Chunk]:
        text = document.content_text.strip()
        matches = list(_HEADING_PATTERN.finditer(text))
        if not matches:
            return []

        chunks: list[Chunk] = []
        chunk_index = 0
        heading_stack: list[tuple[int, str]] = []

        # Preserve any preamble text appearing before the first Markdown heading
        if matches[0].start() > 0:
            preamble = text[: matches[0].start()].strip()
            if preamble:
                for p_split in self._split_with_overlap(preamble):
                    offset_start = text.find(p_split, 0)
                    offset_end = (
                        offset_start + len(p_split) if offset_start >= 0 else len(p_split)
                    )
                    chunks.append(
                        Chunk(
                            document_uri=document.source_uri,
                            chunk_index=chunk_index,
                            chunk_text=p_split,
                            heading_path="",
                            heading_level=0,
                            start_offset=max(0, offset_start),
                            end_offset=offset_end,
                            metadata={
                                "heading": "",
                                "heading_level": 0,
                                "heading_path": "",
                                "preamble": True,
                                "start_offset": max(0, offset_start),
                                "end_offset": offset_end,
                            },
                        )
                    )
                    chunk_index += 1

        for pos, match in enumerate(matches):
            level = len(match.group(1))
            heading_title = match.group(2).strip()

            # Update heading hierarchy stack
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading_title))
            heading_path = " > ".join(title for _, title in heading_stack)

            start = match.start()
            end = matches[pos + 1].start() if pos + 1 < len(matches) else len(text)
            section_text = text[start:end].strip()

            if len(section_text) <= self._config.max_chars:
                offset_start = text.find(section_text, start)
                offset_end = offset_start + len(section_text) if offset_start >= 0 else end
                chunk = Chunk(
                    document_uri=document.source_uri,
                    chunk_index=chunk_index,
                    chunk_text=section_text,
                    heading_path=heading_path,
                    heading_level=level,
                    start_offset=max(0, offset_start),
                    end_offset=offset_end,
                    metadata={
                        "heading": heading_title,
                        "heading_level": level,
                        "heading_path": heading_path,
                        "start_offset": max(0, offset_start),
                        "end_offset": offset_end,
                    },
                )
                chunks.append(chunk)
                chunk_index += 1
                continue

            # Split large section into atomic blocks (headings, code blocks, tables, paragraphs)
            blocks = self._split_section_into_blocks(section_text)
            accumulated_text = ""
            accumulated_start = start

            for block in blocks:
                if not accumulated_text:
                    accumulated_text = block
                elif len(accumulated_text) + 1 + len(block) <= self._config.max_chars:
                    accumulated_text = f"{accumulated_text}\n\n{block}"
                else:
                    # Emit current accumulated chunk
                    offset_start = text.find(accumulated_text, accumulated_start)
                    offset_end = (
                        offset_start + len(accumulated_text)
                        if offset_start >= 0
                        else accumulated_start + len(accumulated_text)
                    )
                    chunks.append(
                        Chunk(
                            document_uri=document.source_uri,
                            chunk_index=chunk_index,
                            chunk_text=accumulated_text,
                            heading_path=heading_path,
                            heading_level=level,
                            start_offset=max(0, offset_start),
                            end_offset=offset_end,
                            metadata={
                                "heading": heading_title,
                                "heading_level": level,
                                "heading_path": heading_path,
                                "split_from_heading_section": True,
                                "start_offset": max(0, offset_start),
                                "end_offset": offset_end,
                            },
                        )
                    )
                    chunk_index += 1
                    accumulated_start = max(0, offset_end - self._config.overlap_chars)
                    accumulated_text = block

            if accumulated_text:
                offset_start = text.find(accumulated_text, accumulated_start)
                offset_end = (
                    offset_start + len(accumulated_text)
                    if offset_start >= 0
                    else accumulated_start + len(accumulated_text)
                )
                chunks.append(
                    Chunk(
                        document_uri=document.source_uri,
                        chunk_index=chunk_index,
                        chunk_text=accumulated_text,
                        heading_path=heading_path,
                        heading_level=level,
                        start_offset=max(0, offset_start),
                        end_offset=offset_end,
                        metadata={
                            "heading": heading_title,
                            "heading_level": level,
                            "heading_path": heading_path,
                            "split_from_heading_section": True,
                            "start_offset": max(0, offset_start),
                            "end_offset": offset_end,
                        },
                    )
                )
                chunk_index += 1

        return chunks

    def _split_section_into_blocks(self, section_text: str) -> list[str]:
        """Decompose a markdown section into discrete structural blocks (paragraphs, tables, code blocks)."""
        # Split on double newline while keeping code blocks intact
        raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", section_text) if p.strip()]
        blocks: list[str] = []
        inside_code_fence = False
        current_fence_block: list[str] = []

        for p in raw_paragraphs:
            fence_count = p.count("```")
            if fence_count % 2 != 0:
                inside_code_fence = not inside_code_fence

            if inside_code_fence or fence_count > 0:
                current_fence_block.append(p)
                if not inside_code_fence:
                    blocks.append("\n\n".join(current_fence_block))
                    current_fence_block = []
            else:
                if current_fence_block:
                    current_fence_block.append(p)
                    blocks.append("\n\n".join(current_fence_block))
                    current_fence_block = []
                else:
                    blocks.append(p)

        if current_fence_block:
            blocks.append("\n\n".join(current_fence_block))

        # Further split any single block that exceeds max_chars
        refined: list[str] = []
        for b in blocks:
            if len(b) <= self._config.max_chars:
                refined.append(b)
            else:
                refined.extend(self._split_with_overlap(b))
        return refined

    def _chunk_page_aware(self, document: Document) -> list[Chunk]:
        """Detect form-feed or slide delimiters and emit page-attributed chunks."""
        text = document.content_text.strip()
        pages = _PAGE_MARKER_PATTERN.split(text)
        if len(pages) <= 1:
            return []

        chunks: list[Chunk] = []
        chunk_index = 0
        page_num = 1

        # _PAGE_MARKER_PATTERN has 1 optional capture group, so re.split yields
        # [body_0, marker_num_1_or_None, body_1, marker_num_2_or_None, ...].
        for idx, part in enumerate(pages):
            if idx % 2 == 1:
                if part and part.isdigit():
                    page_num = int(part)
                continue

            if not part:
                continue
            page_text = part.strip()
            if not page_text:
                continue

            splits = self._split_with_overlap(page_text)
            for split in splits:
                chunks.append(
                    Chunk(
                        document_uri=document.source_uri,
                        chunk_index=chunk_index,
                        chunk_text=split,
                        metadata={
                            "page_number": page_num,
                            "strategy": "page_aware",
                        },
                    )
                )
                chunk_index += 1
            page_num += 1

        return chunks

    def _chunk_fallback(self, document: Document) -> list[Chunk]:
        """Fallback character window chunking for unstructured plain text."""
        text = document.content_text.strip()
        splits = self._split_with_overlap(text)
        chunks: list[Chunk] = []
        current_pos = 0

        for index, chunk_text in enumerate(splits):
            start = text.find(chunk_text, current_pos)
            end = start + len(chunk_text) if start >= 0 else current_pos + len(chunk_text)
            current_pos = max(0, end - self._config.overlap_chars)
            chunks.append(
                Chunk(
                    document_uri=document.source_uri,
                    chunk_index=index,
                    chunk_text=chunk_text,
                    start_offset=max(0, start),
                    end_offset=end,
                    metadata={
                        "strategy": "fallback_window",
                        "start_offset": max(0, start),
                        "end_offset": end,
                    },
                )
            )
        return chunks

    def _split_with_overlap(self, text: str) -> list[str]:
        if not text:
            return []
        if len(text) <= self._config.max_chars:
            return [text]

        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + self._config.max_chars, len(text))
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end == len(text):
                break
            start = max(0, end - self._config.overlap_chars)
        return chunks

    def _chunk_python_ast(self, document: Document) -> list[Chunk]:
        """Slice Python source along top-level class/function AST boundaries with CASE-Bench metadata."""
        source = document.content_text
        if not source.strip():
            return []
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return []

        defs = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        if not defs:
            return []

        # Python's ast.lineno only splits on \r\n, \r, and \n (unlike str.splitlines
        # which also splits on \x0c, \x0b, \u2028, \u2029, \x85).
        lines = re.findall(r"[^\r\n]*(?:\r\n|\r|\n|$)", source)
        if lines and lines[-1] == "":
            lines.pop()
        line_offsets: list[int] = [0]
        for ln in lines:
            line_offsets.append(line_offsets[-1] + len(ln))

        chunks: list[Chunk] = []
        for idx, node in enumerate(defs):
            start_lineno = min(
                [node.lineno] + [dec.lineno for dec in getattr(node, "decorator_list", [])]
            )
            end_lineno = node.end_lineno or node.lineno
            start_off = line_offsets[max(0, start_lineno - 1)]
            end_off = line_offsets[min(len(lines), end_lineno)]
            chunk_text = source[start_off:end_off].strip()
            if not chunk_text:
                continue

            chunks.append(
                Chunk(
                    document_uri=document.source_uri,
                    chunk_index=idx,
                    chunk_text=chunk_text,
                    heading_path=node.name,
                    start_offset=start_off,
                    end_offset=end_off,
                    metadata={
                        "strategy": "python_ast",
                        "symbol_name": node.name,
                        **_security_metadata_fields(
                            chunk_text, symbol_name=node.name, source_uri=document.source_uri
                        ),
                        "start_offset": start_off,
                        "end_offset": end_off,
                    },
                )
            )
        return chunks
