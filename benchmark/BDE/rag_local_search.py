#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local, dependency-light retriever for the pre-built X0RAGTool stores.

The X0RAGTool folder already ships LlamaIndex persisted stores
(storage/ and storage_md_parsed/) plus bond_energies.pdf.  The project venv
does not ship llama_index / fitz, so this module reads the persisted stores
directly and exposes a small ``search(query)`` API used by the benchmark.

Each hit is a self-contained evidence string, so it can be pasted straight
into a benchmark prompt as the retrieved context.
"""

from __future__ import annotations

import ast
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_STORE = ROOT / "X0RAGTool" / "storage_md_parsed"

_DASH_CHARS = "–—−‒﹣－"
_DASH_TRANSLATION = str.maketrans({c: "-" for c in _DASH_CHARS})


def normalize_text(text: str) -> str:
    """NFKC + dash folding + whitespace folding + lowercase."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.translate(_DASH_TRANSLATION)
    text = text.replace("\u00ad", "")
    text = re.sub(r"\s+", " ", text)
    return text.casefold().strip()


# Elements that commonly appear as two-letter symbols.  Used to split a
# bond label written without a separator.
_TWO_LETTER_ELEMENTS = {
    "He", "Li", "Be", "Ne", "Na", "Mg", "Al", "Si", "Cl", "Ar", "Ca", "Sc",
    "Ti", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se",
    "Br", "Kr", "Rb", "Sr", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag",
    "Cd", "In", "Sn", "Sb", "Te", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf",
    "Ta", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At",
    "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og", "Dy", "Hf",
}
_ONE_LETTER_ELEMENTS = {
    "H", "B", "C", "N", "O", "F", "P", "S", "K", "V", "Y", "I", "W", "U",
}
_ALL_ELEMENTS = _TWO_LETTER_ELEMENTS | _ONE_LETTER_ELEMENTS


def _split_bond_tokens(raw_a: str, raw_b: str) -> tuple[str, str]:
    """Split a bond label into canonical element symbols when possible."""
    def canon(tok: str) -> str:
        tok = tok.strip()
        if len(tok) >= 2:
            return tok[0].upper() + tok[1:].lower()
        return tok.upper()

    a, b = raw_a.strip(), raw_b.strip()
    # The table may store concatenated symbols (e.g. "FSm").
    if len(a) > 2 or len(b) > 2:
        return a, b
    # If both sides are valid two-letter/one-letter element symbols, keep them.
    if canon(a) in _ALL_ELEMENTS and canon(b) in _ALL_ELEMENTS:
        return canon(a), canon(b)
    # Try to split a concatenated side, e.g. "FSm" -> ("F", "Sm").
    for sep in (a, b):
        if len(sep) > 2:
            pass
    return canon(a), canon(b)


def parse_bond_label(label: str) -> Optional[tuple[str, str]]:
    """Parse 'F-Sm', 'F–Sm', 'Sm-F', 'F Sm' ... into a canonical pair."""
    if not label:
        return None
    s = normalize_text(label)
    s = re.sub(r"[^a-z]", "", s)
    if not s:
        return None
    # Try every split point; prefer the one whose halves are valid elements.
    candidates: list[tuple[int, int, str, str]] = []
    n = len(s)
    for cut in range(1, n):
        left, right = s[:cut], s[cut:]
        if not left or not right:
            continue
        cl = left[0].upper() + left[1:].lower()
        cr = right[0].upper() + right[1:].lower()
        # Deuterium 'D' stands for hydrogen in this handbook.
        if cl == "D":
            cl = "H"
        if cr == "D":
            cr = "H"
        valid = int(cl in _ALL_ELEMENTS) + int(cr in _ALL_ELEMENTS)
        candidates.append((valid, -abs(len(left) - len(right)), cl, cr))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    best = candidates[0]
    if best[0] == 0:
        return None
    return best[2], best[3]


def _canonical_bond(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((a, b), key=lambda x: (x.casefold(), x)))


def tokenize(text: str) -> list[str]:
    text = normalize_text(text)
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", text)


# ============================================================\n# Store loading
# ============================================================


class LocalRagStore:
    """Reads a LlamaIndex persisted store without importing llama_index."""

    def __init__(self, store_dir: str | Path = DEFAULT_STORE) -> None:
        self.store_dir = Path(store_dir).resolve()
        docstore_path = self.store_dir / "docstore.json"
        vec_path = self.store_dir / "default__vector_store.json"
        if not docstore_path.exists():
            raise FileNotFoundError(f"docstore.json not found: {docstore_path}")

        docstore = json.loads(docstore_path.read_text(encoding="utf-8"))
        raw_nodes = docstore.get("docstore/data", {})
        embeddings: dict[str, list[float]] = {}
        if vec_path.exists():
            vec = json.loads(vec_path.read_text(encoding="utf-8"))
            embeddings = vec.get("embedding_dict", {}) or {}

        self.nodes: list[dict[str, Any]] = []
        for node_id, wrapper in raw_nodes.items():
            data = wrapper.get("__data__", {}) if isinstance(wrapper, dict) else {}
            text = data.get("text") or ""
            metadata = data.get("metadata", {}) or {}

            table_df = None
            if isinstance(metadata.get("table_df"), str):
                try:
                    table_df = ast.literal_eval(metadata["table_df"])
                except Exception:
                    table_df = None
            elif isinstance(metadata.get("table_df"), dict):
                table_df = metadata["table_df"]

            node = {
                "node_id": node_id,
                "text": text,
                "metadata": metadata,
                "table_df": table_df,
                "embedding": embeddings.get(node_id),
            }
            self.nodes.append(node)

        self._build_bm25()

    # -- BM25 ---------------------------------------------------

    def _build_bm25(self) -> None:
        self.doc_tokens = []
        for node in self.nodes:
            tokens = tokenize(node["text"])
            if node["table_df"] is not None:
                tokens.extend(tokenize(str(node["table_df"])))
            self.doc_tokens.append(tokens)

        self.df: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            for tok in set(tokens):
                self.df[tok] += 1
        self.avgdl = (
            sum(len(t) for t in self.doc_tokens) / len(self.doc_tokens)
            if self.doc_tokens else 1.0
        )
        self.k1 = 1.5
        self.b = 0.75

    def _bm25_scores(self, query: str) -> list[float]:
        q_tokens = tokenize(query)
        n = len(self.doc_tokens)
        if not q_tokens or n == 0:
            return [0.0] * n
        scores = []
        for tokens in self.doc_tokens:
            tf = Counter(tokens)
            dl = len(tokens) or 1
            score = 0.0
            for q in q_tokens:
                f = tf.get(q, 0)
                if f == 0:
                    continue
                idf = math.log(1.0 + (n - self.df.get(q, 0) + 0.5) / (self.df.get(q, 0) + 0.5))
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                score += idf * f * (self.k1 + 1.0) / denom
            scores.append(score)
        return scores

    # -- embeddings / vector search -----------------------------

    def _vector_scores(self, query: str, embed_fn=None) -> Optional[list[float]]:
        if embed_fn is None:
            return None
        try:
            q_vec = np.asarray(embed_fn(query), dtype=np.float32)
        except Exception:
            return None
        if q_vec.ndim != 1 or q_vec.size == 0:
            return None
        scores = []
        for node in self.nodes:
            emb = node.get("embedding")
            if not emb:
                scores.append(0.0)
                continue
            v = np.asarray(emb, dtype=np.float32)
            denom = (np.linalg.norm(q_vec) * np.linalg.norm(v)) or 1.0
            scores.append(float(np.dot(q_vec, v) / denom))
        return scores

    # -- table lookup -------------------------------------------

    @staticmethod
    def _split_table_cells(table_df: dict[str, Any]) -> list[dict[str, Any]]:
        return _split_table_cells(table_df)

    def find_bond_rows(self, query: str, limit: int = 12) -> list[dict[str, Any]]:
        """Locate rows whose bond-label cell matches a bond in the query."""
        bond = parse_bond_label(_extract_bond_phrase(query))
        if bond is None:
            return []
        want = _canonical_bond(*bond)

        hits: list[dict[str, Any]] = []
        for node in self.nodes:
            table_df = node.get("table_df")
            if not table_df:
                continue
            for rec in _split_table_cells(table_df):
                for col, cell in rec.items():
                    if not _is_bond_column(col):
                        continue
                    parsed = _parse_bond_label(cell)
                    if parsed is None:
                        continue
                    if _canonical_bond(*parsed) == want:
                        hits.append({"node": node, "row": rec})
                        break
            if len(hits) >= limit:
                break
        return hits

    # -- public API ---------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
        embed_fn=None,
        include_tables: bool = True,
    ) -> list[dict[str, Any]]:
        """Return top-k hits sorted by fused BM25 + (optional) vector score."""
        bm25 = self._bm25_scores(query)
        vec = self._vector_scores(query, embed_fn)

        # Fuse BM25 with an optional vector score (both normalized to [0,1]).
        mx_bm25 = max(bm25) if bm25 else 0.0
        bm25_norm = [b / mx_bm25 if mx_bm25 > 0 else 0.0 for b in bm25]

        if vec is not None and vec:
            mx_vec = max(vec) or 1.0
            vec_norm = [v / mx_vec for v in vec]
            fused = [0.5 * b + 0.5 * v for b, v in zip(bm25_norm, vec_norm)]
        else:
            fused = bm25_norm

        # Give nodes containing an exact table bond match a strong boost so
        # the answer-bearing row surfaces above prose chunks.
        bond_rows = self.find_bond_rows(query, limit=3)
        boost_ids = {id(h["node"]) for h in bond_rows}
        fused = [
            s + (1.0 if id(node) in boost_ids else 0.0)
            for s, node in zip(fused, self.nodes)
        ]

        order = sorted(range(len(self.nodes)), key=lambda i: fused[i], reverse=True)

        hits: list[dict[str, Any]] = []
        for idx in order[:top_k]:
            node = self.nodes[idx]
            is_bond_match = id(node) in boost_ids
            evidence = _node_to_evidence(node)
            if is_bond_match:
                # Put the matching row(s) at the top of the evidence block.
                matched = _format_bond_rows(node, query)
                if matched:
                    evidence = matched + "\n\n" + evidence
            hits.append({
                "node_id": node["node_id"],
                "score": float(fused[idx]),
                "bm25": float(bm25[idx]),
                "vector": float(vec[idx]) if vec is not None else None,
                "text": evidence,
                "is_table": node["table_df"] is not None,
                "bond_match": is_bond_match,
            })
        return hits


def _extract_bond_phrase(query: str) -> str:
    """Best-effort extraction of a bond label such as 'F-Sm' from a query."""
    if not query:
        return ""
    norm = normalize_text(query)
    # Explicit with separator, e.g. "F-Sm", "Sm–F", "Br-In", "D-K", "As-D"
    m = re.search(r"\b([A-Za-z]{1,2})\s*[-]\s*([A-Za-z]{1,2})\b", norm)
    if m:
        left, right = m.group(1), m.group(2)
        lc = left.capitalize()
        rc = right.capitalize()
        if lc == "D":
            lc = "H"
        if rc == "D":
            rc = "H"
        if lc in _ALL_ELEMENTS and rc in _ALL_ELEMENTS:
            return f"{left}-{right}"
    # Concatenated form, e.g. "F-Sm" already tried; try the pattern "X-Y bond"
    # where X/Y are in non-separated form, then fall back to a token scan.
    for tok in re.findall(r"\b[a-z]{2,4}\b", norm):
        parsed = parse_bond_label(tok)
        if parsed:
            return f"{parsed[0]}-{parsed[1]}"
    return ""


def _group_table_columns(table_df: dict[str, Any]) -> list[list[str]]:
    """Group table columns into the side-by-side sub-tables of a page.

    LlamaParse flattens a multi-column page into one column dict whose
    duplicate headers carry numbered suffixes (``A-B``, ``A-B .1`` ...).
    The suffixes on the *value* columns are unreliable, so a sub-table is
    delimited by the bond column instead: every bond column starts a new
    group, and the remaining (non-bond) columns after it join the same group
    until the next bond column.
    """
    groups: list[list[str]] = []
    current: Optional[list[str]] = None
    for col in table_df.keys():
        if not isinstance(table_df.get(col), dict):
            continue
        if _is_bond_column(col):
            current = [col]
            groups.append(current)
        elif current is not None:
            current.append(col)
    return groups


def _split_table_cells(table_df: dict[str, Any]) -> list[dict[str, Any]]:
    """Yield one record per row of each aligned sub-table."""
    records: list[dict[str, Any]] = []
    for cols in _group_table_columns(table_df):
        row_ids: list[Any] = []
        seen = set()
        for col in cols:
            inner = table_df.get(col)
            if isinstance(inner, dict):
                for rid in inner.keys():
                    if rid not in seen:
                        seen.add(rid)
                        row_ids.append(rid)
        for rid in row_ids:
            rec = {}
            for col in cols:
                inner = table_df.get(col)
                if isinstance(inner, dict):
                    rec[col] = inner.get(rid)
            records.append(rec)
    return records


def _is_bond_column(col: str) -> bool:
    """True for a column holding bond labels (e.g. 'A-B', 'A–B   ', 'A+ -B')."""
    return bool(re.match(r"\s*A\s*[–—-]\s*B\b", col)) or bool(
        re.match(r"\s*[A-Za-z\+]+\s*[–—-]\s*[A-Za-z\+]+\s*$", col)
    )


def _parse_bond_label(cell: Any) -> Optional[tuple[str, str]]:
    """Parse a bond-label *cell* (may be multi-letter like 'As−D' or 'D−As')."""
    if not isinstance(cell, str):
        return None
    s = normalize_text(cell)
    # Split on the first non-letter separator, keeping '-' as the delimiter.
    parts = [p for p in re.split(r"[^a-z]+", s) if p]
    if len(parts) < 2:
        # Could be a concatenated form like "FSm" -> parse_bond_label.
        return parse_bond_label(s)
    a, b = parts[0], parts[1]
    # Canonicalize each half to an element symbol; drop trailing digits.
    a = re.sub(r"\d+", "", a)
    b = re.sub(r"\d+", "", b)
    if not a or not b:
        return None
    ca = a[0].upper() + a[1:].lower()
    cb = b[0].upper() + b[1:].lower()
    # Deuterium 'D' has no element symbol of its own; it is used in the
    # handbook as a stand-in for hydrogen. Treat it as hydrogen when matching.
    if ca == "D":
        ca = "H"
    if cb == "D":
        cb = "H"
    if ca in _ALL_ELEMENTS and cb in _ALL_ELEMENTS:
        return ca, cb
    return None


def _clean_cell(value: Any, skip: int = 0) -> str:
    """Clean a parsed table cell (re-join decimal points LlamaParse dropped)."""
    text = str(value).strip()
    if not text or text.startswith("["):
        return text

    parts = re.split(r"(±)", text)
    out_parts: list[str] = []
    for part in parts:
        if part == "±":
            out_parts.append(part)
            continue
        tokens = part.strip().split()
        if not tokens:
            out_parts.append("")
            continue

        # Re-join split decimals inside each run of numeric tokens.
        rebuilt = [tokens[0]]
        for tok in tokens[1:]:
            if re.fullmatch(r"\d+", tok) and re.fullmatch(r"\d+", rebuilt[-1]):
                rebuilt[-1] = rebuilt[-1] + "." + tok
            else:
                rebuilt.append(tok)
        out_parts.append(" ".join(rebuilt))

    return "".join(out_parts).strip()


def _format_bond_rows(node: dict[str, Any], query: str) -> str:
    """Format the rows of *node* whose bond label matches *query*."""
    table_df = node.get("table_df")
    if not table_df:
        return ""
    bond = parse_bond_label(_extract_bond_phrase(query))
    if bond is None:
        return ""
    want = _canonical_bond(*bond)
    out = []
    for rec in LocalRagStore._split_table_cells(table_df):
        matched = False
        for col, cell in rec.items():
            if not _is_bond_column(col):
                continue
            parsed = _parse_bond_label(cell)
            if parsed and _canonical_bond(*parsed) == want:
                matched = True
                break
        if not matched:
            continue
        cells = []
        for col, cell in rec.items():
            if cell is None:
                continue
            cells.append(f"{col.strip()}={_clean_cell(cell)}")
        out.append(" ; ".join(cells))
    return "[MATCHED ROWS]\n" + "\n".join(out) if out else ""


def _node_to_evidence(node: dict[str, Any]) -> str:
    text = (node.get("text") or "").strip()
    table_df = node.get("table_df")
    if not table_df:
        return text
    # Convert the table into a markdown-ish block, one line per record.
    records = LocalRagStore._split_table_cells(table_df)
    lines = ["[TABLE]"]
    for rec in records:
        cells = [str(v).strip() for v in rec.values() if v is not None]
        if cells:
            lines.append(" | ".join(cells))
    return text + "\n\n" + "\n".join(lines)


def build_default_store() -> LocalRagStore:
    return LocalRagStore(DEFAULT_STORE)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")

    store = build_default_store()
    print(f"Loaded {len(store.nodes)} nodes from {store.store_dir}")
    q = " ".join(sys.argv[1:]) or "bond dissociation energy F-Sm"
    for hit in store.search(q, top_k=3):
        print("-" * 40)
        print(f"score={hit['score']:.4f} bm25={hit['bm25']:.4f} table={hit['is_table']}")
        print(hit["text"][:400])
