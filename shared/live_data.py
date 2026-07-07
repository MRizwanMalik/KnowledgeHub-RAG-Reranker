"""
Live open-data fetchers for portfolio RAG apps.

All sources are public APIs or Hugging Face datasets — no API keys required.
"""
from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from typing import Any

import requests

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "MRizwanMalik-Portfolio/1.0 (educational)"})


def _get_json(url: str, *, params: dict[str, Any] | None = None, timeout: int = 30) -> Any:
    r = _SESSION.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _get_text(url: str, *, timeout: int = 30) -> str:
    r = _SESSION.get(url, timeout=timeout)
    r.raise_for_status()
    return r.text


# --- Wikipedia -----------------------------------------------------------------

def fetch_wikipedia_summaries(topics: list[str], *, lang: str = "en") -> list[str]:
    docs: list[str] = []
    for topic in topics:
        try:
            data = _get_json(
                f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(topic)}"
            )
            title = data.get("title", topic)
            extract = data.get("extract", "")
            if extract:
                docs.append(f"Wikipedia — {title}: {extract}")
        except Exception:
            continue
        time.sleep(0.1)
    return docs


# --- iFixit --------------------------------------------------------------------

def fetch_ifixit_guides(query: str, *, limit: int = 5) -> list[str]:
    docs: list[str] = []
    try:
        data = _get_json(
            "https://www.ifixit.com/api/2.0/search/" + requests.utils.quote(query),
            params={"filter": "guide"},
        )
        for guide in (data.get("results") or [])[:limit]:
            title = guide.get("title", "")
            summary = guide.get("summary", "") or guide.get("description", "")
            url = guide.get("url", "")
            docs.append(f"iFixit guide: {title}. {summary} URL: {url}")
    except Exception:
        pass
    return docs


def fetch_ifixit_device_catalog(queries: list[str] | None = None, limit_per_query: int = 8) -> list[str]:
    """Search iFixit devices + guides; returns RAG-ready text rows."""
    queries = queries or [
        "iPhone",
        "Samsung Galaxy",
        "MacBook",
        "television",
        "refrigerator",
        "washing machine",
        "PlayStation",
        "laptop battery",
    ]
    docs: list[str] = []
    for q in queries:
        try:
            data = _get_json(
                "https://www.ifixit.com/api/2.0/search/" + requests.utils.quote(q),
                params={"filter": "device"},
            )
            for dev in (data.get("results") or [])[:limit_per_query]:
                title = dev.get("title", "")
                summary = dev.get("summary", "") or dev.get("description", "")
                url = dev.get("url", "")
                docs.append(
                    f"iFixit device: {title}. Category query: {q}. "
                    f"Summary: {summary}. URL: {url}"
                )
        except Exception:
            continue
        time.sleep(0.12)
    return docs


# --- OpenFDA -------------------------------------------------------------------

def fetch_openfda_recalls(query: str, *, limit: int = 5) -> list[str]:
    docs: list[str] = []
    try:
        data = _get_json(
            "https://api.fda.gov/device/recall.json",
            params={"search": f"product_description:{query}", "limit": limit},
        )
        for item in data.get("results", []):
            desc = item.get("product_description", "")
            reason = item.get("reason_for_recall", "")
            date = item.get("recall_initiation_date", "")
            docs.append(f"FDA recall ({date}): {desc}. Reason: {reason}")
    except Exception:
        pass
    return docs


# --- NIH -----------------------------------------------------------------------

def fetch_nih_conditions(query: str, *, limit: int = 5) -> list[str]:
    docs: list[str] = []
    try:
        data = _get_json(
            "https://clinicaltables.nlm.nih.gov/api/conditions/v3/search",
            params={"terms": query, "maxList": limit},
        )
        for name in (data[3] or [])[:limit]:
            label = name[0] if isinstance(name, (list, tuple)) else str(name)
            docs.append(f"NIH condition listing: {label}")
    except Exception:
        pass
    return docs


def fetch_nih_drugs(query: str, *, limit: int = 3) -> list[str]:
    docs: list[str] = []
    try:
        data = _get_json(
            "https://clinicaltables.nlm.nih.gov/api/rxterms/v3/search",
            params={"terms": query, "maxList": limit},
        )
        for name in (data[3] or [])[:limit]:
            label = name[0] if isinstance(name, (list, tuple)) else str(name)
            docs.append(f"NIH RxTerms drug: {label}")
    except Exception:
        pass
    return docs


# --- arXiv ---------------------------------------------------------------------

def fetch_arxiv_papers(query: str, *, limit: int = 5) -> list[str]:
    docs: list[str] = []
    try:
        url = (
            "http://export.arxiv.org/api/query?"
            f"search_query=all:{requests.utils.quote(query)}&start=0&max_results={limit}"
        )
        root = ET.fromstring(_get_text(url))
        ns = {"a": "http://www.w3.org/2005/Atom"}
        for entry in root.findall("a:entry", ns)[:limit]:
            title = (entry.findtext("a:title", default="", namespaces=ns) or "").strip()
            summary = (entry.findtext("a:summary", default="", namespaces=ns) or "").strip()
            if summary:
                docs.append(f"arXiv — {title}: {summary[:1200]}")
    except Exception:
        pass
    return docs


# --- GitHub --------------------------------------------------------------------

def fetch_github_repo_files(
    owner: str,
    repo: str,
    *,
    extensions: tuple[str, ...] = (".cs", ".py", ".md", ".txt"),
    max_files: int = 20,
    max_chars: int = 4000,
) -> list[str]:
    docs: list[str] = []
    try:
        tree = _get_json(f"https://api.github.com/repos/{owner}/{repo}/git/trees/main?recursive=1")
        paths = [
            n["path"]
            for n in tree.get("tree", [])
            if n.get("type") == "blob" and any(n["path"].endswith(ext) for ext in extensions)
        ]
        for path in paths[:max_files]:
            try:
                raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/main/{path}"
                content = _get_text(raw_url)[:max_chars]
                docs.append(f"GitHub {owner}/{repo} — {path}\n```\n{content}\n```")
            except Exception:
                continue
            time.sleep(0.15)
    except Exception as exc:
        docs.append(f"GitHub fetch skipped for {owner}/{repo}: {exc}")
    return docs


# --- Hugging Face datasets (no Kaggle API) ------------------------------------

def fetch_hf_code_search_net(language: str = "csharp", limit: int = 40) -> list[str]:
    """Real code snippets from CodeSearchNet on Hugging Face."""
    docs: list[str] = []
    try:
        from datasets import load_dataset

        try:
            ds = load_dataset("code-search-net/code_search_net", language, split="train")
        except Exception:
            ds = load_dataset("Nan-Do/code-search-net", language, split="train")
        for i, row in enumerate(ds):
            if i >= limit:
                break
            code = str(row.get("whole_func_string") or row.get("code") or "").strip()
            doc = str(row.get("func_documentation_string") or row.get("func_name") or "").strip()
            path = str(row.get("path") or row.get("repo_name") or f"snippet_{i}")
            if code:
                docs.append(
                    f"CodeSearchNet ({language}) — {path}\n"
                    f"Documentation: {doc[:400]}\n```\n{code[:2000]}\n```"
                )
    except Exception as exc:
        docs.append(f"HF CodeSearchNet fetch skipped: {exc}")
    return docs


def fetch_hf_medical_qa(limit: int = 120) -> list[dict[str, str]]:
    """Medical Meadow MedQA rows from Hugging Face."""
    rows: list[dict[str, str]] = []
    try:
        from datasets import load_dataset

        ds = load_dataset("medalpaca/medical_meadow_medqa", split="train")
        for i, row in enumerate(ds):
            if i >= limit:
                break
            instr = str(row.get("instruction") or row.get("input") or "").strip()
            resp = str(row.get("output") or row.get("response") or "").strip()
            if instr and resp:
                rows.append({"instruction": instr, "response": resp, "topic": "medqa"})
    except Exception:
        pass
    return rows


def fetch_hf_scifact_corpus(limit: int = 80) -> list[str]:
    """Scientific claim corpus from BeIR/scifact (HF)."""
    docs: list[str] = []
    try:
        from datasets import load_dataset

        ds = load_dataset("BeIR/scifact", "corpus", split="corpus")
        for i, row in enumerate(ds):
            if i >= limit:
                break
            title = str(row.get("title", "")).strip()
            text = str(row.get("text", "")).strip()
            if text:
                docs.append(f"SciFact corpus — {title}: {text[:1800]}")
    except Exception as exc:
        docs.append(f"HF SciFact fetch skipped: {exc}")
    return docs


def fetch_hf_alpaca_samples(limit: int = 80) -> list[dict[str, str]]:
    """Instruction rows from tatsu-lab/alpaca (HF)."""
    rows: list[dict[str, str]] = []
    try:
        from datasets import load_dataset

        ds = load_dataset("tatsu-lab/alpaca", split="train")
        for i, row in enumerate(ds):
            if i >= limit:
                break
            instr = str(row.get("instruction", "")).strip()
            inp = str(row.get("input", "")).strip()
            resp = str(row.get("output", "")).strip()
            if not instr or not resp:
                continue
            full = f"{instr}\n\nInput:\n{inp}" if inp else instr
            rows.append({"instruction": full, "response": resp})
    except Exception:
        pass
    return rows


# --- Hugging Face Dolly samples (for LoRA) ------------------------------------

def fetch_dolly_instruction_samples(limit: int = 200) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    try:
        from datasets import load_dataset

        ds = load_dataset("databricks/databricks-dolly-15k", split="train")
        for i, row in enumerate(ds):
            if i >= limit:
                break
            instr = str(row.get("instruction", "")).strip()
            ctx = str(row.get("context", "")).strip()
            resp = str(row.get("response", "")).strip()
            if not instr or not resp:
                continue
            prompt = f"{instr}\n\nContext:\n{ctx}" if ctx else instr
            rows.append({"instruction": prompt, "response": resp})
    except Exception:
        pass
    return rows
