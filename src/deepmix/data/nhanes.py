from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
import urllib.parse
import html as _html
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

_NHANES_BASE = "https://wwwn.cdc.gov"


def _default_data_dir() -> Path:
    # Prefer explicit env var for reproducibility across environments.
    env = os.environ.get("DEEPMIX_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.cwd() / "data").resolve()


def nhanes_xpt_url(*, cycle: str, file: str) -> str:
    """
    Build the canonical NHANES XPT download URL.

    Examples:
      cycle="2017-2018", file="DEMO_J" -> .../Public/2017/DataFiles/DEMO_J.xpt
    """
    m = re.search(r"(?P<year>\d{4})", cycle)
    if not m:
        raise ValueError(f"Unrecognized NHANES cycle format: {cycle!r} (expected to contain a 4-digit year)")
    cycle_begin_year = m.group("year")

    file = file.strip()
    if file.lower().endswith(".xpt"):
        file = file[:-4]
    # Current (as of 2026-02-09) public download path uses the cycle begin year.
    return f"{_NHANES_BASE}/Nchs/Data/Nhanes/Public/{cycle_begin_year}/DataFiles/{file}.xpt"


def nhanes_data_page_url(*, component: str, cycle: str) -> str:
    """
    NHANES "DataPage" listing URL for a given Component and CycleBeginYear.

    Example:
      component="Demographics", cycle="2017-2018" ->
        https://wwwn.cdc.gov/Nchs/Nhanes/Search/DataPage.aspx?Component=Demographics&CycleBeginYear=2017
    """
    m = re.search(r"(?P<year>\d{4})", cycle)
    if not m:
        raise ValueError(f"Unrecognized NHANES cycle format: {cycle!r} (expected to contain a 4-digit year)")
    cycle_begin_year = m.group("year")

    qs = urllib.parse.urlencode({"Component": component, "CycleBeginYear": cycle_begin_year})
    return f"{_NHANES_BASE}/Nchs/Nhanes/Search/DataPage.aspx?{qs}"


def list_nhanes_component_files(*, component: str, cycle: str, query: str | None = None) -> list[dict[str, str]]:
    """
    Scrape NHANES DataPage to list available XPT file codes for (component, cycle).

    Returns a list of records: {file, title, data_url, doc_url}.
    """
    url = nhanes_data_page_url(component=component, cycle=cycle)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "deepmix/0.0.0 (nhanes index)",
            "Accept": "text/html,*/*",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        html = resp.read().decode("utf-8", errors="replace")

    # Parse table rows; each dataset row contains the title (left td) and data/doc links.
    # Example row snippet:
    #   <td class="text-left">Cholesterol - Total</td> ... /DataFiles/TCHOL_J.xpt ...
    tr_re = re.compile(r"<tr>(?P<tr>.*?)</tr>", re.IGNORECASE | re.DOTALL)
    title_re = re.compile(r'<td class="text-left">(?P<title>.*?)</td>', re.IGNORECASE | re.DOTALL)
    xpt_re = re.compile(
        r'href="(?P<href>/Nchs/Data/Nhanes/Public/\d{4}/DataFiles/(?P<file>[A-Za-z0-9_]+)\.xpt)"',
        re.IGNORECASE,
    )

    q = (query or "").strip().lower()
    rows: list[dict[str, str]] = []
    for m in tr_re.finditer(html):
        tr = m.group("tr")
        m_xpt = xpt_re.search(tr)
        if not m_xpt:
            continue
        file_code = m_xpt.group("file").upper()
        href = m_xpt.group("href")

        m_title = title_re.search(tr)
        title_raw = m_title.group("title") if m_title else ""
        # Strip any tags in the title cell and unescape entities.
        title_txt = re.sub(r"<[^>]+>", "", title_raw)
        title_txt = _html.unescape(title_txt).strip()

        if q:
            if q not in file_code.lower() and q not in title_txt.lower():
                continue

        data_url = f"{_NHANES_BASE}{href}"
        doc_url = data_url.rsplit(".", 1)[0] + ".htm"
        rows.append({"file": file_code, "title": title_txt, "data_url": data_url, "doc_url": doc_url})

    rows.sort(key=lambda r: r["file"])
    return rows


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_stream(url: str, out_path: Path, *, force: bool) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out_path.with_suffix(out_path.suffix + ".meta.json")

    if out_path.exists() and not force:
        # If cached, just return existing metadata (or derive minimal).
        meta: dict[str, Any] = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {}
        meta.setdefault("url", url)
        meta.setdefault("path", str(out_path))
        meta.setdefault("sha256", _sha256_path(out_path))
        meta.setdefault("bytes", out_path.stat().st_size)
        meta.setdefault("cached", True)
        return meta

    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    # Download to a temp file first, then atomically replace.
    # Note: we avoid shell `rm`/`mv` to keep this repo/tooling friendly.
    if tmp_path.exists():
        tmp_path.unlink()

    req = urllib.request.Request(
        url,
        headers={
            # CDC endpoints sometimes behave differently without a UA.
            "User-Agent": "deepmix/0.0.0 (data downloader)",
            "Accept": "*/*",
        },
    )

    sha = hashlib.sha256()
    bytes_written = 0

    started = time.time()
    with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            sha.update(chunk)
            bytes_written += len(chunk)

    elapsed_s = max(0.001, time.time() - started)
    tmp_path.replace(out_path)

    meta = {
        "url": url,
        "path": str(out_path),
        "sha256": sha.hexdigest(),
        "bytes": bytes_written,
        "downloaded_at_unix": int(time.time()),
        "download_time_sec": round(elapsed_s, 3),
        "cached": False,
    }
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta


@dataclass(frozen=True)
class NhanesDownloadSpec:
    cycle: str
    file: str

    def url(self) -> str:
        return nhanes_xpt_url(cycle=self.cycle, file=self.file)

    def local_path(self, *, data_dir: str | os.PathLike[str] | None = None) -> Path:
        base = Path(data_dir).expanduser().resolve() if data_dir else _default_data_dir()
        file = self.file.strip()
        if file.upper().endswith(".XPT"):
            file = file[:-4]
        return base / "raw" / "nhanes" / self.cycle / f"{file}.XPT"

    def download(self, *, data_dir: str | os.PathLike[str] | None = None, force: bool = False) -> Path:
        out_path = self.local_path(data_dir=data_dir)
        url = self.url()
        try:
            meta = _download_stream(url, out_path, force=force)
        except urllib.error.HTTPError as e:
            # Provide a more actionable error message for missing file codes/cycles.
            raise RuntimeError(f"NHANES download failed ({e.code}) for {url}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"NHANES download failed (network) for {url}") from e

        # Heuristic: CDC may return HTML error pages with 200 OK; catch that early.
        # Typical XPT starts with 'HEADER RECORD*******' but we do a cheap guard.
        head = out_path.read_bytes()[:128].upper()
        if b"<HTML" in head or b"<!DOCTYPE" in head:
            raise RuntimeError(
                "Downloaded content looks like HTML, not an XPT file. "
                f"Check cycle/file code: cycle={self.cycle!r}, file={self.file!r}, url={url!r}."
            )
        _ = meta  # kept for future hooks (logging, manifest aggregation)
        return out_path


def _parse_manifest(obj: Any) -> list[NhanesDownloadSpec]:
    if not isinstance(obj, list):
        raise ValueError("Manifest must be a JSON list of objects: [{cycle,file}, ...]")
    specs: list[NhanesDownloadSpec] = []
    for i, item in enumerate(obj):
        if not isinstance(item, dict):
            raise ValueError(f"Manifest item #{i} must be an object with keys 'cycle' and 'file'")
        cycle = item.get("cycle")
        file = item.get("file")
        if not isinstance(cycle, str) or not isinstance(file, str):
            raise ValueError(f"Manifest item #{i} must include string fields 'cycle' and 'file'")
        specs.append(NhanesDownloadSpec(cycle=cycle, file=file))
    return specs


def download_nhanes_manifest(
    *,
    manifest_path: Path,
    data_dir: str | os.PathLike[str] | None = None,
    force: bool = False,
) -> list[Path]:
    obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    specs = _parse_manifest(obj)
    outs: list[Path] = []
    for spec in specs:
        outs.append(spec.download(data_dir=data_dir, force=force))
    return outs
