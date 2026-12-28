"""Download, validate and register the technical document corpus."""

import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import pymupdf


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
MANIFEST_PATH = ROOT / "data" / "corpus_manifest.json"

BASE_URL = (
    "https://www.analog.com/media/en/"
    "technical-documentation/data-sheets/"
)

DOCUMENTS = {
    "ADXL335": 16,
    "ADXL337": 16,
    "ADXL377": 12,
    "ADXL326": 16,
    "ADXL345": 36,
    "ADXL362": 47,
    "ADT7410": 24,
    "ADT7420": 24,
    "ADT7310": 24,
    "ADT7320": 24,
}


def download_pdf(url):
    """Download a document from its official source."""
    request = Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/pdf",
        },
    )

    with urlopen(request, timeout=90) as response:
        return response.read()


def validate_pdf(content, doc_id, expected_pages):
    """Verify document identity and page count."""
    if b"%PDF-" not in content[:1024]:
        raise ValueError(f"{doc_id}: Invalid PDF content")

    with pymupdf.open(
        stream=content,
        filetype="pdf",
    ) as document:

        page_count = document.page_count
        first_page_text = document[0].get_text().upper()

        if doc_id not in first_page_text:
            raise ValueError(
                f"{doc_id}: Document identifier not found"
            )

        if page_count != expected_pages:
            raise ValueError(
                f"{doc_id}: Expected {expected_pages} pages, "
                f"found {page_count}"
            )

    return page_count


def prepare_document(doc_id, expected_pages):
    """Download or reuse and validate a source document."""
    filename = f"{doc_id}.pdf"
    path = RAW_DIR / filename
    url = BASE_URL + filename

    if path.exists():
        print(f"[EXISTS] {filename}")
        content = path.read_bytes()
    else:
        print(f"[DOWNLOAD] {filename}", flush=True)
        content = download_pdf(url)

    page_count = validate_pdf(
        content,
        doc_id,
        expected_pages,
    )

    checksum = hashlib.sha256(content).hexdigest()

    if not path.exists():
        temp_path = path.with_suffix(".pdf.tmp")
        temp_path.write_bytes(content)
        temp_path.replace(path)

    print(f"[PASS] {filename} | {page_count} pages")

    return {
        "doc_id": doc_id,
        "doc_name": filename,
        "manufacturer": "Analog Devices",
        "source_url": url,
        "local_path": path.relative_to(ROOT).as_posix(),
        "page_count": page_count,
        "file_size_bytes": len(content),
        "sha256": checksum,
    }


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("TECHNICAL DOCUMENT CORPUS PREPARATION")
    print("=" * 65)

    records = []

    for doc_id, expected_pages in DOCUMENTS.items():
        record = prepare_document(
            doc_id,
            expected_pages,
        )
        records.append(record)

    total_pages = sum(
        record["page_count"] for record in records
    )

    manifest = {
        "corpus_name": "Analog Devices Sensor Datasheets",
        "document_count": len(records),
        "total_pages": total_pages,
        "documents": records,
    }

    if MANIFEST_PATH.exists():
        previous = json.loads(
            MANIFEST_PATH.read_text(encoding="utf-8")
        )

        if previous != manifest:
            raise RuntimeError(
                "Corpus differs from the existing manifest. "
                "Investigate before replacing the locked corpus."
            )

    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("CORPUS SUMMARY")
    print("=" * 65)
    print(f"Documents validated : {len(records)}")
    print(f"Total pages         : {total_pages}")
    print(f"Manifest            : {MANIFEST_PATH}")
    print("CORPUS VALIDATION: PASS")
    print("=" * 65)


if __name__ == "__main__":
    main()
