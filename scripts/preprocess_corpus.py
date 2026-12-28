"""Extract page text, images and spatial evidence coordinates."""

import hashlib
import json
from pathlib import Path
from statistics import median

import pymupdf
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent.parent

MANIFEST_PATH = ROOT / "data" / "corpus_manifest.json"
PROCESSED_DIR = ROOT / "data" / "processed"
IMAGE_DIR = ROOT / "data" / "page_images"
PLOT_DIR = ROOT / "results" / "plots"

RECORDS_PATH = PROCESSED_DIR / "page_records.jsonl"
SUMMARY_PATH = PROCESSED_DIR / "preprocessing_summary.json"

RENDER_DPI = 150


def normalize_bbox(bbox, page):
    """Convert PDF text coordinates into normalized image coordinates."""

    rect = pymupdf.Rect(bbox) * page.rotation_matrix
    bounds = page.rect

    coords = [
        (rect.x0 - bounds.x0) / bounds.width,
        (rect.y0 - bounds.y0) / bounds.height,
        (rect.x1 - bounds.x0) / bounds.width,
        (rect.y1 - bounds.y0) / bounds.height,
    ]

    return [
        round(max(0.0, min(1.0, value)), 6)
        for value in coords
    ]


def extract_blocks(page):
    """Extract text blocks with spatial coordinates."""

    records = []

    for block in page.get_text("blocks", sort=True):

        if block[6] != 0:
            continue

        text = block[4].strip()

        if not text:
            continue

        records.append({
            "block_id": int(block[5]),
            "text": text,
            "bbox_pt": [
                round(float(value), 3)
                for value in block[:4]
            ],
            "bbox_norm": normalize_bbox(block[:4], page),
        })

    return records


def extract_words(page):
    """Extract individual words for precise citation verification."""

    records = []

    for word in page.get_text("words", sort=True):

        records.append({
            "text": word[4],
            "block_id": int(word[5]),
            "line_id": int(word[6]),
            "word_id": int(word[7]),
            "bbox_pt": [
                round(float(value), 3)
                for value in word[:4]
            ],
            "bbox_norm": normalize_bbox(word[:4], page),
        })

    return records


def process_page(page, doc_id, doc_name):
    """Create one multimodal record for a source page."""

    page_num = page.number + 1
    page_id = f"{doc_id}__p{page_num:04d}"

    text = page.get_text("text", sort=True).strip()

    blocks = extract_blocks(page)
    words = extract_words(page)

    image_path = IMAGE_DIR / f"{page_id}.png"

    pixmap = page.get_pixmap(
        dpi=RENDER_DPI,
        alpha=False,
    )

    pixmap.save(str(image_path))

    return {
        "page_id": page_id,
        "doc_id": doc_id,
        "doc_name": doc_name,
        "page_num": page_num,
        "text": text,
        "word_count": len(words),
        "block_count": len(blocks),
        "blocks": blocks,
        "words": words,
        "page_width_pt": float(page.rect.width),
        "page_height_pt": float(page.rect.height),
        "page_rotation": int(page.rotation),
        "image_path": image_path.relative_to(ROOT).as_posix(),
        "image_width": pixmap.width,
        "image_height": pixmap.height,
        "render_dpi": RENDER_DPI,
    }


def verify_source(document):
    """Ensure source PDFs match the locked corpus manifest."""

    path = ROOT / document["local_path"]

    checksum = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    if checksum != document["sha256"]:
        raise RuntimeError(
            f"Source checksum mismatch: {document['doc_name']}"
        )

    return path


def create_bbox_preview(record):
    """Generate a diagnostic image of text-block coordinates."""

    image_path = ROOT / record["image_path"]

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    draw = ImageDraw.Draw(image)
    width, height = image.size

    for block in record["blocks"]:

        x0, y0, x1, y1 = block["bbox_norm"]

        draw.rectangle(
            [
                x0 * (width - 1),
                y0 * (height - 1),
                x1 * (width - 1),
                y1 * (height - 1),
            ],
            outline="red",
            width=2,
        )

    output_path = PLOT_DIR / "preprocessing_bbox_check.png"

    image.save(output_path)

    print(f"Bounding-box preview: {output_path}")


def main():

    for directory in [
        PROCESSED_DIR,
        IMAGE_DIR,
        PLOT_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(
        MANIFEST_PATH.read_text(encoding="utf-8")
    )

    print("=" * 65)
    print("MULTIMODAL CORPUS PREPROCESSING")
    print("=" * 65)

    page_ids = set()
    word_counts = []
    total_blocks = 0
    total_pages = 0
    empty_pages = 0
    preview_record = None

    temp_path = RECORDS_PATH.with_suffix(".jsonl.tmp")

    with temp_path.open("w", encoding="utf-8") as output:

        for document in manifest["documents"]:

            path = verify_source(document)

            with pymupdf.open(path) as pdf:

                if pdf.page_count != document["page_count"]:
                    raise RuntimeError(
                        f"Page count mismatch: {path.name}"
                    )

                for page in pdf:

                    record = process_page(
                        page,
                        document["doc_id"],
                        document["doc_name"],
                    )

                    page_id = record["page_id"]

                    if page_id in page_ids:
                        raise RuntimeError(
                            f"Duplicate page ID: {page_id}"
                        )

                    page_ids.add(page_id)

                    output.write(
                        json.dumps(
                            record,
                            ensure_ascii=False,
                        ) + "\n"
                    )

                    total_pages += 1
                    word_counts.append(record["word_count"])
                    total_blocks += record["block_count"]

                    if not record["text"]:
                        empty_pages += 1

                    if page_id == "ADXL345__p0003":
                        preview_record = record

                print(
                    f"[PASS] {path.name}: "
                    f"{pdf.page_count} pages processed",
                    flush=True,
                )

    if total_pages != manifest["total_pages"]:
        raise RuntimeError("Processed page count mismatch")

    temp_path.replace(RECORDS_PATH)

    summary = {
        "document_count": manifest["document_count"],
        "total_pages": total_pages,
        "pages_with_text": total_pages - empty_pages,
        "empty_text_pages": empty_pages,
        "total_words": sum(word_counts),
        "total_text_blocks": total_blocks,
        "median_words_per_page": median(word_counts),
        "render_dpi": RENDER_DPI,
        "page_images": total_pages,
    }

    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    if preview_record is not None:
        create_bbox_preview(preview_record)

    print("\n" + "=" * 65)
    print("PREPROCESSING SUMMARY")
    print("=" * 65)

    for key, value in summary.items():
        print(f"{key:<25}: {value}")

    print("\nPREPROCESSING VALIDATION: PASS")
    print("=" * 65)


if __name__ == "__main__":
    main()
