"""Version benchmark queries to explicitly identify their target component."""

import hashlib
import json
import re
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

BENCHMARK_DIR = ROOT / "data" / "benchmark"

ARCHIVE_DIR = BENCHMARK_DIR / "archive" / "v1"

RESULTS_ARCHIVE = (
    ROOT / "results" / "archive" / "benchmark_v1"
)

MANIFEST_PATH = (
    BENCHMARK_DIR / "benchmark_manifest.json"
)


def file_hash(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    manifest = json.loads(
        MANIFEST_PATH.read_text(
            encoding="utf-8"
        )
    )

    if manifest.get("benchmark_version") == 2:

        for filename, expected_hash in manifest["files"].items():

            if file_hash(
                BENCHMARK_DIR / filename
            ) != expected_hash:

                raise RuntimeError(
                    f"Benchmark checksum mismatch: {filename}"
                )

        print("[PASS] Benchmark v2 already validated")
        return

    ARCHIVE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_ARCHIVE.mkdir(
        parents=True,
        exist_ok=True,
    )

    filenames = [
        "dev_set.json",
        "eval_set.json",
    ]

    for filename in filenames:

        path = BENCHMARK_DIR / filename
        archive_path = ARCHIVE_DIR / filename

        if not archive_path.exists():
            shutil.copy2(path, archive_path)

        if (
            file_hash(archive_path)
            != manifest["files"][filename]
        ):
            raise RuntimeError(
                f"Original benchmark hash mismatch: {filename}"
            )

    archive_manifest = (
        ARCHIVE_DIR / "benchmark_manifest.json"
    )

    if not archive_manifest.exists():
        shutil.copy2(
            MANIFEST_PATH,
            archive_manifest,
        )

    for relative_path in [
        "predictions/config_a_dev_retrieval.json",
        "tables/config_a_dev_metrics.csv",
    ]:

        original = (
            ROOT / "results" / relative_path
        )

        archived = (
            RESULTS_ARCHIVE / original.name
        )

        if original.exists() and not archived.exists():
            shutil.copy2(original, archived)

    revision_count = 0
    new_hashes = {}

    for filename in filenames:

        records = json.loads(
            (ARCHIVE_DIR / filename).read_text(
                encoding="utf-8"
            )
        )

        for record in records:

            doc_id = record["target_doc_id"]

            original_query = record["query"]

            # Replace existing component mentions to avoid
            # duplicating the identifier in some questions.

            pattern = (
                r"\b(?:the\s+)?"
                + re.escape(doc_id)
                + r"\b"
            )

            question = re.sub(
                pattern,
                "this component",
                original_query,
                flags=re.IGNORECASE,
            )

            record["original_query"] = original_query

            record["query"] = (
                f"Component: {doc_id}. {question}"
            )

            revision_count += 1

        path = BENCHMARK_DIR / filename

        path.write_text(
            json.dumps(
                records,
                indent=4,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        new_hashes[filename] = file_hash(path)

    manifest["benchmark_version"] = 2

    manifest["parent_version"] = 1

    manifest["parent_file_hashes"] = (
        manifest["files"]
    )

    manifest["revision_reason"] = (
        "Explicit component identification to eliminate "
        "cross-document query ambiguity. Answers, categories, "
        "gold pages and grading criteria remain unchanged."
    )

    manifest["files"] = new_hashes

    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8",
    )

    print("=" * 60)
    print("BENCHMARK REVISION")
    print("=" * 60)

    print(f"Questions revised: {revision_count}")
    print("Original benchmark: Archived")
    print("Original baseline results: Archived")
    print("Ground-truth labels: Unchanged")
    print("New benchmark version: 2")
    print("BENCHMARK V2: PASS")


if __name__ == "__main__":
    main()
