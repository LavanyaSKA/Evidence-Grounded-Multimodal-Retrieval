"""Build and validate the fixed development and evaluation benchmark."""

import json
import hashlib
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_DIR = ROOT / "data" / "benchmark"
PAGES_PATH = ROOT / "data" / "processed" / "page_records.jsonl"

# Fields:
# split | category | component | pages | question |
# answer | evidence locator | numeric rule | visual region
#
# Numeric rule: expected value;tolerance;unit
# Visual regions: approximate normalized page coordinates.

ROWS = """
eval|text|ADXL335|11|What physical force moves the accelerometer beam when the self-test input is connected to the supply voltage?|An electrostatic force moves the beam.|Self-test section|-|-
eval|text|ADXL337|11|What can be inserted into the supply line when additional power supply decoupling is necessary?|A resistor of 100 ohms or less, or a ferrite bead.|Power supply decoupling|-|-
eval|text|ADXL377|9|How should the unused self-test pin be handled during normal operation?|It may be left open or connected to ground.|Self-test section|-|-
eval|text|ADXL326|11|Why are external capacitors connected to the three acceleration output pins?|They provide low-pass filtering to reduce noise and aliasing.|Setting the bandwidth|-|-
eval|text|ADXL345|32|What two approaches are recommended to avoid reading acceleration registers while they are being updated?|Enable stream mode or synchronize the serial transaction with the DATA_READY interrupt.|Asynchronous data readings|-|-
eval|text|ADXL362|1,13|How does the ADXL362 avoid aliasing caused by sensor undersampling at low output data rates?|It samples the full sensor bandwidth at all output data rates.|General description and operating principles|-|-
eval|text|ADT7410|10|What operating state does the sensor enter immediately after completing a one-shot conversion?|Shutdown mode.|One-shot mode|-|-
eval|text|ADT7420|11|What happens to the fault count if two consecutive measurements exceed a temperature limit but the third does not?|The fault count is reset to zero.|Fault queue section|-|-
eval|text|ADT7310|12|What data is returned when the temperature register is read during a conversion in continuous read mode?|All zeros are returned.|Continuous read mode|-|-
eval|text|ADT7320|11|Can the last temperature conversion result still be retrieved while the sensor is in shutdown mode?|Yes, the last completed conversion result remains readable.|Shutdown mode|-|-

eval|table|ADXL335|3|At a 3 V supply, what is the specified maximum zero-g voltage at ZOUT in Table 1?|1.8 V.|Table 1, zero-g bias level|1.8;0;V|-
eval|table|ADXL337|3|What is the specified zero-g offset change with temperature for the Z-axis?|Plus or minus 1.6 mg per degree Celsius.|Table 1, zero-g offset versus temperature|-|-
eval|table|ADXL377|3|What is the minimum sensitivity of the acceleration outputs at a 3 V supply?|5.8 mV/g.|Table 1, sensitivity|5.8;0;mV/g|-
eval|table|ADXL326|3|What is the typical ZOUT voltage change during self-test according to the specifications table?|Positive 105 mV.|Table 1, self-test|105;0;mV|-
eval|table|ADXL345|3|In full-resolution mode, how many output bits are specified for the plus or minus 4 g range?|11 bits.|Table 1, output resolution|11;0;bits|-
eval|table|ADXL362|4|What is the typical Z-axis noise density in low-noise mode under the standard Table 1 conditions?|550 micrograms per square root hertz.|Table 1, noise performance|550;0;ug/sqrt(Hz)|-
eval|table|ADT7410|3|What is the maximum temperature accuracy error over minus 40 to 105 degrees Celsius at 4.5 to 5.5 V?|Plus or minus 0.8 degrees Celsius.|Table 1, accuracy|-|-
eval|table|ADT7420|3|What is the specified maximum accuracy error over minus 40 to 125 degrees Celsius at 4.5 to 5.5 V?|Plus or minus 0.66 degrees Celsius.|Table 1, accuracy|-|-
eval|table|ADT7310|4|What is the maximum SCLK active-edge-to-data-valid delay at supply voltages from 2.7 to 3.6 V?|80 ns.|Table 2, t6 timing parameter|80;0;ns|-
eval|table|ADT7320|4|What is the maximum specified shutdown current at a 5.5 V supply?|25 microamperes.|Table 1, shutdown current|25;0;uA|-

eval|diagram|ADXL335|9|From the typical current consumption plot, approximately how much current is consumed at a 2.5 V supply?|Approximately 280 microamperes.|Figure 21|280;15;uA|0.10,0.10,0.48,0.34
eval|diagram|ADXL337|6|In the Z-axis self-test response histogram, approximately what percentage of the population is represented by the tallest bar?|Approximately 52 percent.|Figure 8|52;5;percent|0.53,0.66,0.91,0.92
eval|diagram|ADXL377|7|In the frequency response plot near 2 kHz, which response retains higher sensitivity: the X/Y-axis response or the Z-axis response?|The X/Y-axis response.|Figure 13|-|0.54,0.35,0.94,0.60
eval|diagram|ADXL326|9|Approximately how long is the high portion of the CH1 power pulse in the typical turn-on waveform?|Approximately 5 milliseconds.|Figure 22|5;1;ms|0.57,0.10,0.91,0.35
eval|diagram|ADXL345|1|In the functional block diagram, which processing block is between the ADC and the control and interrupt logic?|The digital filter.|Figure 1|-|0.30,0.67,0.71,0.88
eval|diagram|ADXL362|1|In the functional block diagram, which processing stage receives the axis demodulator outputs before multiplexing?|The antialiasing filters.|Figure 1|-|0.27,0.73,0.76,0.90
eval|diagram|ADT7410|7|From the shutdown current versus temperature graph, approximately what current is shown at 150 degrees Celsius and 5.5 V?|Approximately 24 microamperes.|Figure 8|24;3;uA|0.55,0.41,0.91,0.64
eval|diagram|ADT7420|8|According to the shutdown current versus supply voltage graph, approximately what is the shutdown current at 4.5 V?|Approximately 3.6 microamperes.|Figure 9|3.6;0.6;uA|0.55,0.63,0.89,0.87
eval|diagram|ADT7310|6|In the top-view pin configuration, which pin is directly opposite DOUT across the package?|GND, pin 7.|Figure 5|-|0.39,0.14,0.58,0.23
eval|diagram|ADT7320|7|At a 4.0 V supply in Figure 8, approximately how much greater is the continuous-conversion current than the 1 SPS current?|Approximately 185 microamperes.|Figure 8|185;20;uA|0.55,0.37,0.91,0.61

eval|unanswerable|ADXL343|0|What is the specified minimum operating supply voltage of the ADXL343?|NOT_FOUND|Component outside the fixed document corpus.|-|-
eval|unanswerable|ADXL327|0|What typical sensitivity does the ADXL327 specify at a 3 V supply?|NOT_FOUND|Component outside the fixed document corpus.|-|-
eval|unanswerable|ADT7422|0|What temperature resolution is available in 16-bit mode on the ADT7422?|NOT_FOUND|Component outside the fixed document corpus.|-|-
eval|unanswerable|ADXL355|0|What is the typical noise density of the ADXL355?|NOT_FOUND|Component outside the fixed document corpus.|-|-
eval|unanswerable|ADT7301|0|What maximum serial clock frequency is specified for the ADT7301?|NOT_FOUND|Component outside the fixed document corpus.|-|-
eval|unanswerable|ADXL335|0|What is the default I2C slave address of the ADXL335?|NOT_FOUND|Analog-output device; no documented I2C interface.|-|-
eval|unanswerable|ADXL337|0|What is the address of the ADXL337 FIFO status register?|NOT_FOUND|Analog-output device; no documented FIFO register.|-|-
eval|unanswerable|ADXL377|0|What reset value is specified for the ADXL377 SPI data format register?|NOT_FOUND|Analog-output device; no documented SPI data format register.|-|-
eval|unanswerable|ADT7310|0|What is the I2C address of the ADT7310 when A0 and A1 are high?|NOT_FOUND|SPI temperature sensor; wrong interface premise.|-|-
eval|unanswerable|ADT7410|0|What is the SPI chip-select setup time before the SCLK edge for the ADT7410?|NOT_FOUND|I2C temperature sensor; wrong interface premise.|-|-

dev|text|ADXL335|10|How is displacement of the internal moving mass converted into an electrical sensing signal?|The moving mass changes a differential capacitance, producing an electrical signal proportional to acceleration.|Theory of operation|-|-
dev|text|ADXL345|26,30|When activity and inactivity detection are both enabled and the link bit is set, when does activity detection begin?|After inactivity has been detected.|Link bit and link mode sections|-|-
dev|text|ADXL362|28|What happens to the interrupt pins after executing a soft reset?|They enter a high-impedance mode and are held at a valid state by bus keepers.|Soft reset register|-|-

dev|table|ADXL335|4|What storage temperature range is listed in the absolute maximum ratings table?|Minus 65 to positive 150 degrees Celsius.|Table 2, storage temperature range|-|-
dev|table|ADXL345|28|Which FIFO mode is selected when bits D7 and D6 are both set to 1?|Trigger mode.|Table 37, FIFO modes|-|-
dev|table|ADT7410|4|What is the minimum SCL low pulse width in the I2C timing specifications?|1.3 microseconds.|Table 2, tLOW|1.3;0;us|-

dev|diagram|ADXL335|5|In the top-view pin configuration drawing, toward which edge of the package does the positive X-axis arrow point?|The bottom edge, toward pins 5 to 8.|Figure 2|-|0.38,0.14,0.63,0.37
dev|diagram|ADXL362|11|In the wake-up mode current consumption histogram, approximately what percentage of the population is represented by the tallest bin?|Approximately 64 percent.|Figure 26|64;5;percent|0.54,0.09,0.93,0.35
dev|diagram|ADT7420|1|Which two temperature comparators feed the INT output in the functional block diagram?|THIGH and TLOW.|Figure 1|-|0.15,0.67,0.87,0.88

dev|unanswerable|ADXL312|0|What is the maximum selectable measurement range of the ADXL312?|NOT_FOUND|Component outside the fixed document corpus.|-|-
dev|unanswerable|ADXL326|0|What is the register address used to configure the digital interrupt mapping on the ADXL326?|NOT_FOUND|Analog-output device; no documented digital interrupt mapping register.|-|-
dev|unanswerable|ADT7320|0|What is the I2C address of the ADT7320 when A0 is low and A1 is high?|NOT_FOUND|SPI temperature sensor; wrong interface premise.|-|-
"""


CATEGORY_CODES = {
    "text": "T",
    "table": "B",
    "diagram": "D",
    "unanswerable": "U",
}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():

    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)

    with PAGES_PATH.open(encoding="utf-8") as source:
        pages = {
            record["page_id"]: record
            for record in map(json.loads, source)
        }

    known_docs = {
        page["doc_id"]
        for page in pages.values()
    }

    corpus_text = "\n".join(
        page["text"] for page in pages.values()
    )

    datasets = {"dev": [], "eval": []}
    counters = Counter()
    seen_queries = set()

    for line in ROWS.strip().splitlines():

        if not line.strip():
            continue

        fields = line.split("|")

        if len(fields) != 9:
            raise ValueError(f"Invalid annotation row: {line}")

        (
            split, category, doc_id, page_field,
            query, answer, evidence, numeric_rule, bbox
        ) = [field.strip() for field in fields]

        normalized_query = query.lower().strip()

        if normalized_query in seen_queries:
            raise ValueError(f"Duplicate question: {query}")

        seen_queries.add(normalized_query)

        counters[(split, category)] += 1

        question_id = (
            f"{split[0].upper()}-"
            f"{CATEGORY_CODES[category]}"
            f"{counters[(split, category)]:02d}"
        )

        answerable = category != "unanswerable"

        if answerable:

            if doc_id not in known_docs:
                raise ValueError(f"Unknown document: {doc_id}")

            page_nums = [
                int(value)
                for value in page_field.split(",")
            ]

            gold_pages = [
                f"{doc_id}__p{number:04d}"
                for number in page_nums
            ]

            for page_id in gold_pages:

                if page_id not in pages:
                    raise ValueError(
                        f"Missing gold page: {page_id}"
                    )

            doc_name = f"{doc_id}.pdf"
            page_num = page_nums[0]
            negative_type = None

        else:

            if answer != "NOT_FOUND":
                raise ValueError("Invalid unanswerable label")

            gold_pages = []
            doc_name = None
            page_num = None

            if doc_id not in known_docs:

                negative_type = "out_of_corpus"

                pattern = (
                    r"\b" + re.escape(doc_id) + r"\b"
                )

                if re.search(
                    pattern,
                    corpus_text,
                    re.IGNORECASE,
                ):
                    raise ValueError(
                        f"Out-of-corpus identifier needs "
                        f"manual review: {doc_id}"
                    )

            else:
                negative_type = "unsupported_feature"

        grading = {"type": "semantic"}

        if numeric_rule != "-":

            value, tolerance, unit = numeric_rule.split(";")

            grading = {
                "type": "numeric",
                "expected_value": float(value),
                "absolute_tolerance": float(tolerance),
                "unit": unit,
            }

        if not answerable:
            grading = {"type": "abstention"}

        region = None

        if bbox != "-":

            region = [
                float(value)
                for value in bbox.split(",")
            ]

            if len(region) != 4:
                raise ValueError("Invalid bounding box")

            x0, y0, x1, y1 = region

            if not (
                0 <= x0 < x1 <= 1
                and 0 <= y0 < y1 <= 1
            ):
                raise ValueError(
                    f"Invalid visual region: {region}"
                )

        record = {
            "id": question_id,
            "split": split,
            "query": query,
            "category": category,
            "answerable": answerable,
            "ground_truth_answer": answer,
            "target_doc_id": doc_id,
            "doc_name": doc_name,
            "page_num": page_num,
            "gold_page_ids": gold_pages,
            "evidence_locator": evidence,
            "gold_region_norm": region,
            "grading": grading,
            "negative_type": negative_type,
        }

        datasets[split].append(record)

    for split, expected in [("dev", 3), ("eval", 10)]:

        for category in CATEGORY_CODES:

            actual = counters[(split, category)]

            if actual != expected:
                raise ValueError(
                    f"{split}/{category}: "
                    f"Expected {expected}, found {actual}"
                )

    output_files = []

    for split, records in datasets.items():

        path = BENCHMARK_DIR / f"{split}_set.json"

        content = json.dumps(
            records,
            indent=4,
            ensure_ascii=False,
        )

        if path.exists():

            if path.read_text(
                encoding="utf-8"
            ) != content:

                raise RuntimeError(
                    f"Benchmark already exists and differs: "
                    f"{path.name}"
                )

        path.write_text(
            content,
            encoding="utf-8",
        )

        output_files.append(path)

    manifest = {
        "development_questions": len(datasets["dev"]),
        "evaluation_questions": len(datasets["eval"]),
        "total_questions": sum(
            len(records)
            for records in datasets.values()
        ),
        "page_numbering": "1-based",
        "annotation_method": (
            "AI-assisted source review and visual inspection"
        ),
        "region_annotation": "Approximate figure-level boxes",
        "independent_human_review": False,
        "files": {
            path.name: file_hash(path)
            for path in output_files
        },
    }

    manifest_path = (
        BENCHMARK_DIR / "benchmark_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8",
    )

    print("=" * 65)
    print("BENCHMARK VALIDATION")
    print("=" * 65)

    for split, records in datasets.items():

        print(f"\n{split.upper()} SET")

        category_counts = Counter(
            record["category"]
            for record in records
        )

        for category in CATEGORY_CODES:
            print(
                f"{category:<20}: "
                f"{category_counts[category]}"
            )

        print(f"{'Total':<20}: {len(records)}")

    print("\n[PASS] Question counts")
    print("[PASS] Unique questions")
    print("[PASS] Gold page identifiers")
    print("[PASS] Visual region coordinate bounds")
    print("[PASS] Out-of-corpus identifier checks")
    print("[PASS] Benchmark file hashes")

    print("\nBENCHMARK VALIDATION: PASS")


if __name__ == "__main__":
    main()
