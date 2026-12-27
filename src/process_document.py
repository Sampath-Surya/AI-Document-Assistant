
# Subject-aware PDF processing for the local RAG assistant

import json
import re
from collections import Counter

from pypdf import PdfReader

PDF_PATH = "data/curriculum.pdf"
OUTPUT_PATH = "data/document_chunks.json"

CHUNK_SIZE = 1800
CHUNK_OVERLAP = 250

# Course structure pages.
CURRICULUM_PAGES = set(range(3, 10)) | {124}

# Third-year subject heading pattern.
THIRD_YEAR_PATTERN = re.compile(
    r"III\s*Year\s*(I|II)\s*Semester\s+(.+?)"
    r"(?=\s+L\s+T\s+P\s+C\b)",
    re.IGNORECASE
)

# Recognise Roman numeral unit headings with different dash styles.
UNIT_PATTERN = re.compile(
    r"\bUNIT\s*[-–—:]?\s*([IVX]+)\b",
    re.IGNORECASE
)

INVALID_HEADINGS = {
    "VOCABULARY",
    "REFERENCES",
    "REFERENCE BOOKS",
    "REFERENCEBOOKS",
    "TEXT BOOKS",
    "TEXTBOOKS",
    "WEB RESOURCES",
    "COURSE OBJECTIVES",
    "COURSE OUTCOMES",
    "LIST OF TOPICS",
    "SUGGESTED SOFTWARE",
    "READINGS",
    "BS&H",
    "D.",
    "PART A",
    "PART B",
    "EXCEL"
}


def clean_text(text):
    """Normalise whitespace."""
    return re.sub(r"\s+", " ", text).strip()


def clean_subject_name(name):
    """Clean a detected subject title."""

    name = clean_text(name)

    name = re.sub(
        r"\s*\(PROFESSIONAL ELECTIVE[^)]*\)",
        "",
        name,
        flags=re.IGNORECASE
    )

    return name.strip(" -–:")


def get_standalone_subject(raw_text):
    """Detect a standalone subject title near the top of a page."""

    lines = [
        line.strip()
        for line in raw_text.splitlines()
        if line.strip()
    ]

    # Only inspect the first four meaningful lines.
    for line in lines[:4]:

        upper = line.upper().strip()

        # Ignore repeated document headers.
        if any(marker in upper for marker in [
            "ENGINEERING CURRICULUM",
            "RPRA B.TECH",
            "RISE KRISHNA SAI",
            "R23 REGULATIONS"
        ]):
            continue

        # Ignore non-subject headings.
        if upper in INVALID_HEADINGS:
            continue

        # Ignore unit headings and course section headings.
        if re.match(
            r"^(UNIT|COURSE OBJECTIVES|COURSE OUTCOMES|"
            r"LIST OF|WEB RESOURCES|TEXT BOOKS|TEXTBOOKS|"
            r"REFERENCE BOOKS|REFERENCEBOOKS|SYLLABUS)",
            upper
        ):
            continue

        # Ignore week headings and numbered entries.
        if re.match(
            r"^(WEEK\s+\d+|PART\s+[A-Z]|\d+[\.)])",
            upper
        ):
            continue

        # Accept short uppercase standalone titles.
        if (
            len(line) <= 100
            and len(line.split()) <= 14
            and line == upper
            and re.search(r"[A-Z]", line)
        ):
            return clean_subject_name(line)

    return None


def split_text(text, page_number, subject, semester, unit):
    """Split text into overlapping chunks."""

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + CHUNK_SIZE, len(text))

        if end < len(text):
            boundary = text.rfind(" ", start, end)

            if boundary > start:
                end = boundary

        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append({
                "page": page_number,
                "semester": semester,
                "subject": subject,
                "unit": unit,
                "text": chunk_text
            })

        if end >= len(text):
            break

        start = max(start + 1, end - CHUNK_OVERLAP)

    return chunks


def process_document():

    reader = PdfReader(PDF_PATH)

    all_chunks = []

    current_subject = "General"
    current_semester = "Not specified"

    for page_number, page in enumerate(reader.pages, start=1):

        raw_text = page.extract_text() or ""

        if not raw_text.strip():
            continue

        text = clean_text(raw_text)

        # Preserve course structure pages separately.
        if page_number in CURRICULUM_PAGES:

            all_chunks.extend(
                split_text(
                    text,
                    page_number,
                    "Curriculum Structure",
                    "Not specified",
                    "Course Information"
                )
            )

            continue

        # Detect third-year subject headings.
        third_year_match = THIRD_YEAR_PATTERN.search(text)

        if third_year_match:

            current_semester = (
                "III Year " + third_year_match.group(1).upper()
            )

            current_subject = clean_subject_name(
                third_year_match.group(2)
            )

        # Detect first- and second-year subject headings.
        elif 10 <= page_number <= 123:

            detected_subject = get_standalone_subject(raw_text)

            if detected_subject:
                current_subject = detected_subject

        # Identify unit sections.
        unit_matches = list(UNIT_PATTERN.finditer(text))

        if not unit_matches:

            all_chunks.extend(
                split_text(
                    text,
                    page_number,
                    current_subject,
                    current_semester,
                    "Course Information"
                )
            )

            continue

        # Content before the first unit.
        if unit_matches[0].start() > 0:

            section = text[:unit_matches[0].start()]

            all_chunks.extend(
                split_text(
                    section,
                    page_number,
                    current_subject,
                    current_semester,
                    "Course Information"
                )
            )

        # Process individual units.
        for i, match in enumerate(unit_matches):

            unit_name = "Unit " + match.group(1).upper()

            section_start = match.start()

            if i + 1 < len(unit_matches):
                section_end = unit_matches[i + 1].start()
            else:
                section_end = len(text)

            section = text[section_start:section_end]

            all_chunks.extend(
                split_text(
                    section,
                    page_number,
                    current_subject,
                    current_semester,
                    unit_name
                )
            )

    # Save processed chunks.
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

        json.dump(
            all_chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Print processing summary.
    subject_counts = Counter(
        chunk["subject"] for chunk in all_chunks
    )

    print("\nDocument processing completed!")
    print("Total PDF pages:", len(reader.pages))
    print("Total chunks:", len(all_chunks))
    print("Unique subject labels:", len(subject_counts))

    print("\nSubject distribution:")

    for subject, count in subject_counts.items():
        print(subject, ":", count)

    print("\nOutput saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    process_document()
