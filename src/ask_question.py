
# Local AI Document Assistant - Curriculum-Aware RAG

import json
import re
import time
import requests
import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = "data/document_chunks.json"
EMBEDDINGS_PATH = "data/document_embeddings.npy"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "qwen2.5:1.5b"


CURRICULUM = {
    "I": {
        "page": 8,
        "credits": 23,
        "Professional Core": [
            "Machine Learning",
            "Computer Networks",
            "Software Engineering",
            "Machine Learning Lab",
            "Computer Networks Lab"
        ],
        "Professional Elective-I": [
            "Automata Theory & Compiler Design",
            "Object Oriented Analysis and Design",
            "Soft Computing",
            "Internet of Things",
            "Any of the 12-Week SWAYAM/NPTEL courses suggested by the BoS"
        ],
        "Open Elective-I": [
            "Offered by Other Departments OR Entrepreneur Development & Venture Creation (ED&VC)"
        ],
        "Skill Enhancement": [
            "Full Stack Development-I / SWAYAM Plus Data Engineer / AI Engineer"
        ],
        "Tinkering Lab": [
            "User Interface Design using Flutter / SWAYAM Plus Android Application Development (with Flutter)"
        ],
        "Other": [
            "Evaluation of Community Service Project Internship"
        ]
    },
    "II": {
        "page": 9,
        "credits": 23,
        "Professional Core": [
            "Deep Learning",
            "Operating Systems",
            "Data Visualization",
            "Deep Learning Lab",
            "Data Visualization Lab"
        ],
        "Professional Elective-II": [
            "Social Media Analytics",
            "Cryptography & Network Security",
            "Recommender Systems",
            "Cloud Computing",
            "Sensor Networks"
        ],
        "Professional Elective-III": [
            "Software Project Management",
            "Quantum Computing",
            "Computer Vision",
            "NoSQL databases",
            "Any of the 12-Week SWAYAM/NPTEL courses suggested by the BoS"
        ],
        "Open Elective-II": [
            "Open Elective-II (options not specified on this page)"
        ],
        "Skill Enhancement": [
            "Soft skills"
        ],
        "Audit Course": [
            "Technical Paper Writing & IPR"
        ]
    }
}


def normalize_text(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def detect_filters(question, chunks):
    subjects = sorted(
        {chunk["subject"] for chunk in chunks},
        key=len,
        reverse=True
    )

    normalized_question = normalize_text(question)
    detected_subject = None

    for subject in subjects:
        if subject in ("General", "Curriculum Structure"):
            continue

        if normalize_text(subject) in normalized_question:
            detected_subject = subject
            break

    unit_match = re.search(
        r"\bunit\s*[-:]?\s*(I{1,3}|IV|V)\b",
        question,
        re.IGNORECASE
    )

    detected_unit = None

    if unit_match:
        detected_unit = "Unit " + unit_match.group(1).upper()

    return detected_subject, detected_unit


def detect_semester(question):
    q = question.lower()

    first_patterns = [
        "first semester", "1st semester",
        "semester i", "semester 1", "i semester"
    ]

    second_patterns = [
        "second semester", "2nd semester",
        "semester ii", "semester 2", "ii semester"
    ]

    first = any(pattern in q for pattern in first_patterns)
    second = any(pattern in q for pattern in second_patterns)

    if first and not second:
        return "I"

    if second and not first:
        return "II"

    return None


def answer_curriculum_question(question):
    q = question.lower()
    normalized = normalize_text(question)

    semester = detect_semester(question)

    # Detect questions that refer to both semesters.
    mentions_both = (
        "both semesters" in q
        or "both semester" in q
        or (
            any(term in q for term in [
                "first semester", "1st semester",
                "semester i", "semester 1"
            ])
            and any(term in q for term in [
                "second semester", "2nd semester",
                "semester ii", "semester 2"
            ])
        )
        or (
            "first and second" in q
            and "semester" in q
        )
        or (
            "first vs second" in q
            and "semester" in q
        )
    )

    asks_third_year = any(term in normalized for term in [
        "thirdyear", "3rdyear", "iiiyear"
    ])

    curriculum_terms = [
        "professional core",
        "professional elective",
        "open elective",
        "skill enhancement",
        "curriculum structure",
        "credit",
        "compulsory",
        "mandatory",
        "audit course",
        "tinkering lab",
        "lab courses"
    ]

    has_curriculum_term = any(
        term in q for term in curriculum_terms
    )

    if not (
        asks_third_year
        or mentions_both
        or (semester and has_curriculum_term)
    ):
        return None

    if mentions_both or (asks_third_year and not semester):
        selected = CURRICULUM
    elif semester:
        selected = {semester: CURRICULUM[semester]}
    else:
        selected = CURRICULUM

    asks_credits = "credit" in q

    asks_core = any(term in q for term in [
        "professional core",
        "compulsory",
        "mandatory",
        "core subjects",
        "core courses"
    ])

    asks_professional_electives = "professional elective" in q
    asks_open_electives = "open elective" in q
    asks_skill = "skill enhancement" in q
    asks_audit = "audit course" in q
    asks_labs = "lab courses" in q or "laboratory courses" in q

    requested_categories = []

    if asks_core:
        requested_categories.append("Professional Core")

    if asks_professional_electives:
        requested_categories.extend([
            "Professional Elective-I",
            "Professional Elective-II",
            "Professional Elective-III"
        ])

    if asks_open_electives:
        requested_categories.extend([
            "Open Elective-I",
            "Open Elective-II"
        ])

    if asks_skill:
        requested_categories.append("Skill Enhancement")

    if asks_audit:
        requested_categories.append("Audit Course")

    if asks_labs:
        requested_categories.extend([
            "Professional Core",
            "Tinkering Lab"
        ])

    if not requested_categories and not asks_credits:
        requested_categories = [
            "Professional Core",
            "Professional Elective-I",
            "Professional Elective-II",
            "Professional Elective-III",
            "Open Elective-I",
            "Open Elective-II",
            "Skill Enhancement",
            "Tinkering Lab",
            "Other",
            "Audit Course"
        ]

    answer_parts = []
    source_pages = []

    for sem, details in selected.items():
        source_pages.append(details["page"])

        answer_parts.append(
            f"\nThird Year - {sem} Semester"
        )

        if asks_credits:
            answer_parts.append(
                f"Total Credits: {details['credits']}"
            )

        for category in requested_categories:
            if category not in details:
                continue

            answer_parts.append(f"\n{category}:")

            for item in details[category]:
                answer_parts.append(f"- {item}")

    return "\n".join(answer_parts), source_pages


def retrieve_passages(question, model, top_k=5):
    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    embeddings = np.load(EMBEDDINGS_PATH)

    subject, unit = detect_filters(question, chunks)

    candidates = []

    for index, chunk in enumerate(chunks):
        if subject and chunk["subject"] != subject:
            continue

        if unit and chunk["unit"] != unit:
            continue

        candidates.append(index)

    if not candidates:
        candidates = list(range(len(chunks)))

    question_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )

    similarities = embeddings[candidates] @ question_embedding[0]
    top_indices = np.argsort(similarities)[::-1][:top_k]

    retrieved = []

    for position in top_indices:
        index = candidates[position]

        retrieved.append({
            "page": chunks[index]["page"],
            "subject": chunks[index]["subject"],
            "unit": chunks[index]["unit"],
            "text": chunks[index]["text"],
            "similarity": float(similarities[position])
        })

    return retrieved, subject, unit


def generate_answer(question, passages):
    context = ""

    for number, passage in enumerate(passages, start=1):
        context += (
            f"\nPassage {number}\n"
            f"Page: {passage['page']}\n"
            f"Subject: {passage['subject']}\n"
            f"Unit: {passage['unit']}\n"
            f"Content: {passage['text']}\n"
        )

    prompt = f"""
You are a document question-answering assistant.

Answer using ONLY the supplied document passages.

Rules:
1. Do not use outside knowledge.
2. Do not invent facts.
3. If information is missing, say so.
4. Keep the answer clear and organised.

DOCUMENT PASSAGES:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1}
        },
        timeout=300
    )

    response.raise_for_status()

    return response.json()["response"].strip()


def main():
    question = input("Ask something about your syllabus: ")

    start_time = time.time()

    curriculum_result = answer_curriculum_question(question)

    if curriculum_result:
        answer, source_pages = curriculum_result

        print("\n" + "=" * 60)
        print("ANSWER")
        print("=" * 60)
        print(answer)

        print("\nSources:", ", ".join(
            f"[Page {page}]" for page in source_pages
        ))

        print(
            f"\nTotal response time: "
            f"{time.time() - start_time:.2f} seconds"
        )

        return

    print("\nLoading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")

    print("\nRetrieving relevant passages...")

    passages, subject, unit = retrieve_passages(
        question,
        model
    )

    if subject:
        print("Detected subject:", subject)

    if unit:
        print("Detected unit:", unit)

    print("\nGenerating answer with local Qwen model...")

    answer = generate_answer(question, passages)

    source_pages = sorted(set(p["page"] for p in passages))

    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)
    print(answer)

    print("\nSources:", ", ".join(
        f"[Page {page}]" for page in source_pages
    ))

    print("\n" + "=" * 60)
    print("RETRIEVED SOURCES")
    print("=" * 60)

    for passage in passages:
        print(
            f"Page {passage['page']} | "
            f"Subject: {passage['subject']} | "
            f"Unit: {passage['unit']} | "
            f"Similarity: {passage['similarity']:.4f}"
        )

    print(
        f"\nTotal response time: "
        f"{time.time() - start_time:.2f} seconds"
    )


if __name__ == "__main__":
    main()
