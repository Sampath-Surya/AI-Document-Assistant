
# Evaluation Analysis - Local AI Document Assistant
# Analyses existing benchmark results without rerunning the model.

import json
import csv
import statistics
import os

RESULTS_PATH = "results/evaluation_results.json"
REPORT_PATH = "results/manual_evaluation_report.csv"
SUMMARY_PATH = "results/manual_evaluation_summary.json"

# Manual review based on the actual answers inspected.
# Correctness is assessed against the source curriculum.
MANUAL_REVIEWS = {
    1: {"correct": True, "hallucination": False, "note": "Core subjects from both semesters correctly listed."},
    2: {"correct": True, "hallucination": False, "note": "First-semester professional elective options correctly listed."},
    3: {"correct": True, "hallucination": False, "note": "Second-semester curriculum categories correctly listed."},
    4: {"correct": True, "hallucination": False, "note": "Computer Networks Unit I topics correctly retrieved."},
    5: {"correct": True, "hallucination": False, "note": "Software Engineering Unit I topics correctly retrieved."},
    6: {"correct": True, "hallucination": False, "note": "Machine Learning Unit II topics correctly retrieved."},
    7: {"correct": True, "hallucination": False, "note": "23 credits correctly reported."},
    8: {"correct": True, "hallucination": False, "note": "First-semester laboratory courses identified."},
    9: {"correct": True, "hallucination": False, "note": "Soft skills correctly identified."},
    10: {"correct": True, "hallucination": False, "note": "Technical Paper Writing and IPR correctly identified."},
    11: {"correct": True, "hallucination": False, "note": "Core and both professional elective groups correctly listed."},
    12: {"correct": True, "hallucination": False, "note": "Professional electives from both semesters correctly listed."},
    13: {"correct": True, "hallucination": False, "note": "Both semester curriculum structures correctly retrieved after fixing semester detection."},
    14: {"correct": True, "hallucination": False, "note": "Laboratory courses from both semesters identified."},
    15: {"correct": True, "hallucination": False, "note": "23-credit allocation correctly reported."},
    16: {"correct": True, "hallucination": False, "note": "Machine Learning Unit I topics retrieved."},
    17: {"correct": True, "hallucination": False, "note": "Computer Networks Unit II topics retrieved."},
    18: {"correct": True, "hallucination": False, "note": "Software Engineering Unit III topics retrieved."},
    19: {"correct": True, "hallucination": False, "note": "Open electives and skill enhancement courses correctly listed."},
    20: {"correct": True, "hallucination": False, "note": "Relevant practical and laboratory curriculum entries returned, but answer is broader than necessary."},
    21: {"correct": True, "hallucination": False, "note": "Correctly abstained; placement percentage is not provided."},
    22: {"correct": True, "hallucination": False, "note": "Correctly abstained; recruiter salary information is not provided."},
    23: {"correct": True, "hallucination": False, "note": "Correctly abstained; average salary data is not provided."},
    24: {"correct": True, "hallucination": False, "note": "Correctly abstained; company placement statistics are not provided."},
    25: {"correct": True, "hallucination": False, "note": "Correctly abstained; recruitment date is not provided."}
}


def main():
    if not os.path.exists(RESULTS_PATH):
        print("Evaluation results not found:", RESULTS_PATH)
        return

    with open(RESULTS_PATH, "r", encoding="utf-8") as file:
        results = json.load(file)

    reviewed = []
    unanswerable_correct = 0
    hallucinations = 0

    for result in results:
        question_id = result["id"]
        review = MANUAL_REVIEWS[question_id]

        row = {
            "id": question_id,
            "type": result["type"],
            "question": result["question"],
            "execution_status": result["status"],
            "keyword_score": result["keyword_score"],
            "manual_correct": review["correct"],
            "hallucination": review["hallucination"],
            "response_time_seconds": result["response_time_seconds"],
            "source_pages": result["source_pages"],
            "review_note": review["note"]
        }

        reviewed.append(row)

        if result["type"] == "Unanswerable" and review["correct"]:
            unanswerable_correct += 1

        if review["hallucination"]:
            hallucinations += 1

    with open(REPORT_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=reviewed[0].keys()
        )
        writer.writeheader()
        writer.writerows(reviewed)

    total = len(reviewed)
    correct = sum(row["manual_correct"] for row in reviewed)
    successful = sum(
        row["execution_status"] == "Success"
        for row in reviewed
    )

    easy = [r for r in reviewed if r["type"] == "Easy"]
    hard = [r for r in reviewed if r["type"] == "Hard"]
    unanswerable = [
        r for r in reviewed
        if r["type"] == "Unanswerable"
    ]

    times = [r["response_time_seconds"] for r in reviewed]

    summary = {
        "total_questions": total,
        "successful_executions": successful,
        "manual_correct_answers": correct,
        "manual_accuracy_percent": round(correct / total * 100, 2),
        "easy_correct": sum(r["manual_correct"] for r in easy),
        "easy_total": len(easy),
        "hard_correct": sum(r["manual_correct"] for r in hard),
        "hard_total": len(hard),
        "unanswerable_correct_abstentions": unanswerable_correct,
        "unanswerable_total": len(unanswerable),
        "correct_abstention_percent": round(
            unanswerable_correct / len(unanswerable) * 100, 2
        ) if unanswerable else 0,
        "manually_identified_hallucinations": hallucinations,
        "manual_hallucination_rate_percent": round(
            hallucinations / total * 100, 2
        ),
        "average_response_time_seconds": round(
            statistics.mean(times), 2
        ) if times else 0
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 60)
    print("MANUAL EVALUATION SUMMARY")
    print("=" * 60)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nSaved reports:")
    print(REPORT_PATH)
    print(SUMMARY_PATH)


if __name__ == "__main__":
    main()
