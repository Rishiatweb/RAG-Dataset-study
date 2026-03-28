import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def load_candidates(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "qa_pairs" in data:
        return data["qa_pairs"]
    if isinstance(data, list):
        return data
    raise ValueError("Input JSON must be either a list of QA items or an object with a 'qa_pairs' key.")


def load_human_scores(path: Path | None) -> dict[int, float]:
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Human score file must be a JSON list of objects.")

    scores: dict[int, float] = {}
    for row in data:
        qid = int(row["id"])
        score = float(row["human_score"])
        scores[qid] = score
    return scores


def infer_video(source: str) -> str:
    source_upper = source.upper()
    for label in ("V1", "V2", "V3", "V4"):
        if label in source_upper:
            return label
    return "UNKNOWN"


def normalize_score(value: float, max_value: float) -> float:
    if max_value <= 0:
        return 0.0
    return max(0.0, min(1.0, value / max_value))


def heuristic_ai_score(item: dict[str, Any]) -> dict[str, float]:
    question = item["question"].strip()
    answer = item["answer"].strip()
    source = item["source"].strip()

    question_words = len(question.split())
    answer_sentences = [s for s in answer.replace("?", ".").split(".") if s.strip()]
    answer_words = len(answer.split())

    groundedness = 1.0 if "~" in source or ":" in source else 0.7

    conceptual_markers = [
        "why",
        "how",
        "role",
        "difference",
        "common idea",
        "mechanism",
        "attention",
        "weights",
        "biases",
        "representation",
    ]
    conceptual_value = 0.6 + 0.1 * sum(marker in question.lower() for marker in conceptual_markers)
    conceptual_value = min(conceptual_value, 1.0)

    clarity = 1.0
    if question_words < 6 or answer_words < 12:
        clarity -= 0.2
    if question_words > 30 or answer_words > 90:
        clarity -= 0.2
    if len(answer_sentences) < 1 or len(answer_sentences) > 4:
        clarity -= 0.2
    clarity = max(0.0, clarity)

    specificity = 1.0
    vague_terms = ["thing", "stuff", "something", "basically"]
    specificity -= 0.1 * sum(term in answer.lower() for term in vague_terms)
    specificity = max(0.0, specificity)

    retrieval_difficulty = 0.7
    if " and " in source.lower():
        retrieval_difficulty += 0.2
    if "difference" in question.lower() or "common idea" in question.lower():
        retrieval_difficulty += 0.1
    retrieval_difficulty = min(1.0, retrieval_difficulty)

    source_diversity_bonus = 1.0 if infer_video(source) != "UNKNOWN" else 0.6

    weights = {
        "groundedness": 0.25,
        "conceptual_value": 0.25,
        "clarity": 0.2,
        "specificity": 0.15,
        "retrieval_difficulty": 0.1,
        "source_diversity_bonus": 0.05,
    }

    final = (
        groundedness * weights["groundedness"]
        + conceptual_value * weights["conceptual_value"]
        + clarity * weights["clarity"]
        + specificity * weights["specificity"]
        + retrieval_difficulty * weights["retrieval_difficulty"]
        + source_diversity_bonus * weights["source_diversity_bonus"]
    )

    return {
        "groundedness": round(groundedness, 4),
        "conceptual_value": round(conceptual_value, 4),
        "clarity": round(clarity, 4),
        "specificity": round(specificity, 4),
        "retrieval_difficulty": round(retrieval_difficulty, 4),
        "source_diversity_bonus": round(source_diversity_bonus, 4),
        "ai_score": round(final * 100, 2),
    }


def rank_candidates(
    candidates: list[dict[str, Any]],
    human_scores: dict[int, float],
    top_k: int,
    ai_weight: float,
    human_weight: float,
) -> dict[str, Any]:
    ranked = []
    for item in candidates:
        qid = int(item["id"])
        ai_breakdown = heuristic_ai_score(item)
        ai_score = ai_breakdown["ai_score"]
        human_score = human_scores.get(qid)

        if human_score is None:
            final_score = ai_score
            evaluation_mode = "ai_only"
        else:
            final_score = ai_weight * ai_score + human_weight * human_score
            evaluation_mode = "blended"

        ranked.append(
            {
                **item,
                "video": infer_video(item["source"]),
                "evaluation_mode": evaluation_mode,
                "scores": {
                    **ai_breakdown,
                    "human_score": human_score,
                    "final_score": round(final_score, 2),
                },
            }
        )

    ranked.sort(key=lambda x: x["scores"]["final_score"], reverse=True)

    selected = ranked[:top_k]
    coverage = Counter(item["video"] for item in selected)

    return {
        "selection_policy": {
            "ai_weight": ai_weight,
            "human_weight": human_weight,
            "top_k": top_k,
            "note": "This is a ranking and curation pipeline, not RLHF training.",
        },
        "selected": selected,
        "all_ranked": ranked,
        "coverage_summary": dict(coverage),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rank QA candidates using AI-feedback style rubric scores and optional human evaluation scores."
    )
    parser.add_argument("--input", required=True, help="Path to QA candidates JSON.")
    parser.add_argument("--human-scores", help="Optional JSON file with [{'id': 1, 'human_score': 92}, ...].")
    parser.add_argument("--top-k", type=int, default=5, help="Number of QA pairs to select.")
    parser.add_argument("--ai-weight", type=float, default=0.4, help="Weight for AI rubric score when blending.")
    parser.add_argument("--human-weight", type=float, default=0.6, help="Weight for human score when blending.")
    parser.add_argument("--output", default="ranked_qa_candidates.json", help="Output JSON path.")
    args = parser.parse_args()

    candidates = load_candidates(Path(args.input))
    human_scores = load_human_scores(Path(args.human_scores)) if args.human_scores else {}

    result = rank_candidates(
        candidates=candidates,
        human_scores=human_scores,
        top_k=args.top_k,
        ai_weight=args.ai_weight,
        human_weight=args.human_weight,
    )

    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
