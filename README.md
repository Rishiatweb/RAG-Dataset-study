# RAG Evaluation Dataset and QA Ranking Pipeline

This repository contains a small transcript-grounded evaluation set for testing retrieval quality in a RAG system on neural networks, transformers, and deep learning video content.

## What's Included

- `assessment_option_b.tex`: Final LaTeX write-up for the assessment submission.
- `rag_eval_dataset.json`: Curated question-answer evaluation set with grounded source spans.
- `qa_candidate_ranker.py`: Script for rubric-based ranking of QA candidates with optional human score blending.
- `ranked_qa_candidates.json`: Ranked output produced by the selection pipeline.
- `qa_selection_justification.md`: Rationale for using rubric-based ranking instead of RLHF.
- `transcripts/`: Source transcripts used to build and validate the dataset.

## Project Goal

The goal of this repo is to evaluate whether a RAG system retrieves the correct explanatory passage, not just a loosely related chunk. The selected QA pairs focus on concept-heavy questions whose answers are supported by narrow transcript spans.

## How the Ranking Works

The ranking script scores QA candidates on:

- groundedness
- conceptual value
- clarity
- specificity
- retrieval difficulty
- source diversity

It can also blend AI rubric scores with optional human review scores.

## Run the Ranker

```powershell
python qa_candidate_ranker.py --input rag_eval_dataset.json --top-k 5 --output ranked_qa_candidates.json
```

If you have human scores:

```powershell
python qa_candidate_ranker.py --input rag_eval_dataset.json --human-scores human_scores.json --top-k 5 --output ranked_qa_candidates.json
```

## Compile the LaTeX Submission

Compile `assessment_option_b.tex` with `pdflatex` locally or upload it to Overleaf.

## Push to GitHub

This folder is not initialized as a git repository yet. To push it to GitHub:

```powershell
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

If you already created the GitHub repo with a README, use this instead after `git remote add origin ...`:

```powershell
git pull origin main --allow-unrelated-histories
git push -u origin main
```
