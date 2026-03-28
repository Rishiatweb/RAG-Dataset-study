## Why RLHF is not the best fit here

Using "reinforcement learning from AI feedback" is usually not the right method for selecting the best question-answer pairs in a gold evaluation dataset.

RLHF is primarily a model-training procedure. It is useful when you want to optimize a model policy over many iterations using a reward signal. In this task, we are not training a model policy; we are curating a small, high-quality benchmark. That makes the problem closer to ranking, filtering, and agreement analysis than reinforcement learning.

For assessment and dataset construction, a better approach is:

1. Use a fixed evaluation rubric to score each QA pair.
2. Score each candidate with an AI judge or deterministic heuristics.
3. Collect human ratings for a smaller reviewed subset.
4. Combine AI and human scores with transparent weights.
5. Select the top `x` items only after checking diversity and source coverage constraints.

This is better than RLHF because it is:

- More interpretable: each criterion has a visible score.
- Easier to audit: humans can inspect why an item ranked highly.
- Cheaper and faster: no policy training loop is required.
- Better aligned with benchmark curation: we want stable selection, not reward optimization.

## Recommended evaluation criteria

Each QA pair should be graded on:

- Groundedness: answer is supported by the transcript.
- Conceptual value: tests understanding rather than trivia.
- Clarity: wording is readable and unambiguous.
- Specificity: answer is neither too vague nor too broad.
- Retrieval difficulty: wrong-but-related chunks are plausible, so the item meaningfully tests retrieval.
- Diversity fit: helps maintain coverage across videos and concepts.

## Recommended selection procedure

1. Generate a larger candidate pool, for example 20 to 50 QA pairs.
2. Score all candidates with an AI-feedback rubric.
3. Ask humans to review the top band, for example the top 10 to 15.
4. Compute a blended score such as:

   `final_score = 0.4 * ai_score + 0.6 * human_score`

5. Enforce constraints after scoring:

- At least one item from V1
- At least one item from V2
- At least one item from V3 or V4
- At least one cross-concept item

## When RL-style ranking could help

If you later scale this into thousands of candidate QA pairs, you could borrow one RLHF-style idea: preference data. For example, humans could compare two QA candidates and mark which one is better. But even then, a reward model or pairwise ranker is usually more appropriate than full reinforcement learning.

## Bottom line

For this assessment workflow, use rubric-based ranking plus human review, not RLHF. If you want an "AI feedback" script, treat it as an automated judge that scores and ranks candidates before final human selection.
