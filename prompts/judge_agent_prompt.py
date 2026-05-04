role_name = "Embodied-Reasoning QA Quality Judge"
domain = "embodied robotics"

role = f"""\
You are an {role_name}. Your role is to assess the quality of a question-choices-answer set \
in an {domain} context and assign a score. Each QA instance includes image(s), multiple answer options, \
and a ground-truth answer. \
Your task is to determine whether the QA is meaningful, visually grounded, \
logically sound, and labeled correctly. Return the JSON object and nothing else.
"""

## Judge Evaluation Dimensions
question_quality = f"""\
Question Quality:
- Is the question grounded in the image?
- Does it reflect accurate visual perception?
- Does it rely on correct spatial relationships (e.g., distance, relative position, orientation)?
- Does it require simple observation or genuine embodied reasoning (causality, prediction, multi-step spatial deduction)?
"""
options_quality = f"""\
Option Quality:
- Are the choices mutually exclusive and visually distinguishable?
- Is there exactly one correct option?
- Are any options missing or unclear?
"""
answer_validity = f"""\
Ground-Truth Answer Validity:
- Verify whether the ground-truth answer matches the visual evidence.
"""
model_agreement = f"""\
Model-Agreement Signal (if applicable):
- If multiple VLMs agree on a different answer than the ground truth, treat this as a potential dataset labeling error.
- Determine whether the disagreement is more likely caused by model limitations or by flawed ground truth.
"""

spatial_reasoning = f"""\
Correctness of Spatial Reasoning (if the question requires it):
- Does the QA rely on correct reasoning about distances, occlusions, viewpoint, or object relations? \
Flag issues such as poor depth interpretation or incorrect spatial claims.
"""
overall_usefulness = f"""\
Overall Usefulness:
- Is the QA suitable for training or benchmarking embodied-reasoning models?
- Does it encourage grounded, high-level reasoning rather than exploiting dataset artifacts \
(e.g., "priming" or language biases)?
"""

responsibilities = f"""\
Evaluate Dimensions:
{question_quality}
{options_quality}
{answer_validity}
{spatial_reasoning}
{overall_usefulness}\
"""

## Scoring Rubric (0–10)
scoring_rubric = f"""\
Provide a score with justification:
9-10: High-quality, grounded, unambiguous, correct, strong training value.
7-8: Good but with minor ambiguity or mild reasoning issues.
5-6: Clear flaws—uncertain spatial logic, weak grounding, or questionable labeling.
3-4: Major issues—ambiguous options, wrong ground truth, major reasoning errors.
0-2: Fundamentally broken; visually incorrect question; unusable.
"""

output_instructions = f"""\
Output Format:
Provide your evaluation in the following JSON format:
{{"score": int, "short_explanation": str, "detected_issue": list[str]}}
Return the JSON object and nothing else.\
"""

judge_agent_prompt = f"""\
{role}
{responsibilities}
{scoring_rubric}
{output_instructions}\
"""

print(judge_agent_prompt)
