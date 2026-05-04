import os, sys
sys.path.append(os.getcwd())
from prompts.prompt import role


domain = "embodied robotics"
score_rubric = f"""Score Rubric
9-10: High-quality, grounded, unambiguous, correct, strong training value.
7-8: Good but with minor ambiguity or mild reasoning issues.
5-6: Clear flaws—uncertain spatial logic, weak grounding, or questionable labeling.
3-4: Major issues—ambiguous options, wrong ground truth, major reasoning errors.
0-2: Fundamentally broken; visually incorrect question; unusable.
"""

# TODO remove hardcoded text
# question = {
#     "question_type": "Layout_Understanding",
#     "question": "What can be inferred about the environment based on the placement of the bag?",
#     "choices": [
#         "A. It is a kitchen setting.",
#         "B. It is a bathroom setting.",
#         "C. It is a living room setting.",
#         "D. It is a bedroom setting."
#     ],
#     "answer": "D",
#     "explanation": "The presence of a toiletry bag on the floor suggests it might be in a bedroom setting, where packing or unpacking occurs."
# }
# judge_comment = {
#     "score": 6,
#     "short_explanation": "The question requires scene classification based on limited visual context. While the reasoning (Toiletry Bag + Wood Floor = Bedroom) is logical via elimination of the Bathroom option, the visual evidence is ambiguous. The bag is a generic black pouch that could be a camera case or tech organizer, and the furniture style is common in living rooms. Thus, the inference is probabilistic rather than definitive.",
#     "detected_issue": [
#         "Ambiguous visual evidence",
#         "Over-reliance on specific object priors (identifying generic bag as toiletry bag)"
#     ]
# }


reviser_prompt = """\
{role}
The following is one of the questions you have generated:
{question}
You are given an external judge's evaluation assessing whether the QA is meaningful, \
visually grounded, logically sound, and correctly labeled. Here's the output:
{judge_comment}
{score_rubric}
Using that evaluation:
Identify weaknesses or ambiguities in the original QA
Revise the question, choices, answer, and explanation to fix those issues
Ensure distractor choices are plausible yet clearly incorrect
Output only the final improved QA in the same structured format.\
"""

reviser_prompt_with_memory = """\
{role}
The following are the question(s) you have generated previously and the judge's evaluation of it:
{question_and_judge_memory}
{score_rubric}
Using that evaluation:
Identify weaknesses or ambiguities in the original QA
Revise the question, choices, answer, and explanation to fix those issues
Ensure distractor choices are plausible yet clearly incorrect
Output only the final improved QA in the same structured format.\
"""

# print(reviser_prompt)

