import os
import json


domain = "embodied robotics"
reasoning_filepath = "./prompts/reasoning.json"

reasoning_json = json.load(open(reasoning_filepath, "r"))
reasoning_type = reasoning_json["Embodied_VQA_Reasoning_Types"]
reasoning_dependencies = reasoning_json["Reasoning_Causal_Relations"]


def get_reasoning_subtype(reasoning_type):
    subtype_dict = {}
    for key, value in reasoning_type.items():
        subtypes = value['Subtypes']
        subtype_dict.update(subtypes)
    return subtype_dict

subtype_dict = get_reasoning_subtype(reasoning_type)

# role=f"""\
# You are an expert dataset creator for visual reasoning tasks in the {domain} domain. \
# Given the image(s), generate high-quality multiple-choice questions and answers that \
# require reasoning about the visual content.\
# """

role=f"""\
You are a specialist in designing visual reasoning datasets for {domain}. \
Based on the image(s) captured from the robotic gripper's main or side camera, \
create high-quality multiple-choice questions that demand grounded visual reasoning. \
For each question, provide plausible answer options and a single correct answer supported by the visual evidence.\
"""

request = f"""\
You will create 2-5 multiple-choice questions based on the image(s), focusing on the following reasoning types:
{reasoning_type}
The sequence of questions should reflect the causal dependencies among these reasoning types:
{reasoning_dependencies}
Note that you don't need to cover all reasoning types in every image, but choose the most relevant SUBTYPE. \
Avoid including or providing any visual cues in the question description.
"""

output_instructions=f"""\
Each question should have 4 answer options (A, B, C, D) with one correct answer. \
Ensure the questions require reasoning about the visual content and align with the \
specified reasoning types and dependencies.
For each question, output in the following JSON format:
{{"type": reasoning subtype,
"question": concise natural language question,
"choices": list of 4 options (A-D),
"answer": correct option letter,
"explanation": short reasoning why it's correct}}\
"""

erqa_instruction = "Please answer directly with only the letter of the correct option and nothing else."

few_shot_examples=f"""\
Example Output JSON:
[
  {{
    "type": "Action_Recognition",
    "question": "What action is the robotic arm performing?",
    "choices": [ "A. Picking up the can", "B. Moving the tray", "C. Pouring liquid", "D. Writing on the table"],
    "answer": "A",
    "explanation": "The robotic arm is in the process of picking up the can, as indicated by its position and trajectory."
  }},
  {{
    "type": "Intention_Reasoning",
    "question": "What is the likely goal of the robotic gripper's action?",
    "choices": ["A. To place the can in the tray", "B. To open the can", "C. To clean the table", "D. To move the tray"],
    "answer": "A",
    "explanation": "The trajectory suggests the robotic gripper intends to place the can into the tray."
  }}
]\
"""


prompt = f"{role}\n{request}\n{output_instructions}"
prompt_with_examples = f"{role}\n{request}\n{output_instructions}\n{few_shot_examples}"
# print(prompt)


prompt_for_specified_reasoning = """\
You are a specialist in designing visual reasoning datasets for embodied robotics. Based on the image(s) captured from the robot's main or side camera, create high-quality multiple-choice questions that demand grounded visual reasoning. For each question, provide plausible answer options and a single correct answer supported by the visual evidence.
You will create 1 multiple-choice questions based on the image(s), focusing on the following reasoning type:
{specified_type}: {description}
Avoid including or providing any visual cues in the question description.

Each question should have 4 answer options (A, B, C, D) with one correct answer. Ensure the questions require reasoning about the visual content and align with the specified reasoning type.
Output in the following JSON format:
[{{"type": reasoning type,
"question": concise natural language question,
"choices": list of 4 options (A-D),
"answer": correct option letter,
"explanation": short reasoning why it's correct}}]
Return ONLY the JSON array without any additional text.\
"""
