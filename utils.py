import os
import cv2
import json
import shutil
import subprocess
import statistics
import random
import numpy as np
import os.path as osp
from collections import defaultdict
from llms import extract_to_json
from prompts.prompt import erqa_instruction


reasoning_filepath = "./prompts/reasoning.json"
reasoning_json = json.load(open(reasoning_filepath, "r"))
reasoning_type = reasoning_json["Embodied_VQA_Reasoning_Types"]
types = list(reasoning_type.keys())
# v = list(reasoning_type.values())
subtypes = []
for v in reasoning_type.values():
    subtypes += list(v['Subtypes'].keys())


class SanityCheck:
    def __init__(self):
        self.type_count = 0
        self.subtype_count = 0
        self.unknown_count = 0
        self.invalid_count = 0

    def check(self, sample):
        # Check if 'type' and 'answer' fields are valid
        try:
            if ':' in sample['type']:
                sample['type'] = sample['type'].split(':')[1]
            elif '-' in sample['type']:
                sample['type'] = sample['type'].split('-')[1]
            elif '—' in sample['type']:
                sample['type'] = sample['type'].split('—')[1]
            
            sample['type'] = sample['type'].replace('"', '').strip()
            sample['type'] = sample['type'].replace("'", '').strip()
            if sample['type'] in types:
                self.type_count += 1
            elif sample['type'] in subtypes:
                self.subtype_count += 1
            else:
                self.unknown_count += 1
                print(f"Unknown type/subtype: {sample['type']}")
                return False
            # remove quotes and extra spaces from 'answer'
            sample['answer'] = sample['answer'].replace('"', '').strip()
            sample['answer'] = sample['answer'].replace("'", '').strip()
            # if answer is a free-form text, convert it to one of 'A', 'B', 'C', 'D'
            if sample['answer'] not in ['A', 'B', 'C', 'D']:
                # find the index of the choice that matches the answer text
                answer_idx = sample['choices'].index(sample['answer'])
                sample['answer'] = chr(65 + answer_idx)
            assert sample['answer'] in ['A', 'B', 'C', 'D'], "Answer must be one of 'A', 'B', 'C', 'D'"
        except Exception as e:
            print(f"Sanity check failed. Error: {e}")
            self.invalid_count += 1
            return False
        # Check 'question'
        if 'question' not in sample or 'choices' not in sample or 'explanation' not in sample:
            print(f"Missing keys in sample.")
            self.invalid_count += 1
            return False
        if len(sample['choices']) != 4:
            print(f"Invalid number of choices: {len(sample['choices'])}")
            self.invalid_count += 1
            return False
        return True


def include_options(sample):
    try:
        question = sample['question']
        # Format 'choices'
        for i, choice in enumerate(sample['choices']):
            correct_label = chr(65 + i) + '.'  # 'A.', 'B.', 'C.', 'D.', ...
            if choice.strip().startswith(correct_label):
                pass
            elif choice.strip().startswith(chr(65 + i) + ') '):
                sample['choices'][i] = choice.replace(chr(65 + i) + ')', correct_label)
            elif choice.strip().startswith(chr(65 + i) + ': '):
                sample['choices'][i] = choice.replace(chr(65 + i) + ':', correct_label)
            elif choice.strip().startswith('(' + chr(65 + i) + ') '):
                sample['choices'][i] = choice.replace('(' + chr(65 + i) + ')', correct_label)
            else:# if choice does not have the label, add it
                sample['choices'][i] = f"{correct_label} {choice.strip()}"
        choice_text = '. '.join(sample['choices'])
        formatted_question = f"{question} Choices: {choice_text}."
    except Exception as e:
        print(f"Error formatting question: {e}")
        formatted_question = sample['question']
    return formatted_question


def format_one_json(directory, filename, sample, sanity_checker, attempt, max_attempts=3):
    file_path = os.path.join(directory, filename)
    valid = True
    with open(file_path, 'r') as file:
        data_list = json.load(file)
        if data_list == []:
            valid = False
        new_samples = []
        for data in data_list:
            # sanity check
            valid = sanity_checker.check(data)
            if not valid:
                break
            # format choices into question
            question = include_options(data)
            new_samples.append(data)
        if not valid:
            print(f"Sanity check failed for file: {file_path}")
            while attempt < max_attempts:
                # execute "create_dataset.py" again for this sample
                shutil.move(file_path, file_path.replace('gpt', 'gpt-'))
                # read cached api response txt file
                cache_file = os.path.join('data/.cache', filename.replace('.json', '.txt'))
                if os.path.exists(cache_file):
                    print("Reading from cache", cache_file)
                    raw_response = open(cache_file, 'r').read()
                    # parse txt file and overwrite the json file
                    try:
                        extract_to_json(raw_response, overwrite_json=True, filename=file_path)
                        valid = True
                    except Exception as e:
                        print(f"Error extracting to JSON from cache: {e}")
                else:
                    try:
                        result = subprocess.run(
                            ['python', 'create_dataset.py', '--gen_id', f'{sample['qid']}'],
                            capture_output=True,
                            text=True,
                            check=True  # Raises CalledProcessError if return code is non-zero
                        )
                        print(result.stdout)
                    except subprocess.CalledProcessError as e:
                        print(f"Script failed with return code {e.returncode}")
                        print(f"Error output: {e.stderr}")
                attempt += 1
                format_one_json(directory, filename, sample, sanity_checker, attempt=attempt)
        else:
            # overwrite the file with formatted questions
            with open(file_path, 'w') as file:
                json.dump(new_samples, file, indent=4)
    return True

def format_json_files(directory, max_attempts=10, attempt=0):
    erqa = json.load(open('data/erqa.json'))
    sanity_checker = SanityCheck()
    # Sort files numerically based on filename before processing
    filenames = sorted(os.listdir(directory), key=lambda x: int(x.split('.')[0]))
    empty_count = 0
    for filename, sample in zip(filenames, erqa):
        if filename.endswith('.json'):
            assert sample['qid'] == int(filename[:-5]), "Mismatched qid and filename"
            valid = format_one_json(directory, filename, sample, sanity_checker, attempt, max_attempts)
    #         file_path = os.path.join(directory, filename)
    #         with open(file_path, 'r') as file:
    #             data_list = json.load(file)
    #             if data_list == []:
    #                 empty_count += 1
    # print("Total empty files:", empty_count)
    print(f"Reasoning Type count: {sanity_checker.type_count}\n",
          f"Reasoning Subtype count: {sanity_checker.subtype_count}\n",
          f"Unknown count: {sanity_checker.unknown_count}\n",
          f"Invalid count: {sanity_checker.invalid_count}\n")
    return

def aggregate_json_files(directory):
    aggregated_data = []
    erqa = json.load(open('data/erqa.json'))
    sanity_checker = SanityCheck()
    # Sort files numerically based on filename before processing
    filenames = sorted(os.listdir(directory), key=lambda x: int(x.split('.')[0]))
    
    for filename, sample in zip(filenames, erqa):
        if filename.endswith('.json'):
            assert sample['qid'] == int(filename[:-5]), "Mismatched qid and filename"
            file_path = os.path.join(directory, filename)
            with open(file_path, 'r') as file:
                data_list = json.load(file)
                new_samples = []
                for data in data_list:
                    # sanity check
                    valid = sanity_checker.check(data)
                    if not valid:
                        continue
                    # format choices into question
                    question = include_options(data)
                    question = question + ' ' + erqa_instruction
                    new_sample = {
                        "qid": f"{sample['qid']}_{len(new_samples)}",
                        "question": question,
                        "question_type": data['type'].strip(),
                        "answer": data['answer'],
                        "explanation": data['explanation'],
                        "choices": data['choices'],
                        "visual_indices": [0],
                        "image_paths": sample['image_paths']
                    }
                    new_samples.append(new_sample)
                aggregated_data += (new_samples)
    print(f"No. of QAs in the first-level Reasoning Type: {sanity_checker.type_count}\n",
          f"No. of QAs in the Reasoning SubType: {sanity_checker.subtype_count}\n",
          f"Unknown count: {sanity_checker.unknown_count}\n",
          f"Invalid count: {sanity_checker.invalid_count}\n")
    return aggregated_data


def aggregate_json_files_add_split(directory, add_image_dir):
    aggregated_data = []
    sanity_checker = SanityCheck()
    # Sort files numerically based on filename before processing
    filenames = sorted(os.listdir(directory), key=lambda x: int(x.split('.')[0]))

    # Load additional images
    add_image_paths = [os.path.join(add_image_dir, f) for f in os.listdir(add_image_dir) if f.endswith(('.jpg', '.png'))]
    add_image_paths = sorted(add_image_paths)  # sort the image paths to ensure a consistent order
    
    for filename in filenames:
        if filename.endswith('.json'):
            id = int(filename[:-5])
            file_path = os.path.join(directory, filename)
            image_list = []
            for img_path in add_image_paths:
                if int(os.path.basename(img_path).split('_')[0]) == id:
                    image_list.append(img_path)
            image_list = sorted(image_list)
            with open(file_path, 'r') as file:
                data_list = json.load(file)
                new_samples = []
                for data in data_list:
                    # sanity check
                    valid = sanity_checker.check(data)
                    if not valid:
                        continue
                    # format choices into question
                    question = include_options(data)
                    question = question + ' ' + erqa_instruction
                    new_sample = {
                        "qid": f"{id}_{len(new_samples)}",
                        "question": question,
                        "question_type": data['type'].strip(),
                        "answer": data['answer'],
                        "explanation": data['explanation'],
                        "choices": data['choices'],
                        "visual_indices": [0],
                        "image_paths": image_list
                    }
                    new_samples.append(new_sample)
                aggregated_data += (new_samples)
    print(f"No. of QAs in the first-level Reasoning Type: {sanity_checker.type_count}\n",
          f"No. of QAs in the Reasoning SubType: {sanity_checker.subtype_count}\n",
          f"Unknown count: {sanity_checker.unknown_count}\n",
          f"Invalid count: {sanity_checker.invalid_count}\n")
    return aggregated_data

def aggregate_json_files_qwen(directory, supp_info_file=None):
    aggregated_data = []
    sanity_checker = SanityCheck()
    # Sort files numerically based on filename before processing
    filenames = sorted(os.listdir(directory), key=lambda x: int(x.split('.')[0]))

    if supp_info_file:
        supp_info = json.load(open(supp_info_file, 'r'))
        supp_info_dict = {item['qid']: item for item in supp_info}
    
    for filename in filenames:
        if filename.endswith('.json'):
            qid = filename[:-5]
            file_path = os.path.join(directory, filename)
            image_list = supp_info_dict[qid]["image_paths"] if supp_info_file else []
            with open(file_path, 'r') as file:
                data = json.load(file)[0]
                valid = sanity_checker.check(data)
                if not valid:
                    continue
                # format choices into question
                question = include_options(data)
                question = question + ' ' + erqa_instruction
                new_sample = {
                    "qid": qid,
                    "question": question,
                    "question_type": data['type'].strip(),
                    "answer": data['answer'],
                    "explanation": data['explanation'],
                    "choices": data['choices'],
                    "visual_indices": [0],
                    "image_paths": image_list
                }
            aggregated_data.append(new_sample)
    print(f"No. of QAs in the first-level Reasoning Type: {sanity_checker.type_count}\n",
          f"No. of QAs in the Reasoning SubType: {sanity_checker.subtype_count}\n",
          f"Unknown count: {sanity_checker.unknown_count}\n",
          f"Invalid count: {sanity_checker.invalid_count}\n")
    return aggregated_data


def convert_to_sft_dataset_sharegpt_single(input_file='data/erqa_plus_gpt.json', output_file=None, reverse=False, max_images=8):
    erqa_plus_data = json.load(open(input_file, 'r'))
    sft_data = []
    out_file = output_file if output_file else f'data/erqa_plus_gpt_sft_sharegpt_maxImg{max_images}.json'
    for sample in erqa_plus_data:
        choices = sample['choices']
        try:
            answer_text = choices[ord(sample['answer']) - 65]  # Convert 'A' to index 0, 'B' to 1, etc.
        except Exception as e:
            print(f"Error converting answer label to text: {e}")
            answer_text = sample['answer']  # Fallback to original answer if conversion fails
        num_images = min(len(sample['image_paths']), max_images)
        image_token = "<image>" * num_images
        if reverse:
            sft_sample = {
                "messages": [
                    {"role": "user", "content": f"{image_token}{sample['question'].replace(erqa_instruction, '')}".strip()},
                    {"role": "assistant", "content": f"Explanation: {sample['explanation']}\nAnswer: {answer_text}"}
                ],
                "images": sample["image_paths"][:max_images]
            }
            out_file = output_file if output_file else f'data/erqa_plus_gpt_sft_sharegpt_maxImg{max_images}_reverse.json'
        else:
            # sft_sample = {
            #     "messages": [
            #         {"role": "user", "content": f"{image_token}{sample['question'].replace(erqa_instruction, '')}".strip()},
            #         {"role": "assistant", "content": f"Answer: {answer_text}\nExplanation: {sample['explanation']}"}
            #     ],
            #     "images": sample["image_paths"][:max_images]
            # }
            # evaluation format without explanation
            sft_sample = {
                "messages": [
                    {"role": "user", "content": f"{image_token}{sample['question']}"},
                    {"role": "assistant", "content": sample['answer']}
                ],
                "images": sample["image_paths"][:max_images]
            }
        sft_data.append(sft_sample)
    with open(out_file, 'w') as f:
        json.dump(sft_data, f, indent=4)
    return


def convert_to_sft_dataset_sharegpt_mult_round(reverse=False, max_images=8):
    sft_data = []
    out_file = f'data/erqa_plus_gpt_sft_sharegpt_maxImg{max_images}_mult_round.json'

    erqa = json.load(open('data/erqa.json'))
    # Sort files numerically based on filename before processing
    filenames = sorted(os.listdir(directory), key=lambda x: int(x.split('.')[0]))

    for filename, sample in zip(filenames, erqa):
        if filename.endswith('.json'):
            assert sample['qid'] == int(filename[:-5]), "Mismatched qid and filename"
            
            messages = []
            file_path = os.path.join(directory, filename)
            with open(file_path, 'r') as file:
                data_list = json.load(file)
                for data in data_list:
                    # format choices into question
                    question = include_options(data)
                    question = question #+ ' ' + erqa_instruction

                    choices = data['choices']
                    answer_text = choices[ord(data['answer']) - 65]  # Convert 'A' to index 0, 'B' to 1, etc.
                    num_images = min(len(sample['image_paths']), max_images)
                    image_token = "<image>" * num_images
                    if reverse:
                        messages.append({"role": "user", "content": f"{image_token}{question}"})
                        messages.append({"role": "assistant", "content": f"Explanation: {data['explanation']}\nAnswer: {answer_text}"})
                        out_file = f'data/erqa_plus_gpt_sft_sharegpt_maxImg{max_images}_mult_round_reverse.json'
                    else:
                        messages.append({"role": "user", "content": f"{image_token}{question}"})
                        messages.append({"role": "assistant", "content": f"Answer: {answer_text}\nExplanation: {data['explanation']}"})

                sft_sample = {"messages": messages, "images": sample["image_paths"][:max_images]}
                sft_data.append(sft_sample)
    
    with open(out_file, 'w') as f:
        json.dump(sft_data, f, indent=4)
    return


def insert_image_tokens(sample, max_images=8):
    question = sample['question']
    visual_indices = sample['visual_indices']
    image_token = ["<image>" for _ in sample['image_paths']]
    
    # Prepare contents for API based on visual_indices
    # Create a list of (image, index) pairs
    image_index_pairs = list(zip(image_token, visual_indices))
    
    # Sort by visual_indices
    image_index_pairs.sort(key=lambda x: x[1])
    image_index_pairs = image_index_pairs[:max_images]
    
    # Split the question text and interleave with images
    contents = []
    
    # Handle case where visual_indices is empty (place images at the beginning)
    if len(visual_indices) == 0:
        # Add all images at the beginning
        for img in image_token:
            contents.append(img)
        # Then add the question text
        contents.append(question)
    # Handle case where all indices are 0 (all images at the beginning)
    elif all(idx == 0 for idx in visual_indices):
        # First add all images
        for img, _ in image_index_pairs:
            contents.append(img)
        # Then add the question text
        contents.append(question)
    else:
        # Split question at visual_indices positions
        last_pos = 0
        
        # Process each image and its position
        for img, idx in image_index_pairs:
            if idx == 0:
                # Image goes at the beginning
                contents.append(img)
            else:
                # Add text segment before this image
                if idx <= len(question):
                    text_segment = question[last_pos:idx]
                    if text_segment:
                        contents.append(text_segment)
                    contents.append(img)
                    last_pos = idx
                else:
                    # If index is beyond question length, just append the image
                    contents.append(img)
        
        # Add any remaining text
        if last_pos < len(question):
            contents.append(question[last_pos:])
        
        # If no content was added (e.g., all indices were beyond question length),
        # add the full question at the beginning
        if not contents:
            contents.append(question)
            for img, _ in image_index_pairs:
                contents.append(img)
    contents = ''.join(contents)
    return contents

def convert_to_sft_dataset_sharegpt_erqa(max_images):
    erqa_plus_data = json.load(open('data/erqa.json', 'r'))
    sft_data = []
    out_file = 'data/erqa_sft_sharegpt.json'
    for sample in erqa_plus_data:
        qestion = insert_image_tokens(sample, max_images)
        answer_text = sample['answer']
        sft_sample = {
            "messages": [
                {"role": "user", "content": qestion},
                {"role": "assistant", "content": f"Answer: {answer_text}"}
            ],
            "images": sample["image_paths"][:max_images]
        }
        sft_data.append(sft_sample)
    with open(out_file, 'w') as f:
        json.dump(sft_data, f, indent=4)
    return


def print_judge_score_list(llm_results_file='output/gemini3pro_judge_results_aggregated.json', human_results_file='output/poll_results_merged.json'):
    gemini_judge_results = json.load(open(llm_results_file, 'r'))
    human_judge_results = json.load(open(human_results_file, 'r'))
    genimi_scores = []
    human_scores = []
    for qid, result in gemini_judge_results.items():
        genimi_scores.append(result['score'])
        human_scores.append(human_judge_results[qid]['score'])
    print(genimi_scores)
    print(human_scores)
    correlation_matrix = np.corrcoef(genimi_scores, human_scores)
    correlation_coefficient = correlation_matrix[0, 1]
    print(f"The Pearson correlation coefficient is: {correlation_coefficient}")
    human_score_binary = [1 if score > 6 else 0 for score in human_scores]
    genimi_score_binary = [1 if score > 6 else 0 for score in genimi_scores]
    mean_score = sum(genimi_scores) / len(genimi_scores)
    variance = sum((x - mean_score) ** 2 for x in genimi_scores) / len(genimi_scores)
    print(sum(genimi_score_binary), sum(genimi_score_binary) / len(genimi_score_binary))
    print(f"mean score: {mean_score}")
    print(f"std score: {variance ** 0.5}")
    correct = 0
    total = len(human_score_binary)
    for h, g in zip(human_score_binary, genimi_score_binary):
        if h == g:
            correct += 1
    accuracy = correct / total
    print(f"The accuracy is: {accuracy}")

    difference = 0
    for h, g in zip(human_scores, genimi_scores):
        difference += abs(h - g)
    mae = difference / len(human_scores)
    print(f"The Mean Absolute Error (MAE) is: {mae}")
    return


def replace_old_qa(old_qa_file, new_qa_file, out_file):
    old_qa = json.load(open(old_qa_file, "r"))
    new_qa = json.load(open(new_qa_file, "r"))
    old_qa_dict = {item["qid"]: item for item in old_qa}

    for item in new_qa:
        qid = item["qid"]
        # format choices into question
        question = include_options(item)
        question = question + ' ' + erqa_instruction
        item["question"] = question
        old_qa_dict[qid] = item

    updated_qa = list(old_qa_dict.values())
    with open(out_file, 'w') as f:
        json.dump(updated_qa, f, indent=4)
    return


def remove_duplicate_phrases(text, identifier=erqa_instruction):
    idx = text.find(identifier)
    text = text[:idx].strip()
    if text.endswith('.'):
        cleaned_text = text + ' ' + identifier
    else:
        cleaned_text = text + '. ' + identifier
    return cleaned_text


def remove_duplicate_phrases_in_dataset(data_file, identifier=erqa_instruction):
    data = json.load(open(data_file, 'r'))
    for item in data:
        item['question'] = remove_duplicate_phrases(item['question'], identifier)
    with open(data_file, 'w') as f:
        json.dump(data, f, indent=4)
    return


def convert_mcq_to_open_ended(data_path):
    data = json.load(open(data_path, 'r'))
    new_data = []
    max_word_count = 0
    constraints = "Answer the question using a maximum of 20 words. Do not provide any explanation, just give the final answer."
    for item in data:
        question = item['question']
        separate_idx = question.find('Choices:')
        question = question[:separate_idx].strip() + ' ' + constraints
        choices = item['choices']
        answer = item['answer']
        answer_text = choices[ord(answer) - 65]  # Convert 'A' to index 0, 'B' to 1, etc.
        answer_text = answer_text.replace(f"{answer}. ", '').strip()  # Remove the label from the answer text
        word_count = len(answer_text.split())
        max_word_count = max(max_word_count, word_count)
        new_item = {
            "qid": item['qid'],
            "question": question,
            "answer": answer_text,
            "question_type": item['question_type'],
            "explanation": item['explanation'],
            "choices": item['choices'],
            "visual_indices": item['visual_indices'],
            "image_paths": item['image_paths']
        }
        new_data.append(new_item)
    print(f"Max word count in answers: {max_word_count}")
    with open(data_path.replace('.json', '_open_ended.json'), 'w') as f:
        json.dump(new_data, f, indent=4)
    return


def select_300_samples(input_file, output_file, predifined_file, seed=42):
    random.seed(seed)
    subtype_qid_count = {
        "Spatial_Reasoning": 55,
        "Object_Reasoning": 45,
        "Functional_Context": 35,
        "Action_Recognition": 25,
        "Layout_Understanding": 25,
        "Procedural_Reasoning": 25,
        "Intention_Reasoning": 15,
        "Plausible_Event_Prediction": 15,
        "World_Knowledge_Grounding": 15,
        "Attention_and_Role_Understanding": 15,
        "Temporal_Reasoning": 15,
        "Path_Planning": 15
    }
    data = json.load(open(input_file, 'r'))
    predifined_data = json.load(open(predifined_file, 'r'))

    # Build a lookup map from qid -> item for all data
    all_data_map = {item['qid']: item for item in data}

    # Build a qid -> subtype map from data (source of truth)
    data_qid_to_subtype = {item['qid']: item['question_type'] for item in data}

    # Collect predefined qids per subtype
    predefined_qid_collection = defaultdict(list)
    predefined_qids_set = set()
    for item in predifined_data:
        qid = item['qid']
        subtype = data_qid_to_subtype.get(qid, item['question_type'])  # use data's subtype
        if subtype in subtype_qid_count:  # Only consider subtypes that are in our target list
            predefined_qid_collection[subtype].append(qid)
            predefined_qids_set.add(qid)

    # Collect all data qids per subtype (excluding predefined qids)
    all_qid_collection = defaultdict(list)
    for item in data:
        qid = item['qid']
        subtype = item['question_type']
        if qid not in predefined_qids_set:
            all_qid_collection[subtype].append(qid)

    selected_samples = []

    for st, count in subtype_qid_count.items():
        selected_qids = []

        # Step 1: Randomly select as many as possible from predefined data
        predefined_pool = predefined_qid_collection.get(st, [])
        predefined_pick_count = min(len(predefined_pool), count)
        if predefined_pick_count > 0:
            selected_qids.extend(random.sample(predefined_pool, predefined_pick_count))

        # Step 2: Fill remaining quota from all data (excluding predefined)
        remaining = count - len(selected_qids)
        if remaining > 0:
            all_pool = all_qid_collection.get(st, [])
            all_pick_count = min(len(all_pool), remaining)
            if len(all_pool) < remaining:
                print(f"{st}: Not enough samples in all data to fill the remaining quota. Needed {remaining}, but only {len(all_pool)} available.")
            if all_pick_count > 0:
                selected_qids.extend(random.sample(all_pool, all_pick_count))

        # Step 3: Retrieve the full item for each selected qid
        for qid in selected_qids:
            # if qid in all_data_map:
            selected_samples.append(all_data_map[qid])

    with open(output_file, 'w') as f:
        json.dump(selected_samples, f, indent=4)
    return


def get_id_and_idx(input_file, reference_file):
    data = json.load(open(input_file, 'r'))
    reference_data = json.load(open(reference_file, 'r'))
    qid_list = []
    for item in data:
        qid_list.append(item['qid'])
    reference_qid_list = [item['qid'] for item in reference_data]
    idx_list = []
    for qid in qid_list:
        if qid in reference_qid_list:
            idx_list.append(reference_qid_list.index(qid))
        else:
            idx_list.append(-1)
    id_list = [qid.split('_')[0] for qid in qid_list]
    id_list = list(set(id_list))
    return qid_list, id_list, idx_list


def get_original_qa300(qid_list, original_file, output_file):
    original_data = json.load(open(original_file, 'r'))
    original_qid_to_qa = {item['qid']: item for item in original_data}

    qa_list = []
    for qid in qid_list:
        if qid in original_qid_to_qa:
            qa_list.append(original_qid_to_qa[qid])
    with open(output_file, 'w') as f:
        json.dump(qa_list, f, indent=4)
    return

def get_judge_score300(qid_list, judge_file, output_file=None):
    judge_data = json.load(open(judge_file, 'r'))
    score_list = []
    score_dict = {}
    for qid in qid_list:
        score_list.append(judge_data[qid]["score"])
        score_dict[qid] = judge_data[qid]
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(score_dict, f, indent=4)
    return score_list


def find_number_of_qa_revised_each_round(judge_file, original_file, cache=None):
    # the cache stores the updated score for each qid after each round of revision, which can be used to track the score changes across rounds. The key is qid and the value is a list of scores for each round.
    selected_scores = json.load(open(judge_file, 'r'))
    original_data = json.load(open(original_file, 'r'))
    original_qids = set(item['qid'] for item in original_data)

    selected_ids = selected_scores.keys()
    revised_qids = [qid for qid in selected_ids if selected_scores[qid]["score"] <= 6]
    common_qids = original_qids.intersection(revised_qids)
    if cache is None:
        all_scores = [selected_scores[qid]["score"] for qid in original_qids]
        cache = {qid: [selected_scores[qid]["score"]] for qid in original_qids}
    else:
        all_scores = []
        for qid in original_qids:
            if qid in selected_ids:
                all_scores.append(selected_scores[qid]["score"])
                cache[qid].append(selected_scores[qid]["score"])
            else:
                all_scores.append(cache[qid][-1])  # If not revised, use the last score from cache
    assert len(all_scores) == len(original_qids), "Mismatch in number of scores and original QAs"
    print(f"Number of QAs revised in this round: {len(common_qids)}")
    print(f"Average score of all QAs in this round: {sum(all_scores) / len(all_scores)}")
    return cache


if __name__ == "__main__":
    directory = 'data/gpt_add'
    # # Step 1: Format JSON files to pass sanity checks
    # # format_json_files(directory='data/gpt', max_attempts=3, attempt=0)
    # # Step 2: Aggregate all JSON files into the ERQA format
    # # aggregated_data = aggregate_json_files(directory='data/gpt')
    # aggregated_data = aggregate_json_files_add_split(directory='data/gpt_add', add_image_dir="data/add_imgs")
    # aggregated_data = aggregate_json_files_qwen(directory='data/qwen', supp_info_file='output/erqa_plus_gpt_300_original.json')
    # with open('output/erqa_plus_qwen_300_original.json', 'w') as f:
    #     json.dump(aggregated_data, f, indent=4)
    # Step 3: Convert data into SFT format
    # convert_to_sft_dataset_sharegpt_single(input_file='output/all_memory/erqa_plus_gpt_1766_revised_gemini_open_ended.json', 
    #                                        output_file='output/all_memory/erqa_plus_gpt_1766_revised_gemini_open_ended_sharegpt_memory.json')
    # replace_old_qa(old_qa_file="output/erqa_plus_gpt_1766.json", new_qa_file="output/all_memory/gpt_reviser_merged1.json", out_file="output/all_memory/erqa_plus_gpt_1766_revised.json")
    # replace_old_qa(old_qa_file="output/all_memory/erqa_plus_gpt_1766_revised.json", new_qa_file="output/all_memory/gpt_reviser_merged2.json", out_file="output/all_memory/erqa_plus_gpt_1766_revised.json")
    # replace_old_qa(old_qa_file="output/all_memory/erqa_plus_gpt_1766_revised.json", new_qa_file="output/all_memory/gpt_reviser_merged3.json", out_file="output/all_memory/erqa_plus_gpt_1766_revised.json")
    # remove_duplicate_phrases_in_dataset("output/all_memory/erqa_plus_gpt_1766_revised.json", identifier=erqa_instruction)
    # convert_mcq_to_open_ended(data_path="output/all_memory/erqa_plus_gpt_1766_revised_gemini.json")
    # select_300_samples(input_file="output/all_memory/erqa_plus_gpt_1766_revised_gemini.json", 
    #                    output_file="output/erqa_plus_gpt_300_revised_gemini.json")
    # qid_list, id_list, idx_list = get_id_and_idx(input_file="output/erqa_plus_gpt_300_revised_gemini.json", 
    #                                    reference_file="output/all_memory/erqa_plus_gpt_1766_revised_gemini.json")
    # get_original_qa300(qid_list, original_file="output/erqa_plus_gpt_1766.json", 
    #                    output_file="output/erqa_plus_gpt_300_original.json")
    # cache = find_number_of_qa_revised_each_round(judge_file="output/memory_qwen/gemini3pro_judge_results_aggregated_round1.json", 
    #                                              original_file="output/erqa_plus_qwen_300_original.json")
    # cache = find_number_of_qa_revised_each_round(judge_file="output/memory_qwen/gemini3pro_judge_results_aggregated_round2.json", 
    #                                              original_file="output/erqa_plus_qwen_300_original.json", cache=cache)
    # cache = find_number_of_qa_revised_each_round(judge_file="output/memory_qwen/gemini3pro_judge_results_aggregated_round3.json", 
    #                                              original_file="output/erqa_plus_qwen_300_original.json", cache=cache)
    # cache = find_number_of_qa_revised_each_round(judge_file="output/memory_qwen/gemini3pro_judge_results_aggregated_round4.json", 
    #                                              original_file="output/erqa_plus_qwen_300_original.json", cache=cache)

    # print_judge_score_list(llm_results_file='output/all_memory/qwen_judge_results_300_round1.json', 
    #                        human_results_file='output/all_memory/poll_results_gpt_300_gemini_p1.json')
