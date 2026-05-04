import os
import time
import json
import argparse
import tensorflow as tf
from PIL import Image
from logger import setup_logger
from prompts.prompt import erqa_instruction, role
from prompts.reviser_prompt import reviser_prompt, score_rubric, reviser_prompt_with_memory
from loading_example import parse_example
from llms import collect_api_keys, query_gemini, query_openai, parse_llm_with_jiter


def parse_args():
    parser = argparse.ArgumentParser(description='Multimodal API Evaluation Harness')
    parser.add_argument('--round_num', type=int, default=3)
    parser.add_argument('--enable_memory', type=bool, default=True)
    parser.add_argument('--qa_path', type=str, default='output/memory_qwen/qwen_reviser_merged2.json', # output/gpt_reviser_merged.json, output/erqa_plus_gpt.json
                        help='Path to the QA file')
    parser.add_argument('--original_qa_file', type=str, default='output/erqa_plus_qwen_300_original.json')
    parser.add_argument('--selected_ids_path', type=str, default='output/memory_qwen/gemini3pro_judge_results_aggregated_round3.json')
    parser.add_argument('--api', type=str, choices=['gemini', 'openai', 'qwen'], default='qwen',
                        help='API to use: gemini or openai')
    parser.add_argument('--model', type=str, default=None,
                        help='Model name to use (defaults: gemini-2.0-flash-exp for Gemini, gpt-4o for OpenAI). '
                             'Available Gemini models include: gemini-3-pro-preview, gemini-2.0-flash-exp, gemini-2.0-pro')
    parser.add_argument('--gemini_api_key', type=str, default=None, action='append',
                        help='Gemini API key (can be specified multiple times for multiple keys)')
    parser.add_argument('--openai_api_key', type=str, default=None, action='append',
                        help='OpenAI API key (can be specified multiple times for multiple keys)')
    parser.add_argument('--api_keys_file', type=str, default='keys.txt',
                        help='Path to a file containing API keys (one per line, format: "gemini:KEY" or "openai:KEY")')
    parser.add_argument('--max_retries', type=int, default=2,
                        help='Maximum number of retries per API key on resource exhaustion (default: 2)')
    parser.add_argument('--max_tokens', type=int, default=80000,
                        help='Maximum number of tokens in the response (for OpenAI only)')
    parser.add_argument('--connection_retries', type=int, default=5,
                        help='Maximum number of retries for connection errors (for OpenAI only, default: 5)')
    parser.add_argument('--out_dir', type=str, default='data/memory_qwen/qwen_reviser3/',
                        help='The judge result directory from llm')
    parser.add_argument('--cache_dir', type=str, default='data/memory_qwen/.cache_qwen_reviser3/',
                        help='llm raw response cache directory')
    parser.add_argument('--gen_id', type=int, default=None,
                        help='generate qa for the given id only')
    args = parser.parse_args()
    return args


def format_question_and_judge_memory(qid, round_num, reviser_path_prefix="data/memory/gpt_reviser", 
                                      judge_path_prefix="data/memory/gemini3pro_judge_round",
                                      original_file = "output/erqa_plus_gpt.json"):
    memory = ""
    for r in range(1, round_num+1):
        memory += f"Round {r}:\n"
        if r == 1:
            all_data = json.load(open(original_file, 'r'))
            all_data = {item['qid']: item for item in all_data}
            separate_idx = all_data[qid]['question'].find('Choices:')
            question_text = all_data[qid]['question'][:separate_idx].strip()
            question = {
                "question_type": all_data[qid]['question_type'],
                "question": question_text,
                "choices": all_data[qid]['choices'],
                "answer": all_data[qid]['answer'],
                "explanation": all_data[qid]['explanation']
            }
        else:
            revised_file = os.path.join(f'{reviser_path_prefix}{r-1}/', f'{qid}.json')
            if os.path.exists(revised_file):
                with open(revised_file, 'r') as f:
                    question = json.load(f)
            else:
                raise FileNotFoundError(f"Revised file for round {r-1} not found for qid {qid}.")
        judge_comment_file = os.path.join(f'{judge_path_prefix}{r}/', f'{qid}.json')
        with open(judge_comment_file, 'r') as f:
            judge_comment = json.load(f)
        memory += f"Question:\n{json.dumps(question, indent=4)}\nJudge Comment:\n{json.dumps(judge_comment, indent=4)}\n"
    return memory


def main():
    args = parse_args()
    # Set default model based on API
    if args.model is None:
        if args.api == 'gemini':
            args.model = 'gemini-3-pro-preview' #'gemini-2.0-flash-exp'
        elif args.api == 'openai':
            args.model = 'gpt-5' #'gpt-4o'
        else:
            args.model = 'Qwen3-VL-32B-Thinking'

    clients, api_keys = collect_api_keys(args)

    logger = setup_logger(args.model, ".", 0, filename=f"data/{args.model}.log")

    all_data = json.load(open(args.qa_path, 'r'))
    all_data = {item['qid']: item for item in all_data}
    selected_scores = json.load(open(args.selected_ids_path, 'r'))
    selected_ids = selected_scores.keys()
    ids_to_revise = [qid for qid in selected_ids if selected_scores[qid]["score"] <= 6]
    print(f"Total {len(ids_to_revise)} examples to revise based on the judge scores.")
    
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    last_successful_client_idx = 0
    for i, qid in enumerate(ids_to_revise):
        if args.gen_id is not None and qid != args.gen_id:
            continue
        out_file = os.path.join(args.out_dir, f'{qid}.json')
        if os.path.exists(out_file):
            print(f"Output file {out_file} already exists. Skipping example {qid}.")
            continue
        # Extract data from example
        example = all_data[qid]
        # Convert encoded images to PIL images
        contents = []
        if args.api == 'qwen':
            example['image_paths'] = example['image_paths'][:4] # qwen-32b-think can only handle up to 4 images
        for img_path in example['image_paths']:
            pil_img = Image.open(img_path)
            contents.append(pil_img)
        
        if args.enable_memory:
            memory = format_question_and_judge_memory(qid, round_num=args.round_num, original_file = args.original_qa_file,
                                                      reviser_path_prefix="data/memory_qwen/qwen_reviser",
                                                      judge_path_prefix="data/memory_qwen/gemini3pro_judge_round")
            text_content = reviser_prompt_with_memory.format(role=role, question_and_judge_memory=memory, score_rubric=score_rubric)
        else:
            separate_idx = example['question'].find('Choices:')
            question_text = example['question'][:separate_idx].strip()
            question = {
                "question_type": example['question_type'],
                "question": question_text,
                "choices": example['choices'],
                "answer": example['answer'],
                "explanation": example['explanation']
            }
            text_content = reviser_prompt.format(role=role, question=question, judge_comment=selected_scores[qid], score_rubric=score_rubric)
        
        contents.append(text_content)
        # print(text_content)

        start_time = time.time()

        if args.api == 'gemini':
            response_tuple = query_gemini(clients, api_keys, args.model, contents, args.max_retries, last_successful_client_idx)
        else:  # openai
            response_tuple = query_openai(clients, api_keys, args.model, contents, args.max_tokens, args.max_retries, last_successful_client_idx, args.connection_retries)

        if response_tuple[0]:
            response, successful_client_idx = response_tuple
            # Update the last successful client index for the next query
            last_successful_client_idx = successful_client_idx
            print(f"Successfully used API key {successful_client_idx+1}")
        else:
            response = None

        end_time = time.time()

        # Process response
        if response:
            if args.api == 'gemini':
                response_text = response.text
            else:  # openai
                response_text = response.choices[0].message.content
            if response_text is None or len(response_text.strip()) == 0:
                print("Empty response received.")
                continue
            # cache the response
            with open(os.path.join(args.cache_dir, f'{qid}.txt'), 'w') as file:
                file.write(response_text)
            print(f"Response time: {end_time - start_time:.2f} seconds")

            # make sure the response follows the expected format
            try:
                print("Raw Response:\n", response_text)
                response_json = parse_llm_with_jiter(response_text.strip(), qa_format=True)
                print("Parsed JSON Response:\n", response_json)
                with open(out_file, 'w') as f:
                    json.dump(response_json, f, indent=4)
            except json.JSONDecodeError:
                print("Error: Response is not valid JSON.")
                logger.log(str(f"{qid}\n{response_text}"))


def merge_qa_files(qa_dir, out_file, supp_data_file=None):
    if supp_data_file:
        with open(supp_data_file, 'r') as f:
            supp_data = json.load(f)
            supp_info = {item['qid']: {"visual_indices": item['visual_indices'], "image_paths": item['image_paths'], "question_type": item['question_type']} for item in supp_data}
    merged_qas = []
    for filename in os.listdir(qa_dir):
        if filename.endswith('.json'):
            with open(os.path.join(qa_dir, filename), 'r') as f:
                qa = json.load(f)
                if isinstance(qa, list):
                    qa = qa[0]
                qa["qid"] = filename[:-5]  # add qid from filename
                if supp_data_file and qa["qid"] in supp_info:
                    qa.update(supp_info[qa["qid"]])
                    if "question_type" not in qa:
                        # qa["question_type"] = supp_info[qa["qid"]]["question_type"]
                        print(f"Warning: question_type missing for qid {qa['qid']}.")
                merged_qas.append(qa)
    with open(out_file, 'w') as f:
        json.dump(merged_qas, f, indent=4)


if __name__ == '__main__':
    main()
    merge_qa_files('data/memory_qwen/qwen_reviser3/', 'output/memory_qwen/qwen_reviser_merged3.json', supp_data_file='output/erqa_plus_qwen_300_original.json')