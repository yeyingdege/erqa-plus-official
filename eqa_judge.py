import os
import time
import json
import argparse
from PIL import Image
from logger import setup_logger
from prompts.prompt import erqa_instruction
from prompts.judge_agent_prompt import judge_agent_prompt
from llms import collect_api_keys, query_gemini, query_openai, parse_llm_with_jiter


def parse_args():
    parser = argparse.ArgumentParser(description='Multimodal API Evaluation Harness')
    parser.add_argument('--round_num', type=int, default=4,
                        help='The round number of the judge has been doing, used for formatting the judge memory')
    parser.add_argument('--enable_memory', type=bool, default=True)
    parser.add_argument('--qa_path', type=str, default='output/all_memory/gpt_reviser_merged3.json',
                        help='Path to the QA file')
    parser.add_argument('--original_qa_file', type=str, default='output/erqa_plus_gpt_add.json')
    parser.add_argument('--selected_ids_path', type=str, default='')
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
    parser.add_argument('--out_dir', type=str, default='data/memory/qwen_judge_round1/', # data/gemini3pro_judge/
                        help='The judge result directory from llm')
    parser.add_argument('--cache_dir', type=str, default='data/memory/.cache_qwen_judge_round1/',
                        help='llm raw response cache directory')
    parser.add_argument('--gen_id', type=int, default=None,
                        help='generate qa for the given id only')
    args = parser.parse_args()
    return args


def format_question_and_judge_memory(qid, round_num, reviser_path_prefix="data/memory/gpt_reviser", 
                                      judge_path_prefix="data/memory/gemini3pro_judge_round",
                                      original_file="output/erqa_plus_gpt.json"):
    memory = ""
    for r in range(1, round_num+1):
        memory += f"Round {r}:\n"
        if r == 1:
            all_data = json.load(open(original_file, 'r'))
            all_data = {item['qid']: item for item in all_data}
            question_text = f"Question:\n{all_data[qid]['question']}".replace(erqa_instruction, "")
            answer_text = f"Ground-Truth:\n{all_data[qid]['answer']}. {all_data[qid]['explanation']}"
            question_type_text = f"Question Type:\n{all_data[qid]['question_type']}"
            memory += question_text + "\n" + answer_text + "\n" + question_type_text + "\n"
            if round_num == 1:
                return memory
        else:
            revised_file = os.path.join(f'{reviser_path_prefix}{r-1}/', f'{qid}.json')
            if os.path.exists(revised_file):
                with open(revised_file, 'r') as f:
                    question = json.load(f)
                if isinstance(question, list):
                    question = question[0]
            else:
                print(f"Warning: Revised file for round {r-1} not found for qid {qid}. Using original question for this round.")
                question = {
                    "question_type": all_data[qid]['question_type'],
                    "question": all_data[qid]['question'],
                    "choices": all_data[qid]['choices'],
                    "answer": all_data[qid]['answer'],
                    "explanation": all_data[qid]['explanation']
                }
            question_text = f"Question:\n{question['question']}".replace(erqa_instruction, "")
            if 'choices' not in question_text or 'Choices' not in question_text:
                choice_text = '. '.join(question['choices'])
                question_text = f"{question_text.strip()} Choices: {choice_text}."
            answer_text = f"Ground-Truth:\n{question['answer']}. {question['explanation']}"
            question_type_text = f"Question Type:\n{question['question_type']}"
            memory += question_text + "\n" + answer_text + "\n" + question_type_text + "\n"
        if r < round_num:
            judge_comment_file = os.path.join(f'{judge_path_prefix}{r}/', f'{qid}.json')
            with open(judge_comment_file, 'r') as f:
                judge_comment = json.load(f)
            memory += f"Judge Comment:\n{json.dumps(judge_comment, indent=4)}\n"
    return memory


def main():
    args = parse_args()
    # Set default model based on API
    if args.model is None:
        if args.api == 'gemini':
            args.model = 'gemini-3-pro-preview' #'gemini-2.0-flash-exp'
        elif args.api == 'openai':  # openai
            args.model = 'gpt-5' #'gpt-4o'
        else:
            args.model = 'Qwen3-VL-32B-Thinking'

    clients, api_keys = collect_api_keys(args)

    logger = setup_logger(args.model, ".", 0, filename=f"data/{args.model}.log")

    all_data = json.load(open(args.qa_path, 'r'))
    all_data = {item['qid']: item for item in all_data}
    if os.path.exists(args.selected_ids_path):
        selected_scores = json.load(open(args.selected_ids_path, 'r'))
        selected_ids = selected_scores.keys()
    else:
        selected_ids = all_data.keys()
    
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    last_successful_client_idx = 0
    for i, qid in enumerate(selected_ids):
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
    
        if args.enable_memory:
            if args.api == 'gemini':
                memory = format_question_and_judge_memory(qid, round_num=args.round_num, original_file = args.original_qa_file)
            else:
                memory = format_question_and_judge_memory(qid, round_num=args.round_num, original_file = args.original_qa_file,
                                                        reviser_path_prefix="data/memory/qwen_reviser",
                                                        judge_path_prefix="data/memory/qwen_judge_round")
            text_content = judge_agent_prompt + "\n" + memory + "Judge Comment:\n"
        else:
            question_text = f"Question:\n{example['question']}".replace(erqa_instruction, "")
            answer_text = f"Ground-Truth:\n{example['answer']}. {example['explanation']}"
            text_content = judge_agent_prompt + "\n" + question_text + "\n" + answer_text
            # print(question_text + "\n" + answer_text)
        contents.append(text_content)
        
        if args.api == 'qwen':
            example['image_paths'] = example['image_paths'][:4] # qwen-32b-think can only handle up to 4 images
        for img_path in example['image_paths']:
            pil_img = Image.open(img_path)
            contents.append(pil_img)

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
                response_json = parse_llm_with_jiter(response_text.strip(), qa_format=False)
                print("Parsed JSON Response:\n", response_json)
                with open(out_file, 'w') as f:
                    json.dump(response_json, f, indent=4)
            except json.JSONDecodeError:
                print("Error: Response is not valid JSON.")
                logger.log(str(f"{qid}\n{response_text}"))


def aggregate_judge_results(directory, out_file='output/gemini3pro_judge_results_aggregated.json'):
    aggregated_results = {}
    # Sort files numerically based on filename before processing
    filenames = sorted(os.listdir(directory), key=lambda x: int(x.split('.')[0]))
    
    for filename in filenames:
        if filename.endswith('.json'):
            file_path = os.path.join(directory, filename)
            with open(file_path, 'r') as file:
                data = json.load(file)
                qid = filename[:-5]
                aggregated_results[qid] = data
    with open(out_file, 'w') as f:
        json.dump(aggregated_results, f, indent=4)
    return aggregated_results



if __name__ == '__main__':
    main()
    aggregate_judge_results("data/memory/gemini3pro_judge_round4", out_file='output/all_memory/gemini3pro_judge_results_aggregated_round4.json')