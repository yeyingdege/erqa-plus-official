import os
import time
import json
import argparse
import re
from PIL import Image
from tqdm import tqdm
from logger import setup_logger
from prompts.prompt import prompt, prompt_for_specified_reasoning, subtype_dict
from loading_example import parse_example
from llms import collect_api_keys, query_gemini, query_openai, parse_llm_with_jiter


def parse_args():
    parser = argparse.ArgumentParser(description='Multimodal API Evaluation Harness')
    parser.add_argument('--reference_qa_file', type=str, default='output/erqa_plus_gpt_300_revised_gemini.json')
    parser.add_argument('--api', type=str, choices=['gemini', 'openai', 'qwen'], default='qwen',
                        help='API to use: gemini, openai, or qwen')
    parser.add_argument('--model', type=str, default=None,
                        help='Model name to use (defaults: gemini-2.0-flash-exp for Gemini, gpt-4o for OpenAI). '
                             'Available Gemini models include: gemini-2.0-flash-exp, gemini-2.0-pro, gemini-2.0-pro-exp-02-05')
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
    parser.add_argument('--out_dir', type=str, default='data/qwen/',
                        help='The generated qa directory from qwen')
    parser.add_argument('--cache_dir', type=str, default='data/.cache_qwen/',
                        help='llm raw response cache directory')
    parser.add_argument('--gen_id', type=int, default=None,
                        help='generate qa for the given id only')
    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    # Set default model based on API
    if args.model is None:
        if args.api == 'gemini':
            args.model = 'gemini-3-pro-preview' #'gemini-2.0-flash-exp'
        elif args.api == 'openai':  # openai
            args.model = 'gpt-4o' #'gpt-4o'
        else:
            args.model = 'Qwen3-VL-32B-Thinking'
    clients, api_keys = collect_api_keys(args)

    logger = setup_logger(args.model, ".", 0, filename=f"data/{args.model}.log")
    
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    # Load reference QA
    reference_qa = json.load(open(args.reference_qa_file, 'r'))
    last_successful_client_idx = 0
    for _, item in tqdm(enumerate(reference_qa)):
        qid = item['qid']
        if args.gen_id is not None and qid != args.gen_id:
            continue
        out_file = os.path.join(args.out_dir, f'{qid}.json')
        if os.path.exists(out_file):
            print(f"Output file {out_file} already exists. Skipping example {qid}.")
            continue
        # Read PIL images
        image_list = item['image_paths'][:4] # Qwen3-VL-32B-Thinking can only take up to 4 images as input.
        contents = []
        for img_path in image_list:
            pil_img = Image.open(img_path)
            contents.append(pil_img)
        reasoning_type = item['question_type']
        prompt_for_specified_reasoning_filled = prompt_for_specified_reasoning.format(specified_type=reasoning_type, description=subtype_dict[reasoning_type])
        contents.append(prompt_for_specified_reasoning_filled)

        start_time = time.time()

        if args.api == 'gemini':
            response_tuple = query_gemini(clients, api_keys, args.model, contents, args.max_retries, last_successful_client_idx)
        else:  # openai or qwen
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
                if args.api == 'qwen':
                    pattern = r'(?<=\n</think>\n\n)(.*)'
                    match = re.search(pattern, response_text, re.DOTALL)
                    if match:
                        response_text = match.group(0).strip('.')
                # cache the response
                with open(os.path.join(args.cache_dir, f'{qid}.txt'), 'w') as file:
                    file.write(response_text)
            print(f"Response time: {end_time - start_time:.2f} seconds")

            # make sure the response follows the expected format
            try:
                print("Raw Response:\n", response_text)
                response_json = parse_llm_with_jiter(response_text.strip())
                if len(response_json) > 0:
                    print("Parsed JSON Response:\n", response_json)
                    with open(out_file, 'w') as f:
                        json.dump(response_json, f, indent=4)
            except json.JSONDecodeError:
                print("Error: Response is not valid JSON.")
                logger.log(f"{qid}\n{response_text}")


if __name__ == '__main__':
    main()