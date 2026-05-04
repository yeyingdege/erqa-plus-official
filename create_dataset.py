import os
import time
import json
import argparse
import tensorflow as tf
from PIL import Image
from logger import setup_logger
from prompts.prompt import prompt
from loading_example import parse_example
from llms import collect_api_keys, query_gemini, query_openai, parse_llm_with_jiter


def parse_args():
    parser = argparse.ArgumentParser(description='Multimodal API Evaluation Harness')
    parser.add_argument('--tfrecord_path', type=str, default='./data/erqa.tfrecord',
                        help='Path to the TFRecord file')
    parser.add_argument('--add_image_dir', type=str, default='data/add_imgs',
                        help='Directory containing additional images')
    parser.add_argument('--api', type=str, choices=['gemini', 'openai'], default='openai',
                        help='API to use: gemini or openai')
    parser.add_argument('--model', type=str, default='gpt-4o',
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
    parser.add_argument('--max_tokens', type=int, default=6000,
                        help='Maximum number of tokens in the response (for OpenAI only)')
    parser.add_argument('--connection_retries', type=int, default=5,
                        help='Maximum number of retries for connection errors (for OpenAI only, default: 5)')
    parser.add_argument('--out_dir', type=str, default='data/gpt_add/',
                        help='The generated qa directory from gpt')
    parser.add_argument('--cache_dir', type=str, default='data/.cache/',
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
        else:  # openai
            args.model = 'gpt-4o' #'gpt-4o'

    clients, api_keys = collect_api_keys(args)

    logger = setup_logger(args.model, ".", 0, filename=f"data/{args.model}.log")

    # Path to the TFRecord file
    tfrecord_path = './data/erqa.tfrecord'
    # Load TFRecord dataset
    dataset = tf.data.TFRecordDataset(tfrecord_path)
    dataset = dataset.map(parse_example)
    
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    last_successful_client_idx = 0
    for i, example in enumerate(dataset):
        if args.gen_id is not None and i != args.gen_id:
            continue
        out_file = os.path.join(args.out_dir, f'{i}.json')
        if os.path.exists(out_file):
            print(f"Output file {out_file} already exists. Skipping example {i}.")
            continue
        # Extract data from example
        images_encoded = example['image/encoded'].numpy()
        # Convert encoded images to PIL images
        contents = []
        for img_encoded in images_encoded:
            # Decode the image tensor
            img_tensor = tf.io.decode_image(img_encoded).numpy()
            pil_img = Image.fromarray(img_tensor)
            contents.append(pil_img)
        contents.append(prompt)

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
                # cache the response
                with open(os.path.join(args.cache_dir, f'{i}.txt'), 'w') as file:
                    file.write(response_text)
            print(f"Response time: {end_time - start_time:.2f} seconds")

            # make sure the response follows the expected format
            try:
                print("Raw Response:\n", response_text)
                response_json = parse_llm_with_jiter(response_text.strip())
                print("Parsed JSON Response:\n", response_json)
                with open(out_file, 'w') as f:
                    json.dump(response_json, f, indent=4)
            except json.JSONDecodeError:
                print("Error: Response is not valid JSON.")
                logger.log(f"{i}\n{response_text}")


def main_add(): # create dataset given the additional images
    args = parse_args()
    # Set default model based on API
    if args.model is None:
        if args.api == 'gemini':
            args.model = 'gemini-3-pro-preview' #'gemini-2.0-flash-exp'
        else:  # openai
            args.model = 'gpt-4o' #'gpt-4o'

    clients, api_keys = collect_api_keys(args)

    logger = setup_logger(args.model, ".", 0, filename=f"data/{args.model}.log")
    
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    # Load additional images
    add_image_paths = [os.path.join(args.add_image_dir, f) for f in os.listdir(args.add_image_dir) if f.endswith(('.jpg', '.png'))]
    add_image_paths = sorted(add_image_paths)  # sort the image paths to ensure a consistent order
    # get a list of image ids from the filenames, assuming the filename format is like "123_0.jpg"
    add_image_ids = [int(os.path.basename(path).split('_')[0]) for path in add_image_paths]
    add_image_ids = list(set(add_image_ids))
    last_successful_client_idx = 0
    for i in add_image_ids:
        if args.gen_id is not None and i != args.gen_id:
            continue
        out_file = os.path.join(args.out_dir, f'{i}.json')
        if os.path.exists(out_file):
            print(f"Output file {out_file} already exists. Skipping example {i}.")
            continue
        # Read PIL images
        image_list = []
        for img_path in add_image_paths:
            if int(os.path.basename(img_path).split('_')[0]) == i:
                image_list.append(img_path)
        image_list = sorted(image_list)  # sort the images to ensure a consistent order
        contents = []
        for img_path in image_list:
            pil_img = Image.open(img_path)
            contents.append(pil_img)
        contents.append(prompt)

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
                # cache the response
                with open(os.path.join(args.cache_dir, f'{i}.txt'), 'w') as file:
                    file.write(response_text)
            print(f"Response time: {end_time - start_time:.2f} seconds")

            # make sure the response follows the expected format
            try:
                print("Raw Response:\n", response_text)
                response_json = parse_llm_with_jiter(response_text.strip())
                print("Parsed JSON Response:\n", response_json)
                with open(out_file, 'w') as f:
                    json.dump(response_json, f, indent=4)
            except json.JSONDecodeError:
                print("Error: Response is not valid JSON.")
                logger.log(f"{i}\n{response_text}")


if __name__ == '__main__':
    # main()
    main_add()