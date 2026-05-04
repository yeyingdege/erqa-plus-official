import os
import io
import re
import time
import base64
from urllib import response
import jiter
import json
from PIL import Image

from openai import OpenAI
from google import genai
from google.genai import types


class ResourceExhaustedError(Exception):
    pass

# Configure API key
def configure_genai_api(api_keys=None):
    """
    Configure the Gemini API with the provided keys or from environment variable.
    
    Args:
        api_keys: A single API key string or a list of API key strings
        
    Returns:
        A list of Gemini API clients
    """
    clients = []
    
    # If no keys provided, try to get from environment
    if api_keys is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables and no key provided")
        api_keys = [api_key]
    
    # Convert single key to list
    if isinstance(api_keys, str):
        api_keys = [api_keys]
    
    # Create a client for each API key
    for key in api_keys:
        clients.append(genai.Client(api_key=key))
    
    return clients, api_keys

# Configure OpenAI API
def configure_openai_api(api_keys=None):
    """
    Configure the OpenAI API with the provided keys or from environment variable.
    
    Args:
        api_keys: A single API key string or a list of API key strings
        
    Returns:
        A list of OpenAI API clients
    """
    clients = []
    
    # If no keys provided, try to get from environment
    if api_keys is None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables and no key provided")
        api_keys = [api_key]
    
    # Convert single key to list
    if isinstance(api_keys, str):
        api_keys = [api_keys]
    
    # Create a client for each API key
    for key in api_keys:
        clients.append(OpenAI(api_key=key))
    
    return clients, api_keys


# Configure Qwen API
def configure_qwen_api(api_keys=None):
    """
    Configure the Qwen API with the provided keys or from environment variable.
    
    Args:
        api_keys: A single API key string or a list of API key strings
        
    Returns:
        A list of Qwen API clients
    """
    clients = []
    # Create a client for each API key
    clients.append(OpenAI(
        api_key="{}".format(os.getenv("API_KEY", "0")),
        base_url="http://10.9.240.9:{}/v1".format(os.getenv("API_PORT", 8000)),
    ))
    api_keys = ["0"]
    return clients, api_keys


def collect_api_keys(args):
    # Collect API keys from all sources
    gemini_api_keys = []
    openai_api_keys = []

    # Add keys from command line arguments
    if args.gemini_api_key:
        gemini_api_keys.extend(args.gemini_api_key)

    if args.openai_api_key:
        openai_api_keys.extend(args.openai_api_key)

    # Add keys from file if specified
    if args.api_keys_file and os.path.exists(args.api_keys_file):
        with open(args.api_keys_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                if ':' in line:
                    api_type, key = line.split(':', 1)
                    if api_type.lower() == 'gemini':
                        gemini_api_keys.append(key)
                    elif api_type.lower() == 'openai':
                        openai_api_keys.append(key)
                else:
                    # If no prefix, assume it's for the selected API
                    if args.api == 'gemini':
                        gemini_api_keys.append(line)
                    else:
                        openai_api_keys.append(line)
    
    # If no keys provided, try environment variable
    if args.api == 'gemini' and not gemini_api_keys:
        env_key = os.environ.get("GEMINI_API_KEY")
        if env_key:
            gemini_api_keys = [env_key]
    
    if args.api == 'openai' and not openai_api_keys:
        env_key = os.environ.get("OPENAI_API_KEY")
        if env_key:
            openai_api_keys = [env_key]
    
    # Configure API clients
    if args.api == 'gemini':
        clients, api_keys = configure_genai_api(gemini_api_keys)
        print(f"Configured {len(clients)} Gemini API key(s)")
    elif args.api == 'openai':  # openai
        clients, api_keys = configure_openai_api(openai_api_keys)
        print(f"Configured {len(clients)} OpenAI API key(s)")
    elif args.api == 'qwen':  # qwen
        clients, api_keys = configure_qwen_api()
        print(f"Configured {len(clients)} Qwen API key(s)")
    return clients, api_keys


# Query Gemini API with an example
def query_gemini(clients, api_keys, model_name, contents, max_retries=1, start_client_idx=0):
    """
    Query the Gemini API with a question and images, with retry logic.
    
    Args:
        clients: List of Gemini API clients
        api_keys: List of API keys (for logging purposes)
        model_name: Name of the Gemini model to use
        contents: List containing the question segments and images in the correct order
        max_retries: Maximum number of retries per API key on resource exhaustion
        start_client_idx: Index of the client to start with (for using the last successful key)
        
    Returns:
        Tuple of (response, successful_client_idx) where successful_client_idx is the index
        of the client that successfully processed the request
    """
    # Reorder clients and api_keys to start with the specified index
    ordered_clients = clients[start_client_idx:] + clients[:start_client_idx]
    ordered_api_keys = api_keys[start_client_idx:] + api_keys[:start_client_idx]
    
    for idx, (client, key) in enumerate(zip(ordered_clients, ordered_api_keys)):
        # Calculate the original index for this client
        original_idx = (start_client_idx + idx) % len(clients)
        retry_count = 0
        
        while retry_count < max_retries:
            try:
                # Generate content
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        # thinking_config=types.ThinkingConfig(thinking_budget=8000),
                        # max_output_tokens=8500,
                        temperature=0.0
                    )
                )
                print(response.text)
                
                # Return the response and the original index of the successful client
                return response, original_idx
            except Exception as e:
                error_str = str(e)
                
                # Check if this is a resource exhaustion error (429)
                if "429 RESOURCE_EXHAUSTED" in error_str:
                    retry_count += 1
                    print(f"Resource exhaustion detected with API key {original_idx+1}. Retry {retry_count}/{max_retries}")
                    
                    if retry_count >= max_retries:
                        print(f"Maximum retries ({max_retries}) reached for API key {original_idx+1}.")
                        # Try the next API key if available
                        break
                    
                    # Use fixed 2-second backoff instead of exponential
                    print("Waiting 2 seconds before retrying...")
                    time.sleep(2)
                else:
                    # For other errors, log and return None
                    print(f"Error querying Gemini API: {error_str}")
                    return None, start_client_idx
    
    # If we've exhausted all API keys and retries
    print("All API keys have reached their quota limits. Exiting.")
    raise ResourceExhaustedError("All API keys exhausted")

# Query OpenAI API with an example
def query_openai(clients, api_keys, model_name, contents, max_tokens=300, max_retries=1, start_client_idx=0, connection_retries=5):
    """
    Query the OpenAI API with a request and images, with retry logic.
    
    Args:
        clients: List of OpenAI API clients
        api_keys: List of API keys (for logging purposes)
        model_name: Name of the OpenAI model to use (e.g., "gpt-4o", "gpt-5")
        contents: List containing the question segments and images in the correct order
        max_tokens: Maximum number of tokens in the response
        max_retries: Maximum number of retries per API key on resource exhaustion
        start_client_idx: Index of the client to start with (for using the last successful key)
        connection_retries: Maximum number of retries for connection errors
        
    Returns:
        Tuple of (response, successful_client_idx) where successful_client_idx is the index
        of the client that successfully processed the request
    """
    # Reorder clients and api_keys to start with the specified index
    ordered_clients = clients[start_client_idx:] + clients[:start_client_idx]
    ordered_api_keys = api_keys[start_client_idx:] + api_keys[:start_client_idx]
    
    # Convert contents to OpenAI format
    message_content = []
    
    for item in contents:
        if isinstance(item, str):
            message_content.append({
                "type": "text",
                "text": item
            })
        else:
            # Convert PIL image to base64
            buffered = io.BytesIO()
            item.save(buffered, format="PNG")
            img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
            
            message_content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{img_str}"
                }
            })
    
    for idx, (client, key) in enumerate(zip(ordered_clients, ordered_api_keys)):
        # Calculate the original index for this client
        original_idx = (start_client_idx + idx) % len(clients)
        retry_count = 0
        
        while retry_count < max_retries:
            # Initialize connection retry counter
            connection_retry_count = 0
            
            while connection_retry_count < connection_retries:
                try:
                    # Generate content
                    response = client.chat.completions.create(
                        model=model_name,
                        messages=[
                            {
                                "role": "user",
                                "content": message_content
                            }
                        ],
                        temperature=0.5,
                        max_tokens=max_tokens
                    )
                    
                    # Return the response and the original index of the successful client
                    return response, original_idx
                except Exception as e:
                    error_str = str(e)
                    
                    # Check if this is a connection error
                    if "Connection error" in error_str:
                        connection_retry_count += 1
                        print(f"Connection error detected with API key {original_idx+1}. Retry {connection_retry_count}/{connection_retries}")
                        
                        if connection_retry_count >= connection_retries:
                            print(f"Maximum connection retries ({connection_retries}) reached for API key {original_idx+1}.")
                            # Instead of exiting fatally, break out of the connection retry loop
                            # to try the next API key if available
                            break
                        
                        # Use fixed 2-second backoff
                        print("Waiting 2 seconds before retrying...")
                        time.sleep(2)
                    # Check if this is a rate limit error (429)
                    elif "429" in error_str:
                        retry_count += 1
                        print(f"Rate limit detected with API key {original_idx+1}. Retry {retry_count}/{max_retries}")
                        
                        if retry_count >= max_retries:
                            print(f"Maximum retries ({max_retries}) reached for API key {original_idx+1}.")
                            # Try the next API key if available
                            break
                        
                        # Use fixed 2-second backoff instead of exponential
                        print("Waiting 2 seconds before retrying...")
                        time.sleep(2)
                        # Break out of the connection retry loop to go to the rate limit retry loop
                        break
                    elif "400" in error_str:
                        # Generate content
                        response = client.chat.completions.create(
                            model=model_name,
                            messages=[
                                {
                                    "role": "user",
                                    "content": message_content
                                }
                            ],
                            temperature=1,
                            max_completion_tokens=max_tokens
                        )
                        
                        # Return the response and the original index of the successful client
                        return response, original_idx
                    else:
                        # For other errors, log and return None
                        print(f"Error querying OpenAI API: {error_str}")
                        return None, start_client_idx
            
            # If we've exhausted connection retries, break out of the rate limit retry loop
            # to try the next API key
            if connection_retry_count >= connection_retries:
                break
    
    # If we've exhausted all API keys and retries
    print("All API keys have reached their quota limits or encountered persistent connection errors. Exiting.")
    raise ResourceExhaustedError("All API keys exhausted")


def parse_malformed_llm_output(text: str) -> list[dict]:
    """
    Parse LLM output that's structured but not valid JSON format.
    Extracts multiple question blocks into a list of dictionaries.
    """
    # Split by double newlines to separate each question block
    blocks = text.strip().split('\n\n')
    
    results = []
    
    for block in blocks:
        if not block.strip():
            continue
            
        item = {}
        
        # Extract type
        type_match = re.search(r'"type":\s*"([^"]+)"', block)
        if type_match:
            item['type'] = type_match.group(1)
        else:
            match = re.search(r'"type":\s*(.+)', text)
            if match:
                # Remove quotes and whitespace
                item['type'] =  match.group(1).strip().strip('"').strip("'")
        # extract question type
        question_type_match = re.search(r'"question_type":\s*"(.+?)"', block)
        if question_type_match:
            item['question_type'] = question_type_match.group(1)
        # Extract question
        # question_match = re.search(r'"question":\s*(.+?)(?=\n"choices")', block, re.DOTALL)
        # if question_match:
        #     item['question'] = question_match.group(1).strip().strip('"')
        question_match = re.search(r'"question":\s*"(.+?)"', block)
        if question_match:
            item['question'] = question_match.group(1)
        
        # Extract choices (as array)
        choices_match = re.search(r'"choices":\s*\[(.+?)\]', block, re.DOTALL)
        if choices_match:
            choices_str = choices_match.group(1)
            # Split by comma and clean up each choice
            choices = [c.strip().strip('"') for c in re.findall(r'"([^"]+)"', choices_str)]
            item['choices'] = choices
        
        # Extract answer
        answer_match = re.search(r'"answer":\s*"([^"]+)"', block)
        if answer_match:
            item['answer'] = answer_match.group(1)
        
        # Extract explanation
        explanation_match = re.search(r'"explanation":\s*(.+?)(?=\n\n|$)', block, re.DOTALL)
        if explanation_match:
            item['explanation'] = explanation_match.group(1).strip().strip('"')
        
        if item:  # Only add if we found at least some data
            results.append(item)
    
    return results


def extract_judge_response(text: str) -> dict:
    """
    json keys to extract:

    :score: int
    :short_explanation: str
    :detected_issue: list[str]
    """
    # Extract JSON from markdown code block
    json_match = re.search(r'```(?:json)?\s*\n(.*?)\n```', text, re.DOTALL)
    
    if json_match:
        json_str = json_match.group(1)
        return json.loads(json_str)
    else:
        try:
            # Fallback: try to parse the entire text as JSON
            return json.loads(text)
        except json.JSONDecodeError:
            # Extract JSON objects from text and parse them into dictionaries.
            # This pattern matches balanced curly brackets
            pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
            # Find all matches
            matches = re.findall(pattern, text)

            for match in matches:
                try:
                    parsed = json.loads(match)
                    return parsed
                except json.JSONDecodeError as e:
                    print(f"Failed to parse: {match}")
                    print(f"Error: {e}")
            return None


def parse_llm_with_jiter(output: str, qa_format: bool=True):
    # Extract JSON from markdown code block
    json_match = re.search(r'```(?:json)?\s*\n(.*?)\n```', output, re.DOTALL)
    
    if json_match:
        json_str = json_match.group(1)
        # Remove trailing commas before } or ]
        json_str = re.sub(r',\s*([}\]])', r'\1', json_str)
        # Parse with jiter
        try:
            return jiter.from_json(json_str.encode())
        except ValueError:
            # Fallback: try standard json with relaxed parsing
            try:
                import json5  # pip install json5
                return json5.loads(json_str)
            except Exception:
                raise
    elif qa_format:
        json_data = parse_malformed_llm_output(output)
        if json_data == []:
            try:
                json_str = re.sub(r',\s*([}\]])', r'\1', output.replace("'", '"'))
                json_data = json.loads(json_str)
            except Exception as e:
                print(f"Error parsing QA format: {e}")
        return json_data
    else:
        json_data = extract_judge_response(output)
        return json_data


def extract_to_json(text, overwrite_json=False, filename='output.json'):
    """
    Extract structured text into JSON format.
    Args:
        text: String containing the structured data
    Returns:
        list: Parsed data as a list of dictionaries
    """
    blocks = text.strip().split('\n\n')
    
    results = []
    
    for block in blocks:
        if not block.strip():
            continue

        lines = block.strip().split('\n')
        if len(lines) == 1:
            data = json.loads(lines[0])
            results.append(data)
            continue
        
        data = {}
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Split on first colon to separate key and value
            if ':' in line:
                key, value = line.split(':', 1)
                key = key.strip().strip('"')
                value = value.strip().strip('"')
                
                # Handle different value types
                if key == "choices":
                    # Parse choices array
                    # Remove brackets and split by comma
                    value = value.strip('[]')
                    # matches any character EXCEPT "
                    choices = re.findall(r'"([^"]*)"', value)
                    if len(choices) == 0:
                        # Split by pattern: letter followed by closing parenthesis
                        parts = re.split(r'[A-Z]\)\s*', value)
                        # Filter out empty strings and strip whitespace
                        choices = [part.strip() for part in parts if part.strip()]
                    assert len(choices) == 4, f"Expected 4 choices, got {len(choices)}: {choices}"
                    data[key] = choices
                elif key == "answer":
                    data[key] = value
                elif key == "type":
                    data[key] = value
                else:
                    # For question and explanation, just store the value
                    data[key] = value
        results.append(data)
    if overwrite_json:
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)
    return results


def test_gemini_api_setup(api_key):
    clients, api_keys = configure_genai_api(api_key)
    response = clients[0].models.generate_content(
        model="gemini-3-pro-preview",
        contents="Tell me a joke about humans and AI.",
    )
    # response = clients[0].models.generate_content(
    #     model="gemini-3-pro-preview",
    #     contents=[Image.open("data/images/80_0.png"), Image.open("data/images/80_1.png"), "Describe the scene."]
    # )
    print(response.text)


if __name__ == "__main__":
    # print(parse_llm_with_jiter(output=sample))
    text = open('data/.cache_qwen/13_1.txt', 'r').read()
    # results = extract_to_json(text, overwrite_json=False, filename='output.json')
    data = parse_llm_with_jiter(text.strip(), qa_format=True)
    print(data)
