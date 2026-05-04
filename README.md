# ERQA-Plus: A Diagnostic Benchmark for Reasoning in Embodied AI

This dataset is an extension of Google DeepMind's [Gemini Robotics release](https://deepmind.google/discover/blog/gemini-robotics-brings-ai-into-the-physical-world/). ERQA-Plus contains 1,766 question-answer instances grounded in 711 robot-centric images and organized according to a structured taxonomy spanning perceptual, action-centric, social-interaction, navigation-environmental, and contextual commonsense reasoning.


### Setup Instructions

#### 1. Install Dependencies

1. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set up your API keys. You can easily register a new Gemini API key [here](https://aistudio.google.com/app/apikey).

## API Key Configuration

There are multiple ways to provide API keys to the evaluation harness:

#### Option 1: Environment Variables

Set environment variables for the APIs you want to use:

```bash
# For Gemini API
export GEMINI_API_KEY="your_gemini_api_key_here"

# For OpenAI API
export OPENAI_API_KEY="your_openai_api_key_here"
```

#### Option 2: Command-line Arguments

Provide API keys directly as command-line arguments:

```bash
# For a single Gemini API key
python create_dataset.py --gemini_api_key YOUR_GEMINI_API_KEY

# For a single OpenAI API key
python create_dataset.py --api openai --openai_api_key YOUR_OPENAI_API_KEY
```

#### Option 3: API Keys File

Create a text file with your API keys and provide the path to the file. This is helpful when you have multiple API keys for the same API and are running into rate limits per key.

```bash
# Using a keys file
python create_dataset.py --api_keys_file path/to/your/keys.txt
```

The keys file should have one key per line, the keys will be assumed to be for the API specified with the `--api` argument.

```
YOUR_API_KEY_1
YOUR_API_KEY_2
```

### QA generator
```bash
# Using a keys file
python create_dataset.py --api_keys_file path/to/your/keys.txt
```
Then, run `aggregated_data = aggregate_json_files(directory='path/to/the/single/QA/directory')` in the `utils.py` file to get the aggregated dataset.


### Running the Judge Agent

For Gemini API:
```bash
# Using the Gemini Pro model
python eqa_judge.py --model gemini-3-pro-preview --round_num 1 --qa_path <path/to/the/aggregated QA file>
```

Example with multiple API keys and a keys file:
```bash
python eqa_judge.py --api_keys_file ./gemini_keys.txt
```

### Running the Reviser Agent
For OpenAI API:
```bash
python eqa_reviser.py --model gpt-4o --round_num 1 --qa_path <path/to/the/previous/revised/QA file>
```
