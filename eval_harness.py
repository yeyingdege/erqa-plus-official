import os
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import time
import argparse
from collections import defaultdict
from llms import collect_api_keys, query_gemini, query_openai


# Parse TFRecord example
def parse_example(example_proto):
    """Parse a TFRecord example containing question, image, answer, and metadata."""
    feature_description = {
        'answer': tf.io.FixedLenFeature([], tf.string),
        'image/encoded': tf.io.VarLenFeature(tf.string),
        'question_type': tf.io.VarLenFeature(tf.string),
        'visual_indices': tf.io.VarLenFeature(tf.int64),
        'question': tf.io.FixedLenFeature([], tf.string)
    }

    # Parse the example
    parsed_features = tf.io.parse_single_example(example_proto, feature_description)

    # Convert sparse tensors to dense tensors
    parsed_features['visual_indices'] = tf.sparse.to_dense(parsed_features['visual_indices'])
    parsed_features['image/encoded'] = tf.sparse.to_dense(parsed_features['image/encoded'])
    parsed_features['question_type'] = tf.sparse.to_dense(parsed_features['question_type'])

    return parsed_features

# Convert TF tensor image to PIL Image
def tensor_to_pil(image_tensor):
    """Convert a TensorFlow image tensor to a PIL Image."""
    if isinstance(image_tensor, bytes):
        return Image.open(io.BytesIO(image_tensor))
    else:
        # If it's a numpy array
        return Image.fromarray(image_tensor.astype('uint8'))


# Custom exception for resource exhaustion
class ResourceExhaustedError(Exception):
    pass

# Print evaluation summary
def print_summary(total_examples, correct_examples, single_image_total, single_image_correct, 
                 multi_image_total, multi_image_correct, question_type_stats):
    """Print the evaluation summary statistics."""
    print("\n=== Evaluation Summary ===")
    print(f"Total examples: {total_examples}")
    
    if total_examples > 0:
        print(f"Overall accuracy: {correct_examples/total_examples:.2%} ({correct_examples}/{total_examples})")
    else:
        print("No examples processed")
    
    if single_image_total > 0:
        print(f"Single-image accuracy: {single_image_correct/single_image_total:.2%} ({single_image_correct}/{single_image_total})")
    else:
        print("No single-image examples processed")
    
    if multi_image_total > 0:
        print(f"Multi-image accuracy: {multi_image_correct/multi_image_total:.2%} ({multi_image_correct}/{multi_image_total})")
    else:
        print("No multi-image examples processed")
    
    # Print accuracy by question type
    if question_type_stats:
        print("\n--- Accuracy by Question Type ---")
        for q_type, stats in sorted(question_type_stats.items()):
            total = stats['total']
            correct = stats['correct']
            if total > 0:
                print(f"{q_type}: {correct/total:.2%} ({correct}/{total})")
            else:
                print(f"{q_type}: No examples")

def main():
    parser = argparse.ArgumentParser(description='Multimodal API Evaluation Harness')
    parser.add_argument('--tfrecord_path', type=str, default='./data/erqa.tfrecord',
                        help='Path to the TFRecord file')
    parser.add_argument('--api', type=str, choices=['gemini', 'openai'], default='gemini',
                        help='API to use: gemini or openai')
    parser.add_argument('--model', type=str, default=None,
                        help='Model name to use (defaults: gemini-2.0-flash-exp for Gemini, gpt-4o for OpenAI). '
                             'Available Gemini models include: gemini-2.0-flash-exp, gemini-2.0-pro, gemini-2.0-pro-exp-02-05')
    parser.add_argument('--gemini_api_key', type=str, default=None, action='append',
                        help='Gemini API key (can be specified multiple times for multiple keys)')
    parser.add_argument('--openai_api_key', type=str, default=None, action='append',
                        help='OpenAI API key (can be specified multiple times for multiple keys)')
    parser.add_argument('--api_keys_file', type=str, default=None,
                        help='Path to a file containing API keys (one per line, format: "gemini:KEY" or "openai:KEY")')
    parser.add_argument('--num_examples', type=int, default=1,
                        help='Number of examples to process')
    parser.add_argument('--max_retries', type=int, default=2,
                        help='Maximum number of retries per API key on resource exhaustion (default: 2)')
    parser.add_argument('--max_tokens', type=int, default=300,
                        help='Maximum number of tokens in the response (for OpenAI only)')
    parser.add_argument('--connection_retries', type=int, default=5,
                        help='Maximum number of retries for connection errors (for OpenAI only, default: 5)')
    
    args = parser.parse_args()
    
    # Set default model based on API
    if args.model is None:
        if args.api == 'gemini':
            args.model = 'gemini-2.0-flash-exp'
        else:  # openai
            args.model = 'gpt-4o'
    
    # Collect API keys from all sources
    clients, api_keys = collect_api_keys(args)
    
    # Load TFRecord dataset
    dataset = tf.data.TFRecordDataset(args.tfrecord_path)
    dataset = dataset.map(parse_example)
    
    # Initialize counters for tracking accuracy
    total_examples = 0
    correct_examples = 0
    single_image_total = 0
    single_image_correct = 0
    multi_image_total = 0
    multi_image_correct = 0
    
    # Track accuracy by question type
    question_type_stats = defaultdict(lambda: {'total': 0, 'correct': 0})
    
    # Track the last successful client index
    last_successful_client_idx = 0
    
    # Process examples
    try:
        for i, example in enumerate(dataset.take(args.num_examples)):
            # Extract data from example
            answer = example['answer'].numpy().decode('utf-8')
            images_encoded = example['image/encoded'].numpy()
            question_type = example['question_type'][0].numpy().decode('utf-8') if len(example['question_type']) > 0 else "Unknown"
            visual_indices = example['visual_indices'].numpy()
            question = example['question'].numpy().decode('utf-8')
            
            print(f"\n--- Example {i+1} ---")
            print(f"Question: {question}")
            print(f"Question Type: {question_type}")
            print(f"Ground Truth Answer: {answer}")
            print(f"Number of images: {len(images_encoded)}")
            print(f"Visual indices: {visual_indices}")
            print(f"Starting with API key {last_successful_client_idx+1}")
            
            # Convert encoded images to PIL images
            pil_images = []
            for img_encoded in images_encoded:
                # Decode the image tensor
                img_tensor = tf.io.decode_image(img_encoded).numpy()
                pil_img = Image.fromarray(img_tensor)
                pil_images.append(pil_img)
            
            # Prepare contents for API based on visual_indices
            # Create a list of (image, index) pairs
            image_index_pairs = list(zip(pil_images, visual_indices))
            
            # Sort by visual_indices
            image_index_pairs.sort(key=lambda x: x[1])
            
            # Split the question text and interleave with images
            contents = []
            
            # Handle case where visual_indices is empty (place images at the beginning)
            if len(visual_indices) == 0:
                # Add all images at the beginning
                for img in pil_images:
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
            
            # Print the content structure for debugging
            content_structure = []
            for item in contents:
                if isinstance(item, str):
                    content_structure.append(f"Text: '{item}'")
                else:
                    content_structure.append("Image")
            print(f"Content structure: {content_structure}")
            
            # Query API with retry logic, starting with the last successful client
            print(f"Querying {args.api.capitalize()} API...")
            start_time = time.time()
            
            if args.api == 'gemini':
                response_tuple = query_gemini(clients, api_keys, args.model, contents, args.max_retries, last_successful_client_idx)
            else:  # openai
                response_tuple = query_openai(clients, api_keys, args.model, contents, args.max_tokens, args.max_retries, last_successful_client_idx, args.connection_retries)
            
            if response_tuple:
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
                
                print(f"{args.api.capitalize()} Response: {response_text}")
                print(f"Response time: {end_time - start_time:.2f} seconds")
                
                # Check if the answer is correct (exact match)
                is_correct = response_text.replace(".", "").strip().lower() == answer.strip().lower()
                
                # Update counters
                total_examples += 1
                if is_correct:
                    correct_examples += 1
                    print("✓ Correct answer (exact match)")
                else:
                    print("✗ Incorrect answer (based on exact match)")
                
                # Track single vs multi-image accuracy
                if len(images_encoded) == 1:
                    single_image_total += 1
                    if is_correct:
                        single_image_correct += 1
                else:
                    multi_image_total += 1
                    if is_correct:
                        multi_image_correct += 1
                
                # Track accuracy by question type
                question_type_stats[question_type]['total'] += 1
                if is_correct:
                    question_type_stats[question_type]['correct'] += 1
            else:
                print(f"Failed to get response from {args.api.capitalize()} API")
            
            print("-" * 50)
    
    except ResourceExhaustedError:
        # We've hit a resource exhaustion error with all API keys, exit early but still print summary
        print("\nExiting early due to all API keys being exhausted.")
    
    except KeyboardInterrupt:
        print("\nEvaluation interrupted by user.")
    
    except Exception as e:
        print(f"\nUnexpected error: {e}")
    
    finally:
        # Always print summary, even if we exit early
        print_summary(total_examples, correct_examples, single_image_total, single_image_correct, 
                     multi_image_total, multi_image_correct, question_type_stats)

if __name__ == "__main__":
    main() 