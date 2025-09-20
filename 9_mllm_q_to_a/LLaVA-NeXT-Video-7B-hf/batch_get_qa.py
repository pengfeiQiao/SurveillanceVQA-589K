import av
import torch
import numpy as np
import os
import json
from huggingface_hub import hf_hub_download
from transformers import LlavaNextVideoProcessor, LlavaNextVideoForConditionalGeneration
import argparse
from tqdm import tqdm

# Set model ID and path
model_id = "llava-hf/LLaVA-NeXT-Video-7B-hf"

# Set environment variables
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'

# Load model and processor
model = LlavaNextVideoForConditionalGeneration.from_pretrained(
    model_id, 
    torch_dtype=torch.float16, 
    low_cpu_mem_usage=True, 
).to(0)

processor = LlavaNextVideoProcessor.from_pretrained(model_id)

# Read frames from video
def read_video_pyav(container, indices):
    '''
    Decode the video with PyAV decoder.
    Args:
        container (`av.container.input.InputContainer`): PyAV container.
        indices (`List[int]`): List of frame indices to decode.
    Returns:
        result (np.ndarray): np array of decoded frames of shape (num_frames, height, width, 3).
    '''
    frames = []
    container.seek(0)
    start_index = indices[0]
    end_index = indices[-1]
    for i, frame in enumerate(container.decode(video=0)):
        if i > end_index:
            break
        if i >= start_index and i in indices:
            frames.append(frame)
    return np.stack([x.to_ndarray(format="rgb24") for x in frames])

# Process JSON file and generate answers
def process_json_file(json_file, video_file):
    with open(json_file, 'r') as f:
        data = json.load(f)

    # Process each QA pair
    for key, qa_pairs in data.items():
        if isinstance(qa_pairs, list):  # Only process lists containing QA pairs
            for qa in qa_pairs:
                question = qa["Q"]

                # Load video frames
                container = av.open(video_file)
                total_frames = container.streams.video[0].frames
                indices = np.arange(0, total_frames, total_frames / 32).astype(int)  # Uniformly sample 32 frames from the video
                clip = read_video_pyav(container, indices)
                
                # Build conversation input
                conversation = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": question},
                            {"type": "video"},
                        ],
                    }
                ]
                
                prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
                inputs_video = processor(text=prompt, videos=clip, padding=True, return_tensors="pt").to(model.device)

                # Model generates the answer
                output = model.generate(**inputs_video, max_new_tokens=1000, do_sample=False)

                # Decode the generated text
                output_text = processor.decode(output[0][2:], skip_special_tokens=True)

                # Extract the model's answer
                assistant_answer = output_text.split("ASSISTANT:")[1].strip()

                # Update the answer in the JSON
                qa["A"] = assistant_answer

    return data

# Save the updated JSON file
def save_updated_json(json_file, updated_data, output_folder):
    output_json_path = os.path.join(output_folder, os.path.basename(json_file))
    with open(output_json_path, 'w') as f:
        json.dump(updated_data, f, indent=4)
    print(f"Processed and saved {os.path.basename(json_file)}")

# Process all JSON files in the folder
def process_all_json_files(json_folder, video_folder, output_folder):
    json_files = [f for f in os.listdir(json_folder) if f.endswith('.json')]
    # Wrap the json_files list with tqdm to display a progress bar
    for json_file in tqdm(json_files, desc="Processing JSON files", unit="file"):
        json_file_path = os.path.join(json_folder, json_file)
        json_name = os.path.splitext(json_file)[0]
        video_file_path = os.path.join(video_folder, f"{json_name}.mp4")
        
        if os.path.exists(video_file_path):
            # Process the JSON file and generate answers
            updated_data = process_json_file(json_file_path, video_file_path)
            
            # Save the updated JSON file
            save_updated_json(json_file_path, updated_data, output_folder)
        else:
            print(f"Video file for {json_name} not found!")

# Define command line arguments
def parse_args():
    parser = argparse.ArgumentParser(description="Process JSON files and videos.")
    parser.add_argument('json_folder', type=str, help="Path to the folder containing JSON files")
    parser.add_argument('video_folder', type=str, help="Path to the folder containing video files")
    parser.add_argument('output_folder', type=str, help="Folder where the updated JSON files will be saved")
    return parser.parse_args()

# Execute the main process
def main():
    # Parse command line arguments
    args = parse_args()
    json_folder = args.json_folder
    video_folder = args.video_folder
    output_folder = args.output_folder
    
    # Ensure the output folder exists
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Process all JSON files
    process_all_json_files(json_folder, video_folder, output_folder)

# Run the script
if __name__ == "__main__":
    main()