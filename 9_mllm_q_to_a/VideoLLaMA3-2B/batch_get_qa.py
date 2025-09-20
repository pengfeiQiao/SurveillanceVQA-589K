import os
import json
import torch
from transformers import AutoModelForCausalLM, AutoProcessor
import argparse

# Define command line arguments
def parse_args():
    parser = argparse.ArgumentParser(description="Process JSON files and compare data.")
    parser.add_argument('json_folder', type=str, help="Path to json file folder")
    parser.add_argument('video_folder', type=str, help="Path to video file folder")
    parser.add_argument('output_folder', type=str, help="Output folder for results")
    return parser.parse_args()


def main():

    # Define folders
    args = parse_args()
    json_folder = args.json_folder  # Replace with the folder containing your JSON files
    video_folder = args.video_folder  # Replace with the folder containing your video files
    output_folder = args.output_folder  # Folder where the updated JSON files will be saved
    
    # Set device and model path
    device = "cuda:0"
    model_path = "DAMO-NLP-SG/VideoLLaMA3-2B"

    # Load model and processor
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        device_map={"": device},
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    # Ensure the output folder exists
    os.makedirs(output_folder, exist_ok=True)

    # Get all JSON files
    json_files = [f for f in os.listdir(json_folder) if f.endswith('.json')]
    total_files = len(json_files)

    # Get all video files (avi and mp4 formats)
    video_files_avi = [f for f in os.listdir(video_folder) if f.endswith('.avi')]
    video_files_mp4 = [f for f in os.listdir(video_folder) if f.endswith('.mp4')]
    total_video_files = len(video_files_avi) + len(video_files_mp4)

    # Output total number of files
    print(f"There are {total_files} JSON files in total")
    print(f"There are {total_video_files} video files in total (AVI: {len(video_files_avi)}, MP4: {len(video_files_mp4)})")

    # Iterate through all JSON files
    for idx, json_file in enumerate(json_files):

        # Check if the file already exists in the output_folder
        output_file_path = os.path.join(output_folder, json_file)
        if os.path.exists(output_file_path):
            print(f"The file {json_file} already exists in the output folder, skipping processing...")
            continue  # If the file already exists, skip processing
            
        # Output progress
        print(f"Processing file {idx + 1}, {total_files - idx - 1} files remaining")
        print(f"Current JSON file being processed: {json_file}")  # Output the current JSON file being processed
        
        # Read JSON file
        with open(os.path.join(json_folder, json_file), 'r') as f:
            data = json.load(f)
        
        # Iterate through each key and Q&A pair
        for key, qa_pairs in data.items():
            for qa_idx, qa_pair in enumerate(qa_pairs, 1):
                print(f"Processing Q&A pair {qa_idx} for key: {key}")  # Output the index of the current Q&A pair being processed
                question = qa_pair["Q"]
                # Assume the video file name is the same as the JSON file name, without the extension
                video_filename_without_extension = json_file.replace('.json', '')
                
                # Try to find the .avi or .mp4 video file
                video_path_avi = os.path.join(video_folder, video_filename_without_extension + '.avi')
                video_path_mp4 = os.path.join(video_folder, video_filename_without_extension + '.mp4')

                # Determine the existing video file path
                if os.path.exists(video_path_avi):
                    video_path = video_path_avi
                elif os.path.exists(video_path_mp4):
                    video_path = video_path_mp4
                else:
                    print(f"Video file not found: {video_filename_without_extension}")
                    continue  # If the video file is not found, skip the current Q&A pair

                print(f"The corresponding video file is: {video_path_mp4}")

                # Prepare input data
                conversation = [
                    {"role": "user", "content": [{"type": "video", "video": {"video_path": video_path, "fps": 1, "max_frames": 512}}]},
                    {"role": "user", "content": [{"type": "text", "text": question}]}
                ]
                
                # Process input
                inputs = processor(conversation=conversation, add_system_prompt=True, add_generation_prompt=True, return_tensors="pt")
                inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
                if "pixel_values" in inputs:
                    inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
                
                # Get model output
                output_ids = model.generate(**inputs, max_new_tokens=1024)
                response = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
                
                # Update the answer in the Q&A pair
                qa_pair["A"] = response

        # Write the processed data to a new file
        output_file_path = os.path.join(output_folder, json_file)
        with open(output_file_path, 'w') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
        
if __name__ == "__main__":
    main()

    print("Processing completed!")