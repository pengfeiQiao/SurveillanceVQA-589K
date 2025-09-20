import os
import json
import copy
from tqdm import tqdm
from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates

from decord import VideoReader, cpu
import torch
import numpy as np
import argparse

# Function to extract frames from video
def load_video(video_path, max_frames_num):
    if type(video_path) == str:
        vr = VideoReader(video_path, ctx=cpu(0))
    else:
        vr = VideoReader(video_path[0], ctx=cpu(0))
    total_frame_num = len(vr)
    uniform_sampled_frames = np.linspace(0, total_frame_num - 1, max_frames_num, dtype=int)
    frame_idx = uniform_sampled_frames.tolist()
    spare_frames = vr.get_batch(frame_idx).asnumpy()
    return spare_frames  # (frames, height, width, channels)

# Function to process JSON files
def process_json_file(json_file, video_file, image_processor, tokenizer, device, model):
    with open(json_file, 'r') as f:
        data = json.load(f)

    # Process each QA pair in the JSON file
    for key, qa_pairs in data.items():
        if isinstance(qa_pairs, list):  # Only process lists of QA pairs
            for qa in qa_pairs:
                question = qa["Q"]
                video_path = video_file

                # Load video frames
                video_frames = load_video(video_path, 32)
                image_tensors = []
                frames = image_processor.preprocess(video_frames, return_tensors="pt")["pixel_values"].half().cuda()
                image_tensors.append(frames)

                # Prepare conversation input
                conv_template = "qwen_1_5"
                conv = copy.deepcopy(conv_templates[conv_template])
                conv.append_message(conv.roles[0], f"{DEFAULT_IMAGE_TOKEN}\n{question}")
                conv.append_message(conv.roles[1], None)
                prompt_question = conv.get_prompt()

                input_ids = tokenizer_image_token(prompt_question, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(device)
                image_sizes = [frame.shape[:2] for frame in video_frames]  # Extract the image sizes for each frame

                # Generate response from the model
                cont = model.generate(
                    input_ids,
                    images=image_tensors,
                    image_sizes=image_sizes,
                    do_sample=False,
                    temperature=0,
                    max_new_tokens=4096,
                    modalities=["video"],
                )
                text_outputs = tokenizer.batch_decode(cont, skip_special_tokens=True)

                # Update the answer in the JSON
                qa["A"] = text_outputs[0]

    return data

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

    # Load the OneVision model
    print("==============")
    pretrained = "lmms-lab/llava-onevision-qwen2-0.5b-ov"
    model_name = "llava_qwen"
    device = "cuda"
    device_map = "auto"
    llava_model_args = {"multimodal": True}

    tokenizer, model, image_processor, max_length = load_pretrained_model(
        pretrained, None, model_name, device_map=device_map, attn_implementation="sdpa", **llava_model_args
    )

    model.eval()

    # Get the list of JSON and video files
    json_files = [f for f in os.listdir(json_folder) if f.endswith('.json')]
    video_files = [f for f in os.listdir(video_folder) if f.endswith(('.mp4', '.avi'))]

    # Check that we have corresponding video files for each JSON file
    json_file_names = [os.path.splitext(f)[0] for f in json_files]
    video_file_names = [os.path.splitext(f)[0] for f in video_files]

    # Make sure every JSON has a corresponding video
    missing_videos = [f for f in json_file_names if f not in video_file_names]
    if missing_videos:
        print(f"Warning: Missing video files for the following JSON files: {missing_videos}")

    # Check for output folder and create if necessary
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Iterate through JSON files and process them
    total_json_files = len(json_files)
    for i, json_file in enumerate(tqdm(json_files, desc="Processing JSON files")):
        json_file_path = os.path.join(json_folder, json_file)
        json_name = os.path.splitext(json_file)[0]

        # Check if corresponding video exists
        if json_name in video_file_names:
            video_file = os.path.join(video_folder, f"{json_name}.mp4")  # Assuming video file is in .mp4 format
            if not os.path.exists(video_file):
                video_file = os.path.join(video_folder, f"{json_name}.avi")  # Check for .avi format

            if os.path.exists(video_file):
                # Process JSON and video
                updated_data = process_json_file(json_file_path, video_file, image_processor, tokenizer, device, model)

                # Save the updated JSON to the output folder
                output_json_path = os.path.join(output_folder, json_file)
                with open(output_json_path, 'w') as f:
                    json.dump(updated_data, f, indent=4)

                print(f"Processed {i + 1}/{total_json_files} files, {total_json_files - (i + 1)} files remaining.")
            else:
                print(f"Video file for {json_name} not found!")
        else:
            print(f"No corresponding video for {json_file}.")

if __name__ == "__main__":
    main()