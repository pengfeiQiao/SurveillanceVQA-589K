import os
import json
import hashlib
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import numpy as np
from PIL import Image
from decord import VideoReader, cpu
import argparse
from peft import PeftModel  # ✅ Add PEFT support

torch.backends.cudnn.enabled = False

# === Set the model path ===
base_model_path = "Qwen/Qwen2.5-VL-3B-Instruct"
lora_weights_path = "../checkpoint-7366"  # ✅ Set your LoRA fine-tuning weight path

# === Step 1: Load the basic model ===
base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    base_model_path,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    device_map="auto"
)

# === Step 2: Inject LoRA weights ===
model = PeftModel.from_pretrained(base_model, lora_weights_path)

# === Step 3: Load Processor ===
processor = AutoProcessor.from_pretrained(base_model_path)

# === Video frame extraction function ===
def get_video_frames(video_path, num_frames=128, cache_dir='.cache'):
    os.makedirs(cache_dir, exist_ok=True)

    video_hash = hashlib.md5(video_path.encode('utf-8')).hexdigest()
    if video_path.startswith('http://') or video_path.startswith('https://'):
        video_file_path = os.path.join(cache_dir, f'{video_hash}.mp4')
        if not os.path.exists(video_file_path):
            download_video(video_path, video_file_path)
    else:
        video_file_path = video_path

    frames_cache_file = os.path.join(cache_dir, f'{video_hash}_{num_frames}_frames.npy')
    timestamps_cache_file = os.path.join(cache_dir, f'{video_hash}_{num_frames}_timestamps.npy')

    if os.path.exists(frames_cache_file) and os.path.exists(timestamps_cache_file):
        frames = np.load(frames_cache_file)
        timestamps = np.load(timestamps_cache_file)
        return video_file_path, frames, timestamps

    vr = VideoReader(video_file_path, ctx=cpu(0))
    total_frames = len(vr)

    indices = np.linspace(0, total_frames - 1, num=num_frames, dtype=int)
    frames = vr.get_batch(indices).asnumpy()
    timestamps = np.array([vr.get_frame_timestamp(idx) for idx in indices])

    np.save(frames_cache_file, frames)
    np.save(timestamps_cache_file, timestamps)

    return video_file_path, frames, timestamps


def inference(video_path, prompt, max_new_tokens=2048, total_pixels=20480 * 28 * 28, min_pixels=16 * 28 * 28):
    messages = [
        {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"video": video_path, "total_pixels": total_pixels, "min_pixels": min_pixels},
            ]
        },
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs, video_kwargs = process_vision_info([messages], return_video_kwargs=True)
    fps_inputs = video_kwargs['fps']
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, fps=fps_inputs, padding=True, return_tensors="pt")
    inputs = inputs.to('cuda')

    output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, output_ids)]
    output_text = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return output_text[0]

def process_json_and_videos(json_folder, video_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    
    json_files = [f for f in os.listdir(json_folder) if f.endswith('.json')]
    video_files = [f for f in os.listdir(video_folder) if f.endswith('.mp4') or f.endswith('.avi')]
    
    num_json_files = len(json_files)
    num_video_files = len(video_files)

    print(f"Total JSON files: {num_json_files}")
    print(f"Total video files: {num_video_files}")

    for idx, json_file in enumerate(json_files):
        output_json_path = os.path.join(output_folder, json_file)
        
        # Skip if the file already exists in the output folder
        if os.path.exists(output_json_path):
            print(f"pass {json_file} as it already exists in the output folder.")
            continue
        print(f"Processing file {idx + 1}/{num_json_files} - {json_file}")
        with open(os.path.join(json_folder, json_file), 'r') as f:
            data = json.load(f)
        
        for key, qa_pairs in data.items():
            for qa_pair in qa_pairs:
                question = qa_pair["Q"]
                video_name = json_file.replace('.json', '.mp4')  # Assuming the video name matches the json name
                if not os.path.exists(os.path.join(video_folder, video_name)):
                    video_name = json_file.replace('.json', '.avi')  # Try with avi extension if mp4 doesn't exist
                
                if os.path.exists(os.path.join(video_folder, video_name)):
                    video_path = os.path.join(video_folder, video_name)
                    print(f"Using video file: {video_path}")
                    
                    answer = inference(video_path, question)
                    qa_pair["A"] = answer
                else:
                    print(f"Warning: Video file for {json_file} not found!")

        # Save processed JSON to output folder
        output_json_path = os.path.join(output_folder, json_file)
        with open(output_json_path, 'w') as f:
            json.dump(data, f, indent=4)
        
        remaining_files = num_json_files - (idx + 1)
        print(f"Processed {idx + 1}/{num_json_files}. Remaining {remaining_files} files.")

    print("Processing complete.")

# Define command-line parameters
def parse_args():
    parser = argparse.ArgumentParser(description="Process JSON files and compare data.")
    parser.add_argument('json_folder', type=str, help="Path to json file folder")
    parser.add_argument('video_folder', type=str, help="Path to video file folder")
    parser.add_argument('output_folder', type=str, help="Output folder for results")
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    json_folder = args.json_folder  # Replace with the folder containing your JSON files
    video_folder = args.video_folder  # Replace with the folder containing your video files
    output_folder = args.output_folder  # Folder where the updated JSON files will be saved

    process_json_and_videos(json_folder, video_folder, output_folder)
