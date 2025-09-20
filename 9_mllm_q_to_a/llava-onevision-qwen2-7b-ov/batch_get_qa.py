import os
import json
import torch
import copy
import gc
import warnings
from decord import VideoReader, cpu
import numpy as np
import subprocess
import argparse

# Import custom modules
from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN, IGNORE_INDEX
from llava.conversation import conv_templates, SeparatorStyle
from PIL import Image

warnings.filterwarnings("ignore")

# Load video function
def load_video(video_path, max_frames_num, fps=1, force_sample=False):
    if max_frames_num == 0:
        return np.zeros((1, 336, 336, 3))

    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    total_frame_num = len(vr)
    video_time = total_frame_num / vr.get_avg_fps()
    fps = round(vr.get_avg_fps() / fps)
    frame_idx = [i for i in range(0, len(vr), fps)]
    frame_time = [i / fps for i in frame_idx]
    if len(frame_idx) > max_frames_num or force_sample:
        sample_fps = max_frames_num
        uniform_sampled_frames = np.linspace(0, total_frame_num - 1, sample_fps, dtype=int)
        frame_idx = uniform_sampled_frames.tolist()
        frame_time = [i / vr.get_avg_fps() for i in frame_idx]
    frame_time = ",".join([f"{i:.2f}s" for i in frame_time])
    spare_frames = vr.get_batch(frame_idx).asnumpy()
    return spare_frames, frame_time, video_time

# Define command line arguments
def parse_args():
    parser = argparse.ArgumentParser(description="Process JSON files and compare data.")
    parser.add_argument('json_folder', type=str, help="Path to json file folder")
    parser.add_argument('video_folder', type=str, help="Path to video file folder")
    parser.add_argument('output_folder', type=str, help="Output folder for results")
    return parser.parse_args()

def main():
    pretrained = "lmms-lab/llava-onevision-qwen2-7b-ov"
    model_name = "llava_qwen"
    device = "cuda"
    device_map = "auto"
    tokenizer, model, image_processor, max_length = load_pretrained_model(pretrained, None, model_name,
                                                                          torch_dtype="bfloat16", device_map=device_map)
    model.eval()

    # Define folders
    args = parse_args()
    qa_folder_path = args.json_folder  # Replace with the folder containing your JSON files
    video_folder_path = args.video_folder  # Replace with the folder containing your video files
    output_folder = args.output_folder  # Folder where the updated JSON files will be saved
    error_log_file = os.path.join(output_folder, "error_log.txt")
    
    # Ensure the output folder exists
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # Ensure the QA folder exists
    if not os.path.isdir(qa_folder_path):
        print(f"The path {qa_folder_path} is not a valid folder path.")
        return
    
    # List all JSON files in the folder
    qa_files = []
    for root, dirs, files in os.walk(qa_folder_path):
        # Exclude hidden folders
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        for file in files:
            if file.endswith('.json') and not file.startswith('.'):
                qa_files.append(os.path.join(root, file))
    
    total_qa_files = len(qa_files)
    print(f"Found {total_qa_files} QA files.\n")
    
    # Initialize a list to store errors
    error_qa_files = []
    
    print("Starting to process QA files" + "\n" + "\n" + "\n")
    
    # Iterate through each QA file
    for idx, qa_file_path in enumerate(qa_files):
        qa_file_name = os.path.basename(qa_file_path)

        output_qa_file = os.path.join(output_folder, qa_file_name)
    
        # If the output file already exists, skip processing this file
        if os.path.exists(output_qa_file):
            print(f"File {qa_file_name} already exists, skipping processing.\n")
            continue  # Skip processing the current file
            
        print(f"Processing QA file {idx + 1} of {total_qa_files}, file name: {qa_file_name}")
        
        try:
            # Read the content of the JSON file
            with open(qa_file_path, 'r', encoding='utf-8') as f:
                qa_data = json.load(f)
            
            # Flag to indicate whether all questions have been successfully processed
            all_answers_generated = True
            
            # Iterate through each key in the JSON file (each key's value is a list of QA pairs)
            for key, qa_list in qa_data.items():
                if isinstance(qa_list, list):  # Ensure the value is a list
                    for qa in qa_list:
                        question = qa.get("Q", "")
                        answer = qa.get("A", "")
                        
                        # Get the path to the corresponding video file for the current QA pair
                        video_name = qa_file_name.replace('.json', '')  # Assume the video has the same name as the QA file
                        video_path_mp4 = os.path.join(video_folder_path, video_name + '.mp4')  # .mp4 extension
                        video_path_avi = os.path.join(video_folder_path, video_name + '.avi')  # .avi extension
                        
                        # Check if the video file exists
                        video_path = None
                        if os.path.exists(video_path_mp4):
                            video_path = video_path_mp4
                        elif os.path.exists(video_path_avi):
                            video_path = video_path_avi
                        
                        if video_path:
                            # Load video data
                            max_frames_num = 32
                            video, frame_time, video_time = load_video(video_path, max_frames_num, 1, force_sample=True)
                            video = image_processor.preprocess(video, return_tensors="pt")["pixel_values"].cuda().bfloat16()
                            video = [video]
                            
                            # Build conversation template
                            conv_template = "qwen_1_5"
                            time_instruction = f"The video lasts for {video_time:.2f} seconds, and {len(video[0])} frames are uniformly sampled from it. These frames are located at {frame_time}. Please answer the following questions related to this video."
                            question_prompt = DEFAULT_IMAGE_TOKEN + f"{time_instruction}\n{question}"
                            conv = copy.deepcopy(conv_templates[conv_template])
                            conv.append_message(conv.roles[0], question_prompt)
                            conv.append_message(conv.roles[1], None)
                            prompt_question = conv.get_prompt()
                            input_ids = tokenizer_image_token(prompt_question, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(device)
                            
                            # Use the model to generate video descriptions
                            cont = model.generate(
                                input_ids,
                                images=video,
                                modalities=["video"],
                                do_sample=False,
                                temperature=0,
                                max_new_tokens=4096,
                            )
                            generated_answer = tokenizer.batch_decode(cont, skip_special_tokens=True)[0].strip()
                        
                            # If the answer is empty or generation fails
                            if not generated_answer:
                                all_answers_generated = False
                                print(f"Failed to generate an answer for question {question}, skipping this QA file.")
                                break
                            
                            # Update the answer
                            qa["A"] = generated_answer

                            # After processing, release GPU memory
                            del video, input_ids, cont
                            torch.cuda.empty_cache()
                            gc.collect()
        
                        else:
                            print(f"The video file {video_name}.mp4 or {video_name}.avi does not exist, skipping this QA pair.")
                            all_answers_generated = False
                            break

                # If there is an issue with any question in the current file, skip the entire file
                if not all_answers_generated:
                    break
            
            # Save the file only if all questions have generated valid answers
            if all_answers_generated:
                output_qa_file = os.path.join(output_folder, f"{qa_file_name}")
                with open(output_qa_file, 'w', encoding='utf-8') as f:
                    json.dump(qa_data, f, ensure_ascii=False, indent=4)
                print(f"QA file {qa_file_name} has been processed and the results have been saved to {output_qa_file}\n")
            else:
                print(f"There were issues generating answers for QA file {qa_file_name}, no result file was generated.\n")
        
        except Exception as e:
            print(f"An error occurred while processing QA file {qa_file_name}: {e}")
            error_qa_files.append({"qa_file_name": qa_file_name, "error": str(e)})
            with open(error_log_file, 'a', encoding='utf-8') as f:
                f.write(f"QA file {qa_file_name} failed to process: {str(e)}\n")
        
        # After processing, release GPU memory
        torch.cuda.empty_cache()
        gc.collect()
    
    # Output information about all files that could not be processed
    if error_qa_files:
        print(f"The following QA files failed to process: {len(error_qa_files)} files. Please check {error_log_file} for details.")
    else:
        print("All QA files have been processed successfully.")
    
    print(f"All results have been saved to {output_folder}")


if __name__ == "__main__":
    main()