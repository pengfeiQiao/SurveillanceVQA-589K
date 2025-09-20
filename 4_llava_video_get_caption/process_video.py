import os
import json
import torch
import copy
import gc
import warnings
from decord import VideoReader, cpu
import numpy as np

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

# Main function
def main():
    pretrained = "lmms-lab/LLaVA-Video-7B-Qwen2"
    model_name = "llava_qwen"
    device = "cuda"
    device_map = "auto"
    tokenizer, model, image_processor, max_length = load_pretrained_model(pretrained, None, model_name,
                                                                          torch_dtype="bfloat16", device_map=device_map)
    model.eval()

    # Input-output path
    folder_path = "../segmented_videos/UCF/video_cut"
    output_folder = "../output/UCF"
    error_log_file = os.path.join(output_folder, "error_log.txt")
    
    # Make sure the output folder exists
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    if not os.path.isdir(folder_path):
        print(f"The path {folder_path} is not a valid folder path.")
        return
    
    # List all the video files in the folder, including the videos in the subfolders
    video_files = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            # Exclude hidden files beginning with ".
            if file.startswith('.') or not file.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                continue
            video_files.append(os.path.join(root, file))
    
    total_videos = len(video_files)
    print(total_videos)
    print("\n")
    
    # Initialize the list of videos with storage errors
    error_videos = []
    
    print("Start processing the video" + "\n" + "\n" + "\n")
    
    # Traverse each video
    for idx, video_path in enumerate(video_files):
        video_name = os.path.basename(video_path)
        print(f"The {idx + 1} video is being processed. There are a total of {total_videos} videos. Video name: {video_name}")
        
        try:
            # Load video data
            max_frames_num = 32
            video, frame_time, video_time = load_video(video_path, max_frames_num, 1, force_sample=True)
            video = image_processor.preprocess(video, return_tensors="pt")["pixel_values"].cuda().bfloat16()
            video = [video]
            
            # Build a dialogue template
            conv_template = "qwen_1_5"
            time_instruciton = f"The video lasts for {video_time:.2f} seconds, and {len(video[0])} frames are uniformly sampled from it. These frames are located at {frame_time}.Please answer the following questions related to this video."
            question = DEFAULT_IMAGE_TOKEN + f"{time_instruciton}\nPlease describe this video in detail."
            conv = copy.deepcopy(conv_templates[conv_template])
            conv.append_message(conv.roles[0], question)
            conv.append_message(conv.roles[1], None)
            prompt_question = conv.get_prompt()
            input_ids = tokenizer_image_token(prompt_question, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(device)
            
            # Generate video descriptions using the model
            cont = model.generate(
                input_ids,
                images=video,
                modalities=["video"],
                do_sample=False,
                temperature=0,
                max_new_tokens=4096,
            )
            text_outputs = tokenizer.batch_decode(cont, skip_special_tokens=True)[0].strip()
            
            # Prepare the video data and save it as an independent JSON file
            video_data = {
                "video_name": video_name,
                "duration": video_time,
                "description": text_outputs
            }
            output_video_file = os.path.join(output_folder, f"{video_name}.json")
            with open(output_video_file, 'w', encoding='utf-8') as f:
                json.dump(video_data, f, ensure_ascii=False, indent=4)
            
            print(f"The processing of the video {video_name} has been completed and the result has been saved to {output_video_file}")
        
        except Exception as e:
            print(f"An error occurred when processing the video {video_name} : {e}")
            # Record the names of videos that cannot be processed and the error messages
            error_videos.append({"video_name": video_name, "error": str(e)})
            with open(error_log_file, 'a', encoding='utf-8') as f:
                f.write(f"Video {video_name} processing failed: {str(e)}\n")
        
        # After processing is completed, release the video memory
        torch.cuda.empty_cache()
        gc.collect()
    
    # Output all video information that cannot be processed
    if error_videos:
        print(f"The following video processing failed: {len(error_videos)} videos. Please check {error_log_file} to obtain detailed information.")
    else:
        print("All the videos were processed successfully.")
    
    print(f"All results have been saved to {output_folder}")

if __name__ == "__main__":
    main()