import json
import os
import sys
import asyncio
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
import edge_tts
import ffmpeg
from tqdm.asyncio import tqdm
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from typing import List

# ==================== CONFIGURATION ====================
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    print("WARNING: GEMINI_API_KEY not found in environment.")

VOICE = "en-GB-RyanNeural"
RATE = "+10%"
VOLUME = "+0%"
PITCH = "-10Hz"

INPUT_JSON = 'script.json'
IMAGE_FOLDER = 'images'
AUDIO_FOLDER = 'audios'
TEMP_VIDEO_FOLDER = 'temp_clips'

FPS = 24
MAX_WORKERS = os.cpu_count() or 4

os.makedirs(IMAGE_FOLDER, exist_ok=True)
os.makedirs(AUDIO_FOLDER, exist_ok=True)
os.makedirs(TEMP_VIDEO_FOLDER, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_image_path(scene_num):
    return os.path.join(IMAGE_FOLDER, f"{int(scene_num):03d}.png")

# ==================== JSON GENERATOR (GEMINI) ====================

class ScriptMetrics(BaseModel):
    total_word_count: int
    validation_status: str

class Character(BaseModel):
    Code_Name: str
    Prompt: str

class Scene(BaseModel):
    scene_id: int
    scene_word_count: int
    narration: str
    flow_image_prompt: str

class ScriptOutput(BaseModel):
    script_metrics: ScriptMetrics
    master_style_prompt: str
    characters: List[Character]
    scenes: List[Scene]


def generate_json(youtube_url: str) -> dict:
    print(f"\n--- STEP 0: Generating Script and Scenes for {youtube_url} ---")
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is required to generate script.")

    client = genai.Client(api_key=GEMINI_API_KEY)

    prompt = f"""Act as an elite YouTube Shorts strategist, visual director, and AI system architect.

Target Source Video URL: "{youtube_url}"
Target Platform: YouTube Shorts / Instagram Reels / TikTok
Target Duration: 50 to 60 seconds (130 to 150 words)

---

### INSTRUCTIONS

1. SCRIPT GENERATION & WORD COUNT VALIDATION:
   - Analyze the provided YouTube URL and extract its primary high-retention hook.
   - Generate a complete 130–150 word narration script (strictly enforced for 60-second pacing).
   - Hook Requirement: First 3 seconds MUST have an immediate visual/narrative pattern interrupt.
   - Pacing: ELI5 storytelling style, ultra-punchy short sentences, relentless retention loop without filler. No scene directions inside script text.
   - Calculate and report the total word count for the entire script.
   - Calculate and report the exact word count for each scene's narration excerpt.
   - VALIDATION CHECK: Perform a word count check on the generated script to strictly honor the 130–150 word requirement before outputting.

2. MASTER STYLE PROMPT:
   - Use this exact style string:
   "A 2D vector cartoon illustration. The art style is a simple, flat explainer video aesthetic similar to high-performing YouTube animation channels. Characters have minimalist designs: round heads, simple dot eyes, no noses, line mouths, solid geometric bodies, and thick black stick limbs without detailed hands. All elements use clean, uniform, thick black outlines. Lighting uses hard-edged cel shading with dramatic shadows. The color palette is muted and desaturated: earthy tones, grays, browns, and dull blues. Backgrounds use simplified perspective with strong composition. Clean vector graphics, no gradients, digital illustration."

3. CODE-NAMED CHARACTER SYSTEM:
   - Identify key recurring figures and assign descriptive code names (e.g., "Frustrated Retiree", "Tax Collector"). NEVER use real names.
   - Format each character prompt using this EXACT string:
     "A character sheet of [CODE NAME], front-facing pose, isolated on a white background, with bold comic-style text '[CODE NAME]' above the character."

4. COMPLETE SINGLE-PASS SCENE GENERATION (VERTICAL 9:16):
   - Generate ALL scenes for the entire script in a single, complete JSON payload. Do NOT pause or batch the output.
   - Cap the total scene count at maximum 8 scenes.
   - Structure `flow_image_prompt` for vertical 9:16 framing, 2D vector style, detailed environment, and character actions.

---

### OUTPUT FORMAT REQUIREMENTS

OUTPUT ONLY A VALID JSON FILE. Do NOT write any introductory text, markdown headers, explanations, or conversational text outside or inside the code blocks.
"""

    print("Requesting JSON from Gemini... This might take a minute.")
    response = client.models.generate_content(
        model='gemini-2.0-flash',
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ScriptOutput,
            temperature=0.7,
        ),
    )

    # Parse the response text as JSON
    try:
        script_data = json.loads(response.text)
        with open(INPUT_JSON, 'w') as f:
            json.dump(script_data, f, indent=2)
        print(f"✓ Script generated successfully and saved to {INPUT_JSON}")
        return script_data
    except Exception as e:
        print(f"❌ Failed to parse Gemini response as JSON: {e}")
        print("Raw response:")
        print(response.text)
        raise

# ==================== IMAGE GENERATOR (GEMINI/IMAGEN) ====================
import base64
import time

def save_image_from_bytes(image_bytes, filepath):
    with open(filepath, "wb") as f:
        f.write(image_bytes)

def generate_images():
    print(f"\n--- STEP 1: Generating Scene Images ---")
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is required to generate images.")

    client = genai.Client(api_key=GEMINI_API_KEY)

    if not os.path.exists(INPUT_JSON):
        raise FileNotFoundError(f"Missing {INPUT_JSON}. Please run the JSON generation step first.")

    with open(INPUT_JSON, 'r') as f:
        script_data = json.load(f)

    master_style_prompt = script_data.get('master_style_prompt', '')
    characters = script_data.get('characters', [])
    scenes = script_data.get('scenes', [])

    # Store reference images in memory to be passed as context
    # Gemini API can accept the images as `types.Part.from_bytes` in the prompt contents
    character_references = {}

    # Generate character reference images first
    print("\n[Phase 1] Generating Character Reference Images")
    for char in characters:
        name = char.get('Code_Name', 'Unknown')
        prompt = char.get('Prompt', '')

        full_prompt = f"{master_style_prompt}\n\n{prompt}"

        print(f"Generating reference image for: {name}...")

        try:
            # Using Imagen 3 for Image Generation via GenAI SDK (generate_content)
            result = client.models.generate_content(
                model='imagen-3.0-generate-001',
                contents=full_prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="image/png"
                )
            )

            if result.candidates and result.candidates[0].content.parts:
                for part in result.candidates[0].content.parts:
                    if part.inline_data:
                        # Save it for user reference as well
                        char_image_path = os.path.join(IMAGE_FOLDER, f"char_{name.replace(' ', '_')}.png")
                        save_image_from_bytes(part.inline_data.data, char_image_path)

                        # Store it in memory for passing to the model for scenes
                        character_references[name] = {
                            "bytes": part.inline_data.data,
                            "mime_type": "image/png"
                        }
                        print(f"✓ Created reference for {name}")
                        break # We only need the first one

        except Exception as e:
            print(f"❌ Failed to generate reference for {name}: {e}")
            print("Will proceed without reference image for this character.")

    # Generate scene images
    print("\n[Phase 2] Generating Scene Images (9:16 Vertical)")

    for scene in scenes:
        scene_id = scene.get('scene_id')
        narration = scene.get('narration', '')
        flow_prompt = scene.get('flow_image_prompt', '')

        full_scene_prompt = f"{master_style_prompt}\n\n{flow_prompt}"
        image_path = get_image_path(scene_id)

        print(f"Generating image for Scene {scene_id}...")

        retries = 3
        success = False

        for attempt in range(retries):
            try:
                # Prepare contents: If a character is mentioned in the prompt, pass their reference image
                # In order to use multimodal reference images, we need to use `generate_content` instead of `generate_images`.
                # First, check if any character name is in the prompt.

                parts = []
                for char_name, ref_data in character_references.items():
                    if char_name.lower() in flow_prompt.lower():
                        parts.append(types.Part.from_bytes(data=ref_data["bytes"], mime_type=ref_data["mime_type"]))
                        full_scene_prompt += f" \n(Use the attached image of {char_name} as a reference for their appearance.)"

                parts.append(full_scene_prompt)

                result = client.models.generate_content(
                    model='imagen-3.0-generate-001',
                    contents=parts,
                    config=types.GenerateContentConfig(
                        response_mime_type="image/png",
                        # We can't pass aspect_ratio easily in GenerateContentConfig, but imagen respects the prompt or default
                    )
                )

                # generate_content with imagen-3 returns inline_data or file_data as image
                if result.candidates and result.candidates[0].content.parts:
                    for part in result.candidates[0].content.parts:
                        if part.inline_data:
                            save_image_from_bytes(part.inline_data.data, image_path)
                            print(f"✓ Saved Scene {scene_id} image to {image_path}")
                            success = True
                            break

                if success:
                    break

            except Exception as e:
                print(f"⚠️ Attempt {attempt+1} failed for Scene {scene_id}: {e}")
                time.sleep(2) # Backoff

        if not success:
            print(f"❌ Failed to generate image for Scene {scene_id} after {retries} attempts.")
            raise RuntimeError(f"Could not generate image for scene {scene_id}")


# ==================== SUBTITLE (ASS) GENERATOR ====================
def format_ass_time(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    centisecs = int(round((seconds - int(seconds)) * 100))
    if centisecs == 100:
        secs += 1
        centisecs = 0
    return f"{hours}:{minutes:02d}:{secs:02d}.{centisecs:02d}"

def create_ass_subtitles(word_boundaries, ass_file_path, target_w, target_h, position="Center"):
    if not word_boundaries:
        return False

    font_size = int(target_h * 0.055) if target_w > target_h else int(target_w * 0.065)

    # Configure position margins and alignment
    # Alignment: 1=BottomLeft, 2=BottomCenter, 3=BottomRight, 4=MidLeft, 5=MidCenter, 6=MidRight, 7=TopLeft, 8=TopCenter, 9=TopRight
    if position == "Top":
        alignment = 8
        margin_v = int(target_h * 0.15)
    elif position == "Bottom":
        alignment = 2
        margin_v = int(target_h * 0.15)
    else: # Center
        alignment = 5
        margin_v = 0 # Ignored for MidCenter usually, but we keep it 0

    # User requested bold white font with yellow word-by-word highlight
    primary_color = "&H00FFFFFF" # White
    highlight_color = "&H0000FFFF" # Yellow (BGR in ASS: 00FFFF is actually Yellow)
    outline_color = "&H00000000" # Black
    back_color = "&H80000000" # Semi-transparent black shadow

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {target_w}
PlayResY: {target_h}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,{font_size},{primary_color},&H00000000,{outline_color},{back_color},-1,0,0,0,100,100,0,0,1,4,2,{alignment},20,20,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    chunk_size = 4  # Max 4 words on screen
    chunks = [word_boundaries[i:i + chunk_size] for i in range(0, len(word_boundaries), chunk_size)]

    for chunk in chunks:
        for i, current_word in enumerate(chunk):
            start_sec = current_word['start']

            if i + 1 < len(chunk):
                end_sec = chunk[i + 1]['start']
            else:
                end_sec = current_word['end']

            if end_sec <= start_sec:
                end_sec = start_sec + 0.12

            start_time = format_ass_time(start_sec)
            end_time = format_ass_time(end_sec)

            formatted_words = []
            for j, w in enumerate(chunk):
                w_text = w['text']
                if j == i:
                    formatted_words.append(f"{{\\c{highlight_color}}}{w_text}{{\\c{primary_color}}}")
                else:
                    formatted_words.append(w_text)

            line_text = " ".join(formatted_words)
            lines.append(f"Dialogue: 0,{start_time},{end_time},Default,,0,0,0,,{{\\c{primary_color}}}{line_text}")

    with open(ass_file_path, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(lines))

    return True

# ==================== VALIDATION FUNCTIONS ====================
def pre_validate_images(scenes):
    print("\n--- Stage 1: Pre-Validation Check ---")
    missing_images = []
    for scene in scenes:
        scene_num = scene.get('scene_id')
        image_path = get_image_path(scene_num)
        if not os.path.exists(image_path):
            missing_images.append(f"Scene {scene_num}: '{image_path}' missing")

    if missing_images:
        print("❌ Pre-validation failed! Missing image files:")
        for err in missing_images:
            print(f"  - {err}")
        return False

    print(f"✓ All {len(scenes)} scene images verified.\n")
    return True

def post_validate_outputs(scenes, expected_clips):
    print("\n--- Stage 2: Post-Validation Check ---")
    errors = []
    for scene in scenes:
        scene_num = scene.get('scene_id')
        audio_path = os.path.join(AUDIO_FOLDER, f"{scene_num}.mp3")
        clip_path = os.path.join(TEMP_VIDEO_FOLDER, f"{scene_num}.mp4")

        if not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
            errors.append(f"Audio for scene {scene_num} is missing or empty ({audio_path})")

        if not os.path.exists(clip_path) or os.path.getsize(clip_path) == 0:
            errors.append(f"Video clip for scene {scene_num} is missing or empty ({clip_path})")

    if len(expected_clips) != len(scenes):
        errors.append(f"Mismatch in total scenes ({len(scenes)}) vs completed clips ({len(expected_clips)})")

    if errors:
        print("❌ Post-validation failed! Found corrupted or missing files:")
        for err in errors:
            print(f"  - {err}")
        return False

    print(f"✓ Post-validation successful! All {len(scenes)} audio and video clips verified.\n")
    return True

# ==================== CLIP RENDERING ENGINES ====================
def create_padded_canvas(img_path, target_w, target_h):
    img = Image.open(img_path).convert('RGB')
    orig_w, orig_h = img.size

    aspect = orig_w / orig_h
    target_aspect = target_w / target_h

    if aspect > target_aspect:
        new_w = target_w
        new_h = int(target_w / aspect)
    else:
        new_h = target_h
        new_w = int(target_h * aspect)

    img_tensor = TF.to_tensor(img).to(DEVICE)
    img_resized = TF.resize(img_tensor, [new_h, new_w], antialias=True)

    canvas = torch.zeros((3, target_h, target_w), device=DEVICE)
    top_pad = (target_h - new_h) // 2
    left_pad = (target_w - new_w) // 2
    canvas[:, top_pad:top_pad+new_h, left_pad:left_pad+new_w] = img_resized

    return canvas

def generate_clip(payload):
    scene_number, audio_path, image_path, ass_path, output_clip_path, target_w, target_h, enable_animation = payload

    probe = ffmpeg.probe(audio_path)
    duration = float(probe['format']['duration'])

    codec = "h264_nvenc" if DEVICE.type == 'cuda' else "libx264"
    preset = "p1" if DEVICE.type == 'cuda' else "ultrafast"

    rel_ass_path = os.path.relpath(ass_path).replace('\\', '/')
    vf_arg = f"ass={rel_ass_path}" if os.path.exists(ass_path) else None

    # --- FAST STATIC PATH ---
    if not enable_animation:
        canvas_tensor = create_padded_canvas(image_path, target_w, target_h)
        temp_img_path = os.path.join(TEMP_VIDEO_FOLDER, f"padded_{scene_number}.png")
        padded_np = (canvas_tensor.permute(1, 2, 0) * 255).to(torch.uint8).cpu().numpy()
        Image.fromarray(padded_np).save(temp_img_path)

        cmd = [
            "ffmpeg", "-y",
            "-loop", "1",
            "-i", temp_img_path,
            "-i", audio_path,
        ]

        if vf_arg:
            cmd.extend(["-vf", vf_arg])

        cmd.extend([
            "-c:v", codec,
            "-preset", preset,
            "-c:a", "aac",
            "-pix_fmt", "yuv420p",
            "-shortest",
            output_clip_path
        ])

        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            print(f"❌ FFmpeg error on Scene {scene_number}:\n{res.stderr}")
            raise RuntimeError(f"FFmpeg failed for scene {scene_number}")

        if os.path.exists(temp_img_path):
            os.remove(temp_img_path)

        print(f"✓ [Clip {scene_number}] Rendered Static Video + Subtitles")
        return output_clip_path

    # --- ANIMATED PATH ---
    total_frames = int(duration * FPS)

    canvas = create_padded_canvas(image_path, target_w, target_h)

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{target_w}x{target_h}",
        "-pix_fmt", "rgb24",
        "-r", str(FPS),
        "-i", "-",
        "-i", audio_path,
    ]

    if vf_arg:
        cmd.extend(["-vf", vf_arg])

    cmd.extend([
        "-c:v", codec,
        "-preset", preset,
        "-c:a", "aac",
        "-pix_fmt", "yuv420p",
        "-shortest",
        output_clip_path
    ])

    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    zoom_factors = torch.linspace(1.0, 1.15, total_frames, device=DEVICE)

    for scale in zoom_factors:
        s = scale.item()
        crop_h = int(target_h / s)
        crop_w = int(target_w / s)
        top = (target_h - crop_h) // 2
        left = (target_w - crop_w) // 2

        cropped = TF.crop(canvas, top, left, crop_h, crop_w)
        resized_frame = TF.resize(cropped, [target_h, target_w], antialias=True)

        frame_bytes = (resized_frame.permute(1, 2, 0) * 255).to(torch.uint8).cpu().numpy().tobytes()
        process.stdin.write(frame_bytes)

    process.stdin.close()
    process.wait()

    if process.returncode != 0:
        raise RuntimeError(f"FFmpeg failed for scene {scene_number}")

    print(f"✓ [Clip {scene_number}] Rendered Animated Video + Subtitles")
    return output_clip_path

# ==================== TTS & AUDIO ENGINE ====================
async def generate_audio_and_subtitles(scene, target_w, target_h, subtitle_position):
    number = scene['scene_id']
    text = scene['narration']
    output_audio_path = os.path.join(AUDIO_FOLDER, f"{number}.mp3")
    ass_path = os.path.join(AUDIO_FOLDER, f"{number}.ass")

    communicate = edge_tts.Communicate(text, VOICE, rate=RATE, volume=VOLUME, pitch=PITCH)
    word_boundaries = []

    with open(output_audio_path, "wb") as file:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                file.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                start_sec = chunk["offset"] / 10_000_000.0
                dur_sec = chunk["duration"] / 10_000_000.0
                word_boundaries.append({
                    "text": chunk["text"],
                    "start": start_sec,
                    "end": start_sec + dur_sec
                })

    created = create_ass_subtitles(word_boundaries, ass_path, target_w, target_h, subtitle_position)
    if not created:
        print(f"⚠️ Warning: No word boundaries returned for Scene {number}")

    return number, output_audio_path, ass_path


# ==================== MAIN ORCHESTRATOR ====================
async def main_process():
    print("================ SETUP OPTIONS ================")
    youtube_url = input("Enter the YouTube Video URL: ").strip()
    if not youtube_url:
        print("❌ URL is required.")
        return

    print("\n1. Select Subtitle Position:")
    print("   [1] Top")
    print("   [2] Center")
    print("   [3] Bottom")
    sub_input = input("Enter choice (1, 2, or 3) [default 2]: ").strip()
    sub_position_map = {"1": "Top", "2": "Center", "3": "Bottom"}
    subtitle_position = sub_position_map.get(sub_input, "Center")

    print("\n2. Select Aspect Ratio:")
    print("   [1] 16:9 Landscape (1920x1080)")
    print("   [2] 9:16 Portrait / Shorts / Reels (1080x1920)")
    ar_input = input("Enter choice (1 or 2) [default 2]: ").strip()
    target_w, target_h = (1920, 1080) if ar_input == "1" else (1080, 1920)

    print("\n3. Select Motion / Animation:")
    print("   [1] Smooth Zoom (Ken Burns Effect)")
    print("   [2] Static Image (No Animation - Maximum Speed)")
    anim_input = input("Enter choice (1 or 2) [default 1]: ").strip()
    enable_animation = (anim_input != "2")

    # ---------------------------------------------------------
    # STEP 0: JSON Generation
    # ---------------------------------------------------------
    try:
        generate_json(youtube_url)
    except Exception as e:
        print(f"❌ JSON Generation failed: {e}")
        return

    # ---------------------------------------------------------
    # STEP 1: Image Generation
    # ---------------------------------------------------------
    try:
        generate_images()
    except Exception as e:
        print(f"❌ Image Generation failed: {e}")
        return

    # ---------------------------------------------------------
    # Load scenes for audio/video processing
    # ---------------------------------------------------------
    with open(INPUT_JSON, 'r') as f:
        script_data = json.load(f)
    scenes = script_data.get('scenes', [])

    # Pre-validation for Images
    if not pre_validate_images(scenes):
        return

    # ---------------------------------------------------------
    # STEP 2: TTS Audio & Subtitles
    # ---------------------------------------------------------
    print("\n--- STEP 2: Generating Audio & Subtitles ---")
    audio_tasks = [generate_audio_and_subtitles(scene, target_w, target_h, subtitle_position) for scene in scenes]
    audio_results_list = await tqdm.gather(*audio_tasks, desc="TTS & Subtitle Progress")

    audio_results = {res[0]: res[1] for res in audio_results_list}
    ass_results = {res[0]: res[2] for res in audio_results_list}

    total_duration = 0.0
    for a_path in audio_results.values():
        probe = ffmpeg.probe(a_path)
        total_duration += float(probe['format']['duration'])

    minutes = int(total_duration // 60)
    seconds = int(total_duration % 60)

    print("\n" + "="*50)
    print(f"📊 SUMMARY: Generated {len(scenes)} audio files & subtitle tracks.")
    print(f"⏱ Total Expected Video Duration: {minutes}m {seconds}s ({total_duration:.2f} seconds)")
    print("="*50)

    # Automatically proceed instead of asking for confirmation
    print("\nProceeding with video clip creation...")

    # Scaled worker allocation for active concurrent thread rendering
    if enable_animation:
        workers = min(4, MAX_WORKERS) if DEVICE.type == 'cuda' else min(2, MAX_WORKERS)
    else:
        workers = MAX_WORKERS

    print(f"\n⚡ Processing Hardware Engine: {DEVICE.type.upper()}")
    print(f"⚡ Parallel Rendering Worker Threads: {workers}")

    clip_tasks_payloads = []
    for scene in scenes:
        n = scene['scene_id']
        audio_path = audio_results[n]
        ass_path = ass_results[n]
        image_path = get_image_path(n)
        clip_path = os.path.join(TEMP_VIDEO_FOLDER, f"{n}.mp4")
        clip_tasks_payloads.append((n, audio_path, image_path, ass_path, clip_path, target_w, target_h, enable_animation))

    # ---------------------------------------------------------
    # STEP 3: Multi-Threaded Video Clip Creation
    # ---------------------------------------------------------
    print(f"\n--- STEP 3: Multi-Threaded Video Clip Creation ---")
    loop = asyncio.get_running_loop()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        async_futures = [
            loop.run_in_executor(executor, generate_clip, payload)
            for payload in clip_tasks_payloads
        ]
        clip_files = await tqdm.gather(*async_futures, desc="Multi-Thread Clips Progress")

    # Post-validation
    if not post_validate_outputs(scenes, clip_files):
        return

    # ---------------------------------------------------------
    # STEP 4: Final Video Concatenation
    # ---------------------------------------------------------
    print("\n--- STEP 4: Stitching Final Video ---")
    concat_file_path = 'concat_list.txt'
    with open(concat_file_path, 'w') as f:
        for clip in clip_files:
            f.write(f"file '{os.path.abspath(clip)}'\n")

    try:
        subprocess.run([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", concat_file_path, "-c", "copy", "final_video.mp4"
        ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print("\n🎉 Success: 'final_video.mp4' generated with parallel multi-threading and burned-in subtitles!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to stitch final video: {e.stderr.decode()}")


if __name__ == "__main__":
    try:
        asyncio.run(main_process())
    except KeyboardInterrupt:
        print("\nProcess interrupted by user.")
