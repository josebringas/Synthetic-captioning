import os
import time
import random
import base64
import replicate
from pathlib import Path

# ================= CONFIGURATION =================
# Set your Replicate API token as an environment variable before running:
#   export REPLICATE_API_TOKEN=your_token_here   (Mac/Linux/Git Bash)
#   set REPLICATE_API_TOKEN=your_token_here      (Windows CMD)
REPLICATE_API_TOKEN = os.environ.get("REPLICATE_API_TOKEN")
if not REPLICATE_API_TOKEN:
    raise EnvironmentError("REPLICATE_API_TOKEN environment variable is not set.")
os.environ["REPLICATE_API_TOKEN"] = REPLICATE_API_TOKEN

# Model: Claude Sonnet via Replicate
MODEL_ID = "anthropic/claude-sonnet-4-5"

# Your LoRA trigger word — change this to match your own
TRIGGER_WORD = "JoseStyle"

# ================= CAPTION PROMPT TYPES =================
# Three caption lengths with weighted distribution: 30% short / 40% balanced / 30% detailed
# This diversity helps the LoRA generalize better across different prompt styles at inference time.

PROMPT_TYPES = {
    "short": {
        "weight": 30,
        "prompt": f"""You are a captioning system for Flux LoRA training. Strictly follow these rules:
- Always start with the trigger word: "{TRIGGER_WORD}"
- Then write a comma-separated list: [shot framing], [camera angle], [clothing], [expression], [lighting], [background]
- Use very short phrases: 2-3 words per item
- Keep total caption under 12 words
- Output only the caption, nothing else
- Never describe the subject's face, eyes, skin tone, or facial features

Example: "{TRIGGER_WORD}, medium close-up, eye-level, casual shirt, neutral smile, natural light, blurred park"
Now generate for this image.""",
        "max_tokens": 80,
        "temperature": 0.3,
    },
    "balanced": {
        "weight": 40,
        "prompt": f"""You are a captioning system for Flux LoRA training. Strictly follow these rules:
- Always start with the trigger word: "{TRIGGER_WORD}"
- Then write a comma-separated list: [shot framing], [camera angle], [clothing], [expression], [lighting], [background]
- Each item should be a short phrase of 4-6 words
- Keep total caption between 12 and 20 words
- Output only the caption, nothing else
- Never describe the subject's face, eyes, skin tone, or facial features

Example: "{TRIGGER_WORD}, medium shot waist-up, eye-level angle, blue patterned polo shirt, relaxed neutral expression, soft window light, living room with wooden cabinet"
Now generate for this image.""",
        "max_tokens": 120,
        "temperature": 0.4,
    },
    "detailed": {
        "weight": 30,
        "prompt": f"""You are a captioning system for Flux LoRA training. Strictly follow these rules:
- Always start with the trigger word: "{TRIGGER_WORD}"
- Then write a comma-separated list: [shot framing], [camera angle], [clothing], [expression], [lighting], [background]
- Each item should be a richer description of 7-10 words
- Keep total caption between 20 and 35 words
- You may add one extra detail (e.g., fabric texture, specific furniture) but never mention brands, logos, or text visible on clothing
- Output only the caption, nothing else
- Never describe the subject's face, eyes, skin tone, or facial features

Example: "{TRIGGER_WORD}, chest-up shot from slightly low angle, wearing teal blue polo shirt with white geometric pattern, neutral expression with direct eye contact, bright indoor natural light from a window, open living room with staircase and framed paintings"
Now generate for this image.""",
        "max_tokens": 180,
        "temperature": 0.5,
    }
}

# ================= HELPERS =================

def build_guaranteed_distribution(total: int) -> list:
    """Assign caption types with guaranteed distribution, not random chance."""
    type_list = []
    for t, cfg in PROMPT_TYPES.items():
        count = round(total * cfg["weight"] / 100)
        type_list.extend([t] * count)
    while len(type_list) < total:
        type_list.append("balanced")
    type_list = type_list[:total]
    random.shuffle(type_list)
    return type_list


def image_to_base64(image_path: Path) -> tuple[str, str]:
    """Read image and return (base64_string, mime_type)."""
    suffix = image_path.suffix.lower().lstrip(".")
    mime_map = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}
    mime = mime_map.get(suffix, "image/jpeg")
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return b64, mime


def clean_caption(text: str) -> str:
    """Strip surrounding quotes if the model wrapped output in them."""
    text = text.strip()
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1].strip()
    return text


def generate_caption(image_path: Path, prompt_config: dict) -> str | None:
    try:
        b64, mime = image_to_base64(image_path)
        output = replicate.run(
            MODEL_ID,
            input={
                "prompt": prompt_config["prompt"],
                "image": f"data:{mime};base64,{b64}",
                "max_tokens": prompt_config["max_tokens"],
                "temperature": prompt_config["temperature"],
            },
            timeout=120
        )
        full_output = "".join(output).strip()
        return clean_caption(full_output)
    except Exception as e:
        print(f"      ✗ API error: {e}")
        return None


# ================= MAIN =================

if __name__ == "__main__":
    IMAGE_FOLDER = Path("./dataset")

    image_files = sorted([
        f for f in IMAGE_FOLDER.iterdir()
        if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    ])

    if not image_files:
        print(f"No images found in {IMAGE_FOLDER}. Check the folder path.")
        exit(1)

    total = len(image_files)
    type_list = build_guaranteed_distribution(total)

    print(f"Found {total} image(s) in: {IMAGE_FOLDER}")
    print(f"Model: {MODEL_ID}")
    print(f"Trigger word: '{TRIGGER_WORD}'")
    print(f"Caption distribution → short: {type_list.count('short')} | balanced: {type_list.count('balanced')} | detailed: {type_list.count('detailed')}")
    print("─" * 60)

    for idx, (img_path, chosen_type) in enumerate(zip(image_files, type_list), start=1):
        txt_path = img_path.with_suffix(".txt")

        if txt_path.exists():
            print(f"[{idx}/{total}] SKIP (already captioned): {img_path.name}")
            continue

        print(f"[{idx}/{total}] {img_path.name}  →  [{chosen_type}]")
        caption = generate_caption(img_path, PROMPT_TYPES[chosen_type])

        if caption:
            txt_path.write_text(caption, encoding="utf-8")
            print(f"   ✓ {caption}")
        else:
            print(f"   ✗ Failed — skipping")

        if idx < total:
            delay = random.uniform(6, 12)
            print(f"   Waiting {delay:.1f}s...")
            time.sleep(delay)

    print("\n✅ Done!")
