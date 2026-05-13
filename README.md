# LoRA Captioner: Flux Dataset Auto-Captioning

Automated caption generator for Flux LoRA training datasets.  
Uses **Claude Sonnet** (via Replicate) as the vision-language model to produce structured, length-varied captions per image sample.

Built as part of a LoRA training pipeline for a fictional pro tennis player identity model. Full write-up: [https://josedoesmagic.com/captioning-image-gen.html]

---

## What it does

For each image in your dataset folder, the script:

1. Picks a caption style — **short**, **balanced**, or **detailed** — using a guaranteed weighted distribution (30 / 40 / 30)
2. Sends the image + a structured prompt to Claude Sonnet via the Replicate API
3. Writes a matching `.txt` file alongside the image

The caption format follows this token schema:

```
[trigger word], [shot framing], [camera angle], [clothing], [expression], [lighting], [background]
```

Caption length diversity replicates the findings of an Adobe research paper showing that mixing "lazy" (short) and "rich" (detailed) captions during training reduces aesthetic and alignment trade-offs in the diffusion model.

---

## Repo structure

```
lora-captioner/
├── caption.py          # Main script
├── requirements.txt    # Python dependencies
├── README.md
└── dataset/            # Put your images here (not included)
    ├── image-01.jpg
    ├── image-02.jpg
    └── ...
```

---

## Setup

### 1. Clone or download this repo

```bash
git clone https://github.com/your-username/lora-captioner.git
cd lora-captioner
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # Mac/Linux/Git Bash
.venv\Scripts\activate           # Windows CMD
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Get a Replicate API token

- Sign up at [replicate.com](https://replicate.com)
- Go to **Account → API Tokens** and create one
- Cost for this script on 16 images: ~$0.05–0.10 total

### 5. Set your API token as an environment variable

```bash
# Mac/Linux/Git Bash
export REPLICATE_API_TOKEN=your_token_here

# Windows CMD
set REPLICATE_API_TOKEN=your_token_here
```

> Heads-up: Never hardcode your token in the script or commit it to Git.

### 6. Add your images

Place your dataset images inside the `dataset/` folder.  
Supported formats: `.jpg`, `.jpeg`, `.png`, `.webp`

Recommended dataset specs for portrait LoRA:
- 1024×1024px square crops
- Portrait / close-up shots only (no hands, no group shots)
- No blur, no watermarks
- 12–20 samples minimum

### 7. Set your trigger word

Open `caption.py` and update this line near the top:

```python
TRIGGER_WORD = "YourTriggerWord"
```

Choose something unique that won't appear in general text (e.g. `JoseStyle`, `MarcPhoto`, `AlexFace`).

---

## Run

```bash
python caption.py
```

The script will print the caption distribution and process each image:

```
Found 16 image(s) in: dataset
Model: anthropic/claude-sonnet-4-5
Trigger word: 'JoseStyle'
Caption distribution → short: 5 | balanced: 6 | detailed: 5
────────────────────────────────────────────────────────────
[1/16] image-01.jpg  →  [balanced]
   ✓ JoseStyle, chest-up shot, slight low angle, wearing mauve pink cotton t-shirt, neutral expression, soft overcast light, outdoor courtyard with louvered shutters
[2/16] image-02.jpg  →  [short]
   ✓ JoseStyle, chest-up, eye-level, pink t-shirt, neutral, indoor light, beige wall
...
✅ Done!
```

Each image gets a `.txt` file written next to it:

```
dataset/
├── image-01.jpg
├── image-01.txt   ← generated caption
├── image-02.jpg
├── image-02.txt
└── ...
```

Already-captioned images are skipped automatically on re-runs.

---

## Captioning strategy

The schema used for every caption:

| Token | Description | Example |
|---|---|---|
| Trigger word | Your LoRA identifier | `JoseStyle` |
| Shot framing | How much of the body is visible | `chest-up shot` |
| Camera angle | Camera position relative to subject | `slight low angle` |
| Clothing | Fabric, style, color — no brand names | `mauve pink cotton crew-neck t-shirt` |
| Expression | Facial expression and gaze direction | `neutral expression, direct eye contact` |
| Lighting | Quality and source of light | `soft overcast natural light` |
| Background | What's visible behind the subject | `outdoor courtyard with louvered shutters` |

**What NOT to caption:** face features, eye color, skin tone, hair color — these should be learned by the model as part of the trigger word identity, not treated as swappable parameters.

---

## Models tested

| Model | Result |
|---|---|
| **Claude Sonnet** (this script) | Accurate, well-structured, no hallucinations |
| **JoyCaption** (local) | Accurate, concise, purpose-built for LoRA captioning |
| **DeepSeek-VL2** (Replicate) | Hallucinated details not present in images — not recommended |

---

## Next steps after captioning

1. Upload `dataset/` folder (images + `.txt` files) to [Fal.ai](https://fal.ai)
2. Run Flux LoRA trainer with your trigger word and preferred hyperparameters
3. Use trigger word in Flux Krea / Kontext prompts at inference time
