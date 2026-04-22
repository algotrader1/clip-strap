# Clip-Strap

AI-driven video scene-swapper. Takes a video (YouTube or local), extracts keyframes, analyzes them, then regenerates each scene in a new visual universe with consistent characters — using Gemini Nano Banana Pro for images and Veo 3.1 for video.

Two ways to drive it: an interactive CLI (`clip-strap.mjs`) and a web UI served by `server.mjs` at `http://localhost:3456`.

## Stack

- Node.js + Express (backend on port 3456)
- React 18 via CDN + Babel standalone (no build step — `public/index.html` is a single file)
- Google GenAI SDK — Gemini 2.5 Flash (analysis), Gemini 3.1 Flash Image Preview (Nano Banana 2), Veo 3.1 (video)
- Anthropic SDK — Claude Sonnet (character detection, prompt refinement)
- ElevenLabs — voice generation for modified dialogue
- OpenAI Whisper — audio transcription

## Setup

```bash
npm install
cp .env.example .env
# Fill in GEMINI_API_KEY, ANTHROPIC_API_KEY, and optionally ELEVENLABS_API_KEY / OPENAI_API_KEY
./run.sh            # CLI mode
# OR
node server.mjs     # Web UI at http://localhost:3456
```

## The four pipelines

### 1. Visual Bible — define the target universe

Scan `bible/decors/` (environments) and `bible/moodboard/` (textures, palettes). Gemini analyzes the references and emits a **7-block cinematographic JSON** following the [image-prompt-cinematic](https://github.com/algotrader1/clip-strap#skills) methodology:

```
medium · subject_template · camera {focal, angle, distance}
lighting {source, direction, quality, temperature}
environment · texture {primary, secondary}
composition {placement, leading_lines, foreground, negative_space}
style_reference · atmosphere · color_palette · negative_prompt
```

Optionally refined by Claude, then validated with a test image generation.

### 2. Characters — build the cast with prompt_anchors

Three sources:
- **Auto-detect** — Claude scans keyframes and proposes character sheets
- **Import from library** — preloaded templates (e.g. the 5 Guignols de Miami)
- **Manual** — add via the UI

Each character sheet has `physique[]`, `outfit`, `prompt_anchor` (ready-to-inject sentence, 15-30 words), and `reference_images[]`.

### 3. Vision2JSON — analyze each keyframe

For every selected keyframe, Gemini runs the VisionStruct protocol: a hyper-granular JSON capture of scene, objects, lighting, composition, OCR, and semantic relationships. Stored on each `scene.vision_json`.

### 4. Generation — compose & call Nano Banana

`buildCinematicPrompt(bible, characters, sceneContext)` composes the final Nano Banana-digestible prompt:

1. Assembles the 7 blocks in canonical order (`[MEDIUM] ... [SUBJECT] ... [CAMERA] ...`)
2. Injects each character's `prompt_anchor` into the SUBJECT block
3. Applies safety rephrases for known filter-triggering names
4. Appends the negative prompt baseline and `Aspect ratio: 9:16 | Style: photographic | NOT illustration`

Gemini Nano Banana is called with:
- Moodboard/decor images (style anchor)
- Character reference images (identity anchor)
- The composed prompt text

## Skills

Two Claude Code skills are designed to be used with this project — they encode the prompt methodology and a reference creative project:

- `image-prompt-cinematic` — 7-block prompt writing methodology, filter-avoidance strategies, negative prompt baseline
- `guignols-de-miami` — canonical character bible (5 recurring characters, outfits, prompt anchors)

Install them into `~/.claude/skills/` to have Claude Code auto-load them in future conversations.

## Project structure

```
bible/              Reference images (decors/, moodboard/) — gitignored
references/         Character reference images — gitignored
downloads/          YouTube downloads — gitignored
frames/             Extracted keyframes — gitignored
edited/             Regenerated frames — gitignored
videos/             Veo 3.1 output videos — gitignored
output/             Final assembled video — gitignored

clip-strap.mjs      Interactive CLI
server.mjs          Express backend + API
public/index.html   Single-file React UI
project.json        Runtime state — gitignored (per-user)
```

## License

MIT
