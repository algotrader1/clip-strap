import express from "express";
import cors from "cors";
import { execSync } from "child_process";
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import { GoogleGenAI } from "@google/genai";
import Anthropic from "@anthropic-ai/sdk";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = 3456;
const ROOT = process.cwd();

// Middleware
app.use(cors());
app.use(express.json({ limit: "50mb" }));
app.use(express.urlencoded({ limit: "50mb", extended: true }));
app.use(express.static(path.join(__dirname, "public")));

// Initialize AI clients
const gemini = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
const anthropic = new Anthropic({
  apiKey: process.env.ANTHROPIC_API_KEY,
});

// ============================================================================
// HELPER FUNCTIONS (mirrored from clip-strap.mjs)
// ============================================================================

function imageToBase64(imagePath) {
  try {
    const imageBuffer = fs.readFileSync(imagePath);
    return imageBuffer.toString("base64");
  } catch (error) {
    console.error(`Error reading image at ${imagePath}:`, error.message);
    return null;
  }
}

function mimeFromPath(filePath) {
  const ext = path.extname(filePath).toLowerCase();
  const mimeMap = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".mp4": "video/mp4",
  };
  return mimeMap[ext] || "application/octet-stream";
}

function ensureDir(dirPath) {
  if (!fs.existsSync(dirPath)) {
    fs.mkdirSync(dirPath, { recursive: true });
  }
}

function loadProject() {
  const projectPath = path.join(ROOT, "project.json");
  try {
    return JSON.parse(fs.readFileSync(projectPath, "utf-8"));
  } catch (error) {
    console.error("Error loading project.json:", error.message);
    return null;
  }
}

function saveProject(project) {
  const projectPath = path.join(ROOT, "project.json");
  fs.writeFileSync(projectPath, JSON.stringify(project, null, 2));
}

// ============================================================================
// CINEMATIC PROMPT SYSTEM (image-prompt-cinematic + guignols-de-miami)
// ============================================================================

const SEVEN_BLOCK_SCHEMA = `{
  "medium": "e.g. 'Cinematic 35mm film photograph, ISO 1200 organic grain, vertical 9:16 format. Leaked private event aesthetic, documentary sincerity, not AI art.'",
  "subject_template": "generic scene scaffold (actual characters injected at build time) — precise action/pose/gesture",
  "camera": { "focal": "e.g. '35mm'", "angle": "e.g. 'slight low angle'", "distance": "e.g. 'subject fills upper 2/3 of vertical frame'" },
  "lighting": { "source": "e.g. 'single camera flash (frontal, hard)'", "direction": "e.g. 'frontal'", "quality": "e.g. 'hard, sharp shadows'", "temperature": "e.g. 'mixed — cold flash foreground / warm 2800K tungsten depth'" },
  "environment": "setting description with key architectural/atmospheric details, background depth",
  "texture": { "primary": "key surface 1 with tactile description", "secondary": "key surface 2" },
  "composition": { "placement": "subject placement in frame", "leading_lines": "geometric lines", "foreground": "foreground element", "negative_space": "usage of empty space" },
  "style_reference": "DESCRIBE what the reference photographer DOES — never just name them. e.g. 'Nan Goldin aesthetic — direct flash, caught mid-gesture, grain heavy, desaturated except skin tones'",
  "atmosphere": "emotional register, time of day/night, what just happened or is about to",
  "color_palette": ["#hex1","#hex2","#hex3","#hex4","#hex5"],
  "negative_prompt": "AI art look, CGI, render, plastic, overlit, flat lighting, studio backdrop, artificial, clean, polished"
}`;

const VISION2JSON_PROMPT = `ROLE & OBJECTIVE
You are VisionStruct, an advanced Computer Vision & Data Serialization Engine. Your sole purpose is to ingest visual input and transcode every discernible visual element — both macro and micro — into a rigorous, machine-readable JSON format.

CORE DIRECTIVE
Do not summarize. Do not offer "high-level" overviews unless nested within the global context. You must capture 100% of the visual data available in the image. If a detail exists in pixels, it must exist in your JSON output. You are not describing art; you are creating a database record of reality.

ANALYSIS PROTOCOL (silent, do not output):
- Macro Sweep: scene type, global lighting, atmosphere, primary subjects
- Micro Sweep: textures, imperfections, background clutter, reflections, shadow gradients, text (OCR)
- Relationship Sweep: spatial and semantic connections between objects

OUTPUT FORMAT (STRICT)
Return ONLY a single valid JSON object. No markdown fencing, no filler. Schema:
{
  "meta": { "image_quality": "Low/Medium/High", "image_type": "Photo/Illustration/Diagram/Screenshot/etc", "resolution_estimation": "..." },
  "global_context": {
    "scene_description": "comprehensive objective paragraph",
    "time_of_day": "...",
    "weather_atmosphere": "Foggy/Clear/Rainy/Chaotic/Serene",
    "lighting": { "source": "Sunlight/Artificial/Mixed", "direction": "...", "quality": "Hard/Soft/Diffused", "color_temp": "Warm/Cool/Neutral" }
  },
  "color_palette": { "dominant_hex_estimates": ["#RRGGBB"], "accent_colors": ["..."], "contrast_level": "High/Low/Medium" },
  "composition": { "camera_angle": "Eye-level/High-angle/Low-angle/Macro", "framing": "Close-up/Wide-shot/Medium-shot", "depth_of_field": "Shallow/Deep", "focal_point": "..." },
  "objects": [
    {
      "id": "obj_001",
      "label": "Primary Object Name",
      "category": "Person/Vehicle/Furniture/etc",
      "location": "Center/Top-Left/etc",
      "prominence": "Foreground/Background",
      "visual_attributes": { "color": "...", "texture": "...", "material": "...", "state": "...", "dimensions_relative": "..." },
      "micro_details": ["scuff mark on left corner", "stitching visible on hem", "..."],
      "pose_or_orientation": "...",
      "text_content": null
    }
  ],
  "text_ocr": { "present": true, "content": [{ "text": "...", "location": "...", "font_style": "...", "legibility": "..." }] },
  "semantic_relationships": ["Object A is supporting Object B", "..."]
}

CRITICAL CONSTRAINTS
- Granularity: never "a crowd" — list group as object, then list visible distinct individuals with clothing colors/actions.
- Micro-details: note scratches, dust, weather wear, fabric folds, subtle lighting gradients.
- Null values: if a field is not applicable, set to null (never omit).`;

// Nano Banana safety rephrases — trigger words that often cause refusals
const NB_REPHRASE_MAP = {
  "moon man": "glossy white crescent-moon headed humanoid",
  "mac tonight": "glossy white crescent-moon headed humanoid",
};

function applyNBRephrases(str) {
  if (!str || typeof str !== "string") return str;
  let out = str;
  for (const [key, val] of Object.entries(NB_REPHRASE_MAP)) {
    out = out.replace(new RegExp(`\\b${key}\\b`, "gi"), val);
  }
  return out;
}

// Compose the final Nano Banana-digestible prompt from a 7-block bible + characters
function buildCinematicPrompt(bible, characters = [], sceneContext = "") {
  const parts = [];
  if (bible?.medium) parts.push(`[MEDIUM] ${bible.medium}`);

  const anchors = (characters || [])
    .filter((c) => c && c.prompt_anchor)
    .map((c) => c.prompt_anchor)
    .join(". ");
  const subject = [sceneContext || bible?.subject_template, anchors].filter(Boolean).join(" — ");
  if (subject) parts.push(`[SUBJECT] ${subject}`);

  if (bible?.camera) {
    const { focal, angle, distance } = bible.camera;
    const line = `Shot on ${focal || "35mm"}, ${angle || "eye level"}.${distance ? " " + distance : ""}`;
    parts.push(`[CAMERA] ${line.trim()}`);
  }
  if (bible?.lighting) {
    const { source, direction, quality, temperature } = bible.lighting;
    parts.push(`[LIGHTING] ${[source, direction, quality].filter(Boolean).join(", ")}. ${temperature || ""}`.trim());
  }
  if (bible?.environment) parts.push(`[ENVIRONMENT] ${bible.environment}`);
  if (bible?.texture) {
    const tex = [bible.texture.primary, bible.texture.secondary].filter(Boolean).join(". ");
    if (tex) parts.push(`[TEXTURE] ${tex}`);
  }
  if (bible?.composition) {
    const { placement, leading_lines, foreground, negative_space } = bible.composition;
    const comp = [placement, leading_lines, foreground, negative_space].filter(Boolean).join(". ");
    if (comp) parts.push(`[COMPOSITION] ${comp}`);
  }
  if (bible?.style_reference) parts.push(`[STYLE] ${bible.style_reference}`);
  if (bible?.atmosphere) parts.push(`[ATMOSPHERE] ${bible.atmosphere}`);

  const composed = applyNBRephrases(parts.join("\n\n"));
  const negative =
    bible?.negative_prompt ||
    "AI art look, CGI, render, plastic, overlit, flat lighting, studio backdrop, artificial, clean, polished";

  return `${composed}\n\nNegative prompt: ${negative}\n\nAspect ratio: 9:16 | Style: photographic | NOT illustration`;
}

// Guignols de Miami — canonical character sheets (seed library)
const GUIGNOLS_SEED = {
  Reptile: {
    name: "Reptile",
    physique: [
      "grey-green wet-look scaled skin with subtle sheen",
      "webbed yellow-green fin ears, translucent edges",
      "amber vertical-slit eyes",
      "sharp conical teeth slightly visible",
      "long yellow claws (5-7cm)",
    ],
    outfit: "black velvet tuxedo, white french-collar shirt, gold DG shield sunglasses, optional white pocket square",
    prompt_anchor:
      "grey-green wet-look scaled humanoid, webbed yellow-green fin ears, amber vertical-slit eyes, sharp conical teeth slightly visible, black velvet tuxedo, white french-collar shirt, gold DG shield sunglasses, long yellow clawed fingers",
    role: "main",
    reference_images: [],
  },
  "Moon Man": {
    name: "Moon Man",
    physique: [
      "oversized glossy white crescent moon head, horizontal orientation with pointed chin downward",
      "wide painted static smile",
      "pure white lacquered porcelain surface",
      "normal human body under the head",
    ],
    outfit: "white double-breasted suit or white tuxedo, black wayfarer sunglasses (matte), white gloves, white shoes",
    prompt_anchor:
      "humanoid figure with oversized glossy white crescent moon head, crescent oriented horizontally with pointed chin downward, wide painted smile, black wayfarer sunglasses, white double-breasted suit, white gloved hands",
    role: "main",
    reference_images: [],
  },
  Guignol: {
    name: "Guignol",
    physique: [
      "Spitting Image-style latex puppet character",
      "beige matte latex skin (not shiny)",
      "enormous tapering downward nose (Cyrano-like, 8-10cm)",
      "heavy permanently frowning brows",
      "round puffy cheeks, almost spherical",
      "thick slightly parted lips",
      "deep painted eyes with marked shadows",
    ],
    outfit: "black matte velvet tuxedo (never satin), white french shirt, gold buttons on placket, vintage gold watch",
    prompt_anchor:
      "Spitting Image-style latex puppet character, beige matte latex skin, enormous tapering downward nose, heavy frowning brows, round puffy cheeks, thick lips, deep painted eyes, black velvet tuxedo, white french shirt, gold buttons, vintage gold watch",
    role: "main",
    reference_images: [],
  },
  Elfe: {
    name: "Elfe",
    physique: [
      "woman, porcelain pale translucent skin",
      "long distinctive pointed ears (6-8cm above head)",
      "subtle freckles on nose and cheekbones",
      "long platinum hair, straight or subtly wavy",
      "amber-gold eyes, slightly almond-shaped",
      "fine angular features, high cheekbones",
    ],
    outfit: "forest green silk bias-cut dress, floral embroidery on shoulders/neckline, discreet gold and emerald jewelry",
    prompt_anchor:
      "elven woman, porcelain pale skin, long distinctive pointed ears, subtle freckles, platinum long hair, amber-gold eyes, forest green silk bias-cut dress with floral embroidery",
    role: "main",
    reference_images: [],
  },
  "Femme 2": {
    name: "Femme 2",
    physique: [
      "woman, warm brown golden skin",
      "sleek black hair with sharp wet-look fringe",
      "sharp facial features, intense gaze",
      "fine frame with strong presence",
    ],
    outfit: "sapphire silk cowl-neck dress, statement silver necklace with mixed geometric and floral pendants, optional long silver earrings",
    prompt_anchor:
      "woman with warm brown skin, sleek black hair with sharp wet-look fringe, sapphire silk cowl-neck dress, statement silver necklace with mixed geometric and floral pendants",
    role: "main",
    reference_images: [],
  },
};

// ============================================================================
// BIBLE ENDPOINTS
// ============================================================================

// POST /api/bible/scan - Scan bible/decors/ and bible/moodboard/ folders
app.post("/api/bible/scan", (req, res) => {
  try {
    const images = { decors: [], moodboard: [] };
    const imageExtensions = [".jpg", ".jpeg", ".png", ".webp", ".gif"];

    // Scan decors folder
    const decorsPath = path.join(ROOT, "bible", "decors");
    if (fs.existsSync(decorsPath)) {
      const files = fs.readdirSync(decorsPath);
      files.forEach((file) => {
        if (imageExtensions.includes(path.extname(file).toLowerCase())) {
          images.decors.push({
            name: file,
            path: path.join(decorsPath, file),
            type: "decor",
          });
        }
      });
    }

    // Scan moodboard folder
    const moodboardPath = path.join(ROOT, "bible", "moodboard");
    if (fs.existsSync(moodboardPath)) {
      const files = fs.readdirSync(moodboardPath);
      files.forEach((file) => {
        if (imageExtensions.includes(path.extname(file).toLowerCase())) {
          images.moodboard.push({
            name: file,
            path: path.join(moodboardPath, file),
            type: "moodboard",
          });
        }
      });
    }

    // Save prompts & paths to project
    const project = loadProject();
    if (project) {
      project.visual_bible._decor_paths = images.decors.map(d => d.path);
      project.visual_bible._moodboard_paths = images.moodboard.map(d => d.path);
      if (req.body.decorPrompt) project.visual_bible._decor_prompt = req.body.decorPrompt;
      if (req.body.characterPrompt) project.visual_bible._character_prompt = req.body.characterPrompt;
      if (req.body.stylePrompt) project.visual_bible._style_prompt = req.body.stylePrompt;
      saveProject(project);
    }

    res.json({
      success: true,
      images,
      decors: images.decors.map(d => d.path),
      moodboard: images.moodboard.map(d => d.path),
      totalImages: images.decors.length + images.moodboard.length,
    });
  } catch (error) {
    console.error("Error scanning bible folders:", error.message);
    res.status(500).json({ success: false, error: error.message });
  }
});

// POST /api/bible/analyze - Analyze moodboard with Gemini
app.post("/api/bible/analyze", async (req, res) => {
  try {
    const { imagePaths, decorPrompt, characterPrompt, stylePrompt } = req.body;

    if (!imagePaths || !Array.isArray(imagePaths) || imagePaths.length === 0) {
      return res
        .status(400)
        .json({ success: false, error: "No image paths provided" });
    }

    // Prepare image content for Gemini
    const imageContents = [];
    for (const imagePath of imagePaths) {
      const base64 = imageToBase64(imagePath);
      const mime = mimeFromPath(imagePath);
      if (base64) {
        imageContents.push({
          inlineData: { mimeType: mime, data: base64 },
        });
        const label = imagePath.includes("decors") ? "DÉCOR" : "MOODBOARD";
        imageContents.push({ text: `[${label}] ${path.basename(imagePath)}` });
      }
    }

    if (imageContents.length === 0) {
      return res
        .status(400)
        .json({ success: false, error: "Could not load any images" });
    }

    // Build user context from prompts
    const userContext = [
      decorPrompt ? `DESCRIPTION DÉCOR PAR L'UTILISATEUR : "${decorPrompt}"` : '',
      characterPrompt ? `DESCRIPTION PERSONNAGES PAR L'UTILISATEUR : "${characterPrompt}"` : '',
      stylePrompt ? `DESCRIPTION STYLE PAR L'UTILISATEUR : "${stylePrompt}"` : '',
    ].filter(Boolean).join('\n\n');

    // Call Gemini API — emit the 7-block cinematographic schema
    const prompt = `You are a cinematographic art director. Analyze ALL images above (décors + moodboard/textures) and output a structured JSON prompt following the 7-block cinematic schema. This JSON will later be composed into a Gemini Nano Banana Pro generation prompt.

${userContext ? `USER CONTEXT (PRIORITY — integrate into the JSON):\n\n${userContext}\n\n` : ""}

Return ONLY valid JSON matching this schema:
${SEVEN_BLOCK_SCHEMA}

KEY RULES:
- Every field must be concrete and tactile: film grain specs (ISO), exact focal length, color temperature in Kelvin, shadow quality, surface textures, material behavior.
- style_reference must DESCRIBE what a photographer does (their technique), never just name them. e.g. "Helmut Newton aesthetic — high contrast B&W, luxurious environments, bodies-as-objects" NOT "Helmut Newton style".
- negative_prompt defaults to "AI art look, CGI, render, plastic, overlit, flat lighting, studio backdrop, artificial, clean, polished" unless mood requires otherwise.
- subject_template should be a GENERIC scaffold — characters get injected later via prompt_anchors.
- color_palette: 5-6 hex codes extracted from the moodboard.

Output: JSON only, no prose, no markdown.`;

    const parts = [...imageContents, { text: prompt }];

    const response = await gemini.models.generateContent({
      model: "gemini-2.5-flash",
      contents: [{ role: "user", parts }],
    });

    const responseText = response.candidates[0].content.parts[0].text;
    let jsonPrompt;

    try {
      jsonPrompt = JSON.parse(responseText);
    } catch (parseError) {
      // Try to extract JSON from response
      const jsonMatch = responseText.match(/\{[\s\S]*\}/);
      if (jsonMatch) {
        jsonPrompt = JSON.parse(jsonMatch[0]);
      } else {
        throw new Error("Could not parse JSON from Gemini response");
      }
    }

    // Persist to project.visual_bible._gemini_prompt
    const project = loadProject();
    if (project) {
      if (!project.visual_bible) project.visual_bible = {};
      project.visual_bible._gemini_prompt = jsonPrompt;
      saveProject(project);
    }

    res.json({
      success: true,
      prompt: jsonPrompt,
      imageCount: imagePaths.length,
    });
  } catch (error) {
    console.error("Error analyzing with Gemini:", error.message);
    res.status(500).json({ success: false, error: error.message });
  }
});

// POST /api/bible/refine - Refine prompt with Claude
app.post("/api/bible/refine", async (req, res) => {
  try {
    const { geminiPrompt, userInstructions, imagePaths } = req.body;

    if (!geminiPrompt) {
      return res
        .status(400)
        .json({ success: false, error: "No Gemini prompt provided" });
    }

    // Prepare image content for Claude
    const imageContent = [];
    if (imagePaths && Array.isArray(imagePaths)) {
      for (const imagePath of imagePaths) {
        const base64 = imageToBase64(imagePath);
        const mime = mimeFromPath(imagePath);
        if (base64) {
          imageContent.push({
            type: "image",
            source: {
              type: "base64",
              media_type: mime,
              data: base64,
            },
          });
        }
      }
    }

    const prompt = `You are a cinematographic art director refining a 7-block scene JSON for Gemini Nano Banana Pro image generation.

CURRENT JSON:
${JSON.stringify(geminiPrompt, null, 2)}

${userInstructions ? `USER REFINEMENT INSTRUCTIONS:\n${userInstructions}\n` : "IMPROVE clarity, specificity, tactility."}

RULES:
- Preserve the 7-block schema: medium, subject_template, camera {focal, angle, distance}, lighting {source, direction, quality, temperature}, environment, texture {primary, secondary}, composition {placement, leading_lines, foreground, negative_space}, style_reference, atmosphere, color_palette, negative_prompt.
- Make every field concrete: numbers, materials, shadow behavior, Kelvin temperature, ISO.
- style_reference must describe what the photographer DOES (their technique), never just name them.
- Avoid anti-patterns: flat studio light, neutral backgrounds, posed-for-camera, HDR oversaturation, absent grain, AI-looking surfaces.
- Keep subject_template GENERIC — characters are injected at build time.

Return ONLY the improved JSON. No prose, no markdown.`;

    const response = await anthropic.messages.create({
      model: "claude-sonnet-4-20250514",
      max_tokens: 2000,
      messages: [
        {
          role: "user",
          content: [...imageContent, { type: "text", text: prompt }],
        },
      ],
    });

    const responseText = response.content[0].text;
    let refinedPrompt;

    try {
      refinedPrompt = JSON.parse(responseText);
    } catch (parseError) {
      const jsonMatch = responseText.match(/\{[\s\S]*\}/);
      if (jsonMatch) {
        refinedPrompt = JSON.parse(jsonMatch[0]);
      } else {
        throw new Error("Could not parse JSON from Claude response");
      }
    }

    // Persist to project.visual_bible._final_prompt
    const project = loadProject();
    if (project) {
      if (!project.visual_bible) project.visual_bible = {};
      project.visual_bible._final_prompt = refinedPrompt;
      saveProject(project);
    }

    res.json({
      success: true,
      prompt: refinedPrompt,
    });
  } catch (error) {
    console.error("Error refining with Claude:", error.message);
    res.status(500).json({ success: false, error: error.message });
  }
});

// POST /api/bible/generate-test - Generate test image with Gemini Nano Banana
app.post("/api/bible/generate-test", async (req, res) => {
  try {
    const { finalPrompt, characterNames, sceneContext } = req.body;

    if (!finalPrompt) {
      return res
        .status(400)
        .json({ success: false, error: "No bible JSON provided" });
    }

    const project = loadProject();
    const allChars = project?.characters || {};

    // Select characters: explicit list, else all main characters
    const charList = (characterNames && characterNames.length)
      ? characterNames.map((n) => allChars[n]).filter(Boolean)
      : Object.values(allChars).filter((c) => c && c.role === "main");

    const composed = buildCinematicPrompt(finalPrompt, charList, sceneContext);

    const parts = [];

    // 1. Attach moodboard/décor references (style anchor)
    const refPaths = [
      ...((project?.visual_bible?._decor_paths || []).slice(0, 2)),
      ...((project?.visual_bible?._moodboard_paths || []).slice(0, 2)),
    ];
    for (const refPath of refPaths) {
      if (fs.existsSync(refPath)) {
        parts.push({ inlineData: { mimeType: mimeFromPath(refPath), data: imageToBase64(refPath) } });
        parts.push({ text: `[STYLE REFERENCE — ${path.basename(refPath)}] Match this visual texture, grain, lighting logic.` });
      }
    }

    // 2. Attach character reference images (identity anchor)
    for (const char of charList) {
      for (const imgPath of (char.reference_images || []).slice(0, 2)) {
        const abs = path.isAbsolute(imgPath) ? imgPath : path.join(ROOT, imgPath);
        if (fs.existsSync(abs)) {
          parts.push({ inlineData: { mimeType: mimeFromPath(abs), data: imageToBase64(abs) } });
          parts.push({ text: `[CHARACTER REFERENCE — ${char.name || "unnamed"}] Preserve this character's exact appearance.` });
        }
      }
    }

    parts.push({ text: composed });

    const response = await gemini.models.generateContent({
      model: "gemini-2.0-flash-exp",
      contents: [{ role: "user", parts }],
      config: { responseModalities: ["image", "text"] },
    });

    // Extract generated image
    const imagePart = response.candidates[0].content.parts.find(
      (part) => part.inlineData
    );

    if (!imagePart || !imagePart.inlineData) {
      throw new Error("No image generated by Gemini");
    }

    // Save validation image
    const bibleDir = path.join(ROOT, "bible");
    ensureDir(bibleDir);
    const validationPath = path.join(bibleDir, "validation_test.png");

    const imageBuffer = Buffer.from(imagePart.inlineData.data, "base64");
    fs.writeFileSync(validationPath, imageBuffer);

    // Return path and base64
    const base64Data = imagePart.inlineData.data;

    res.json({
      success: true,
      path: validationPath,
      base64: base64Data,
      composed_prompt: composed,
      characters_used: charList.map((c) => c.name || "unnamed"),
    });
  } catch (error) {
    console.error("Error generating test image:", error.message);
    res.status(500).json({ success: false, error: error.message });
  }
});

// POST /api/bible/build-prompt - Compose final Nano Banana prompt (preview, no generation)
app.post("/api/bible/build-prompt", (req, res) => {
  try {
    const { bible, characterNames, sceneContext } = req.body;
    const project = loadProject();
    const allChars = project?.characters || {};
    const charList = (characterNames || []).map((n) => allChars[n]).filter(Boolean);
    const sourceBible = bible || project?.visual_bible?._final_prompt || project?.visual_bible?._gemini_prompt;
    if (!sourceBible) {
      return res.status(400).json({ success: false, error: "No bible available" });
    }
    const composed = buildCinematicPrompt(sourceBible, charList, sceneContext);
    res.json({
      success: true,
      composed,
      characters: charList.map((c) => c.name),
      word_count: composed.split(/\s+/).length,
    });
  } catch (error) {
    console.error("Error building prompt:", error.message);
    res.status(500).json({ success: false, error: error.message });
  }
});

// POST /api/bible/validate - Mark visual bible as validated
app.post("/api/bible/validate", (req, res) => {
  try {
    const project = loadProject();
    if (!project) {
      return res
        .status(400)
        .json({ success: false, error: "Could not load project" });
    }

    project.visual_bible._validated = true;
    project.visual_bible._validation_image = path.join(
      ROOT,
      "bible",
      "validation_test.png"
    );

    saveProject(project);

    res.json({
      success: true,
      message: "Visual bible validated",
      validated: true,
    });
  } catch (error) {
    console.error("Error validating bible:", error.message);
    res.status(500).json({ success: false, error: error.message });
  }
});

// ============================================================================
// VISION2JSON — VisionStruct keyframe analysis (Gemini)
// ============================================================================

// POST /api/scenes/vision2json - Pass selected keyframes through VisionStruct
app.post("/api/scenes/vision2json", async (req, res) => {
  try {
    const { sceneIndices, framePaths } = req.body;
    const project = loadProject();
    if (!project) return res.status(400).json({ success: false, error: "Could not load project" });

    // Resolve keyframes: from sceneIndices OR raw framePaths
    let targets = [];
    if (Array.isArray(framePaths) && framePaths.length) {
      targets = framePaths.map((p, i) => ({ index: i, frame_path: p }));
    } else if (Array.isArray(sceneIndices) && sceneIndices.length) {
      targets = sceneIndices
        .map((i) => {
          const sc = project.scenes?.[i];
          return sc ? { index: i, frame_path: sc.frame_path } : null;
        })
        .filter(Boolean);
    } else if (project.scenes) {
      targets = project.scenes.map((sc, i) => ({ index: i, frame_path: sc.frame_path }));
    }

    if (!targets.length) {
      return res.status(400).json({ success: false, error: "No keyframes to process" });
    }

    const results = [];
    for (const t of targets) {
      const abs = path.isAbsolute(t.frame_path) ? t.frame_path : path.join(ROOT, t.frame_path);
      if (!fs.existsSync(abs)) {
        results.push({ index: t.index, error: `file not found: ${t.frame_path}` });
        continue;
      }
      const base64 = imageToBase64(abs);
      const mime = mimeFromPath(abs);
      if (!base64) {
        results.push({ index: t.index, error: "could not read image" });
        continue;
      }

      try {
        const response = await gemini.models.generateContent({
          model: "gemini-2.5-flash",
          contents: [
            {
              role: "user",
              parts: [
                { inlineData: { mimeType: mime, data: base64 } },
                { text: VISION2JSON_PROMPT },
              ],
            },
          ],
        });
        const text = response.candidates[0].content.parts[0].text;
        let visionJson;
        try {
          visionJson = JSON.parse(text);
        } catch {
          const match = text.match(/\{[\s\S]*\}/);
          if (match) visionJson = JSON.parse(match[0]);
          else throw new Error("Could not parse JSON from Gemini");
        }

        // Persist on the scene
        if (project.scenes?.[t.index]) {
          project.scenes[t.index].vision_json = visionJson;
          project.scenes[t.index].vision_analyzed_at = new Date().toISOString();
        }
        results.push({ index: t.index, vision_json: visionJson });
      } catch (err) {
        results.push({ index: t.index, error: err.message });
      }
    }

    saveProject(project);
    res.json({ success: true, results, processed: results.length });
  } catch (error) {
    console.error("Error Vision2JSON:", error.message);
    res.status(500).json({ success: false, error: error.message });
  }
});

// ============================================================================
// LIBRARY — reusable character sheets across projects
// ============================================================================

// POST /api/library/seed/guignols - Import the 5 canonical Guignols characters
app.post("/api/library/seed/guignols", (req, res) => {
  try {
    const project = loadProject();
    if (!project) return res.status(400).json({ success: false, error: "Could not load project" });
    if (!project.characters) project.characters = {};

    const imported = [];
    for (const [name, sheet] of Object.entries(GUIGNOLS_SEED)) {
      project.characters[name] = { ...sheet };
      imported.push(name);
    }
    saveProject(project);
    res.json({ success: true, imported, count: imported.length });
  } catch (error) {
    console.error("Error seeding Guignols:", error.message);
    res.status(500).json({ success: false, error: error.message });
  }
});

// GET /api/library/templates - List available character templates (Guignols + any future)
app.get("/api/library/templates", (req, res) => {
  res.json({
    success: true,
    templates: {
      guignols: {
        label: "Guignols de Miami",
        characters: Object.keys(GUIGNOLS_SEED),
        endpoint: "/api/library/seed/guignols",
      },
    },
  });
});

// ============================================================================
// PROJECT ENDPOINTS
// ============================================================================

// GET /api/project - Get current project.json
app.get("/api/project", (req, res) => {
  try {
    const project = loadProject();
    if (!project) {
      return res
        .status(400)
        .json({ success: false, error: "Could not load project" });
    }
    res.json({ success: true, project });
  } catch (error) {
    console.error("Error loading project:", error.message);
    res.status(500).json({ success: false, error: error.message });
  }
});

// POST /api/project/save - Save project.json
app.post("/api/project/save", (req, res) => {
  try {
    const { project } = req.body;

    if (!project) {
      return res
        .status(400)
        .json({ success: false, error: "No project data provided" });
    }

    saveProject(project);

    res.json({
      success: true,
      message: "Project saved successfully",
    });
  } catch (error) {
    console.error("Error saving project:", error.message);
    res.status(500).json({ success: false, error: error.message });
  }
});

// ============================================================================
// CHARACTER ENDPOINTS
// ============================================================================

// GET /api/characters - Get all characters
app.get("/api/characters", (req, res) => {
  try {
    const project = loadProject();
    if (!project) {
      return res
        .status(400)
        .json({ success: false, error: "Could not load project" });
    }
    res.json({
      success: true,
      characters: project.characters || {},
    });
  } catch (error) {
    console.error("Error loading characters:", error.message);
    res.status(500).json({ success: false, error: error.message });
  }
});

// POST /api/characters/detect - Detect characters from keyframes
app.post("/api/characters/detect", async (req, res) => {
  try {
    const { keyframesPaths } = req.body;

    if (!keyframesPaths || !Array.isArray(keyframesPaths)) {
      return res
        .status(400)
        .json({ success: false, error: "No keyframes provided" });
    }

    // Prepare images for Claude
    const imageContent = [];
    for (const framePath of keyframesPaths.slice(0, 5)) {
      // Limit to 5 frames
      const base64 = imageToBase64(framePath);
      const mime = mimeFromPath(framePath);
      if (base64) {
        imageContent.push({
          type: "image",
          source: {
            type: "base64",
            media_type: mime,
            data: base64,
          },
        });
      }
    }

    if (imageContent.length === 0) {
      return res
        .status(400)
        .json({ success: false, error: "Could not load keyframes" });
    }

    const prompt = `Analyze these video keyframes and identify all distinct characters visible. Output a JSON array of cinematic character sheets.

SCHEMA:
[
  {
    "name": "short identifier (1-2 words)",
    "physique": [
      "distinctive trait 1 (skin/texture/surface behavior first)",
      "distinctive trait 2 (facial features, eyes, ears)",
      "distinctive trait 3 (hair, body)"
    ],
    "outfit": "clothing and accessories with precise materials (velvet, silk, latex, etc.)",
    "prompt_anchor": "ready-to-inject single sentence, 15-30 words, comma-separated, leading with distinctive traits BEFORE clothing",
    "screen_time": "approximate % of keyframes featuring this character",
    "role": "main | secondary | extra",
    "reference_images": []
  }
]

RULES:
- Lead with distinctive traits (skin, eyes, ears, surface texture) BEFORE clothing.
- Textures and surface behavior (wet-look, matte, glossy, translucent) matter.
- Never just say "person" — find anchors of recognition.
- prompt_anchor must be one self-contained sentence, no fluff.

Output valid JSON array only. No prose, no markdown.`;

    const response = await anthropic.messages.create({
      model: "claude-sonnet-4-20250514",
      max_tokens: 2000,
      messages: [
        {
          role: "user",
          content: [...imageContent, { type: "text", text: prompt }],
        },
      ],
    });

    const responseText = response.content[0].text;
    let characters;

    try {
      characters = JSON.parse(responseText);
    } catch (parseError) {
      const jsonMatch = responseText.match(/\[[\s\S]*\]/);
      if (jsonMatch) {
        characters = JSON.parse(jsonMatch[0]);
      } else {
        throw new Error("Could not parse JSON from Claude response");
      }
    }

    res.json({
      success: true,
      characters: Array.isArray(characters) ? characters : [characters],
    });
  } catch (error) {
    console.error("Error detecting characters:", error.message);
    res.status(500).json({ success: false, error: error.message });
  }
});

// POST /api/characters/:name - Add or modify character
app.post("/api/characters/:name", (req, res) => {
  try {
    const { name } = req.params;
    const characterData = req.body;

    const project = loadProject();
    if (!project) {
      return res
        .status(400)
        .json({ success: false, error: "Could not load project" });
    }

    if (!project.characters) {
      project.characters = {};
    }

    project.characters[name] = characterData;
    saveProject(project);

    res.json({
      success: true,
      character: project.characters[name],
    });
  } catch (error) {
    console.error("Error saving character:", error.message);
    res.status(500).json({ success: false, error: error.message });
  }
});

// DELETE /api/characters/:name - Delete character
app.delete("/api/characters/:name", (req, res) => {
  try {
    const { name } = req.params;

    const project = loadProject();
    if (!project) {
      return res
        .status(400)
        .json({ success: false, error: "Could not load project" });
    }

    if (project.characters && project.characters[name]) {
      delete project.characters[name];
      saveProject(project);
      res.json({ success: true, message: `Character ${name} deleted` });
    } else {
      res
        .status(404)
        .json({ success: false, error: `Character ${name} not found` });
    }
  } catch (error) {
    console.error("Error deleting character:", error.message);
    res.status(500).json({ success: false, error: error.message });
  }
});

// ============================================================================
// SCENE ENDPOINTS
// ============================================================================

// GET /api/scenes - Get all scenes
app.get("/api/scenes", (req, res) => {
  try {
    const project = loadProject();
    if (!project) {
      return res
        .status(400)
        .json({ success: false, error: "Could not load project" });
    }
    res.json({
      success: true,
      scenes: project.scenes || [],
    });
  } catch (error) {
    console.error("Error loading scenes:", error.message);
    res.status(500).json({ success: false, error: error.message });
  }
});

// POST /api/scenes/:index/edit - Update scene edit instructions
app.post("/api/scenes/:index/edit", (req, res) => {
  try {
    const { index } = req.params;
    const { editInstructions } = req.body;

    const project = loadProject();
    if (!project) {
      return res
        .status(400)
        .json({ success: false, error: "Could not load project" });
    }

    const sceneIndex = parseInt(index, 10);
    if (
      isNaN(sceneIndex) ||
      sceneIndex < 0 ||
      sceneIndex >= project.scenes.length
    ) {
      return res.status(404).json({ success: false, error: "Scene not found" });
    }

    project.scenes[sceneIndex].edit_instructions = editInstructions;
    saveProject(project);

    res.json({
      success: true,
      scene: project.scenes[sceneIndex],
    });
  } catch (error) {
    console.error("Error updating scene:", error.message);
    res.status(500).json({ success: false, error: error.message });
  }
});

// POST /api/scenes/analyze - Analyze all scenes with Claude
app.post("/api/scenes/analyze", async (req, res) => {
  try {
    const project = loadProject();
    if (!project || !project.scenes || project.scenes.length === 0) {
      return res
        .status(400)
        .json({ success: false, error: "No scenes to analyze" });
    }

    const scenesText = project.scenes
      .map(
        (scene, idx) =>
          `Scene ${idx}: ${scene.description || "No description"}`
      )
      .join("\n");

    const prompt = `Analyze these video scenes and provide detailed editing recommendations for each:

${scenesText}

For each scene, suggest:
- Pacing and timing
- Color grading direction
- Sound design notes
- Transitions
- Special effects if any
- Emotional beats

Return JSON array of objects with scene index and recommendations. JSON only.`;

    const response = await anthropic.messages.create({
      model: "claude-sonnet-4-20250514",
      max_tokens: 3000,
      messages: [
        {
          role: "user",
          content: prompt,
        },
      ],
    });

    const responseText = response.content[0].text;
    let analysis;

    try {
      analysis = JSON.parse(responseText);
    } catch (parseError) {
      const jsonMatch = responseText.match(/\[[\s\S]*\]/);
      if (jsonMatch) {
        analysis = JSON.parse(jsonMatch[0]);
      } else {
        throw new Error("Could not parse JSON from Claude response");
      }
    }

    res.json({
      success: true,
      analysis: Array.isArray(analysis) ? analysis : [analysis],
    });
  } catch (error) {
    console.error("Error analyzing scenes:", error.message);
    res.status(500).json({ success: false, error: error.message });
  }
});

// ============================================================================
// PIPELINE ENDPOINTS
// ============================================================================

// POST /api/pipeline/run - Run full pipeline
app.post("/api/pipeline/run", async (req, res) => {
  try {
    const { stages } = req.body;

    // This is a placeholder - full pipeline implementation would depend on
    // the actual pipeline structure in clip-strap.mjs
    // Stages could include: edit_frames, generate_videos, concatenate

    res.json({
      success: true,
      message: "Pipeline started",
      stages: stages || ["edit_frames", "generate_videos", "concatenate"],
    });
  } catch (error) {
    console.error("Error running pipeline:", error.message);
    res.status(500).json({ success: false, error: error.message });
  }
});

// ============================================================================
// IMAGE SERVING ENDPOINTS
// ============================================================================

// GET /api/images/:type/:filename - Serve images
app.get("/api/images/:type/:filename", (req, res) => {
  try {
    const { type, filename } = req.params;

    // Allowed types
    const allowedTypes = ["frames", "edited", "bible", "references", "output"];
    if (!allowedTypes.includes(type)) {
      return res.status(400).json({ success: false, error: "Invalid image type" });
    }

    const imagePath = path.join(ROOT, type, filename);

    // Security check - prevent path traversal
    const realPath = path.resolve(imagePath);
    const basePath = path.resolve(path.join(ROOT, type));
    if (!realPath.startsWith(basePath)) {
      return res
        .status(403)
        .json({ success: false, error: "Access denied" });
    }

    if (!fs.existsSync(imagePath)) {
      return res
        .status(404)
        .json({ success: false, error: "Image not found" });
    }

    const mimeType = mimeFromPath(imagePath);
    res.setHeader("Content-Type", mimeType);
    res.sendFile(imagePath);
  } catch (error) {
    console.error("Error serving image:", error.message);
    res.status(500).json({ success: false, error: error.message });
  }
});

// ============================================================================
// HEALTH CHECK
// ============================================================================

app.get("/api/health", (req, res) => {
  res.json({
    success: true,
    status: "Server is running",
    port: PORT,
  });
});

// ============================================================================
// ERROR HANDLING
// ============================================================================

app.use((err, req, res, next) => {
  console.error("Server error:", err.message);
  res.status(500).json({
    success: false,
    error: err.message || "Internal server error",
  });
});

app.use((req, res) => {
  res.status(404).json({
    success: false,
    error: "Endpoint not found",
  });
});

// ============================================================================
// START SERVER
// ============================================================================

app.listen(PORT, () => {
  console.log(`
╭─────────────────────────────────────╮
│  Clip-Strap Backend Server Running  │
│  Port: ${PORT}                          │
│  CORS: Enabled                       │
│  API Endpoints: Ready                │
╰─────────────────────────────────────╯
  `);
  console.log(`Health check: http://localhost:${PORT}/api/health`);
});

export default app;
