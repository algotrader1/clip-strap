#!/usr/bin/env node
/**
 * CLIP-STRAP v2 — Interactive Video Scene Swapper
 *
 * Features:
 * - Visual Bible: open-ended style/universe reference system
 * - Persistent character tracking across all scenes
 * - Per-scene interactive editing with preserved framing
 * - Reference image matching for character identification
 * - Whisper transcription of original dialogue
 * - ElevenLabs voice generation for new dialogue
 * - Veo 3.1 video generation with modified audio
 */

import { execSync } from "child_process";
import fs from "fs";
import path from "path";
import { GoogleGenAI } from "@google/genai";
import Anthropic from "@anthropic-ai/sdk";
import { createInterface } from "readline";

// ── Config ──────────────────────────────────────────────────────────────────
const ROOT = process.cwd();
const DIRS = {
  downloads: "downloads",
  frames: "frames",
  edited: "edited",
  videos: "videos",
  output: "output",
  references: "references",
  audio: "audio",
  bible: "bible",
};

// ── State: Project file ─────────────────────────────────────────────────────
const PROJECT_FILE = path.join(ROOT, "project.json");

function loadProject() {
  if (fs.existsSync(PROJECT_FILE)) {
    return JSON.parse(fs.readFileSync(PROJECT_FILE, "utf-8"));
  }
  return {
    youtube_url: null,
    video_path: null,
    scene_threshold: 0.3,
    visual_bible: {
      style: "",
      universe: "",
      mood: "",
      color_palette: [],
      references: [],
      notes: "",
    },
    characters: {},
    scenes: [],
    dialogue: { original_transcript: null, modified_lines: [] },
    status: "new",
  };
}

function saveProject(project) {
  fs.writeFileSync(PROJECT_FILE, JSON.stringify(project, null, 2));
}

// ── Helpers ─────────────────────────────────────────────────────────────────
function ensureDirs() {
  for (const dir of Object.values(DIRS)) {
    const p = path.join(ROOT, dir);
    if (!fs.existsSync(p)) fs.mkdirSync(p, { recursive: true });
  }
}

function imageToBase64(filePath) {
  return fs.readFileSync(filePath).toString("base64");
}

function mimeFromPath(p) {
  const ext = path.extname(p).toLowerCase();
  return { ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp" }[ext] || "image/png";
}

// ── Interactive prompt ──────────────────────────────────────────────────────
const rl = createInterface({ input: process.stdin, output: process.stdout });

function ask(question) {
  return new Promise(resolve => rl.question(question, resolve));
}

function printHeader(title) {
  const line = "═".repeat(60);
  console.log(`\n╔${line}╗`);
  console.log(`║  ${title.padEnd(58)}║`);
  console.log(`╚${line}╝\n`);
}

function printMenu(options) {
  options.forEach((opt, i) => console.log(`  ${i + 1}. ${opt}`));
  console.log(`  0. Back / Exit`);
}

// ── Step 1: Download ────────────────────────────────────────────────────────
async function stepDownload(project) {
  if (project.video_path && fs.existsSync(project.video_path)) {
    const reuse = await ask(`Video already downloaded: ${path.basename(project.video_path)}\nRe-download? (y/N): `);
    if (reuse.toLowerCase() !== "y") return project;
  }

  let url = project.youtube_url;
  if (!url) {
    url = await ask("YouTube URL: ");
  }
  project.youtube_url = url;

  console.log("\n⏬ Downloading in 1080p...");
  const outTemplate = path.join(ROOT, DIRS.downloads, "%(title)s.%(ext)s");
  try {
    execSync(
      `yt-dlp -f "bestvideo[height<=1080]+bestaudio/best[height<=1080]" --merge-output-format mp4 -o "${outTemplate}" "${url}"`,
      { stdio: "inherit" }
    );
  } catch (e) {
    console.error("Download failed:", e.message);
    return project;
  }

  const files = fs.readdirSync(path.join(ROOT, DIRS.downloads)).filter(f => f.endsWith(".mp4"));
  const latest = files
    .map(f => ({ name: f, time: fs.statSync(path.join(ROOT, DIRS.downloads, f)).mtimeMs }))
    .sort((a, b) => b.time - a.time)[0];
  project.video_path = path.join(ROOT, DIRS.downloads, latest.name);
  project.status = "downloaded";
  saveProject(project);
  console.log(`✓ Downloaded: ${latest.name}`);
  return project;
}

// ── Step 2: Extract keyframes ───────────────────────────────────────────────
async function stepExtractKeyframes(project) {
  if (!project.video_path) {
    console.log("❌ Download a video first.");
    return project;
  }

  const threshold = await ask(`Scene detection threshold (current: ${project.scene_threshold}, lower=more cuts): `);
  if (threshold) project.scene_threshold = parseFloat(threshold);

  console.log("\n🎬 Detecting scene changes...");
  const framesDir = path.join(ROOT, DIRS.frames);

  // Clean previous frames
  for (const f of fs.readdirSync(framesDir)) {
    if (f.startsWith("frame_")) fs.unlinkSync(path.join(framesDir, f));
  }

  const detectCmd = `ffmpeg -i "${project.video_path}" -filter:v "select='gt(scene,${project.scene_threshold})',showinfo" -vsync vfr -f null - 2>&1`;
  const detectOutput = execSync(detectCmd, { encoding: "utf-8", maxBuffer: 50 * 1024 * 1024 });

  const timestamps = [0];
  for (const line of detectOutput.split("\n")) {
    const m = line.match(/pts_time:(\d+\.?\d*)/);
    if (m) timestamps.push(parseFloat(m[1]));
  }
  const unique = [...new Set(timestamps)].sort((a, b) => a - b);
  console.log(`Found ${unique.length} scene changes`);

  const scenes = [];
  for (let i = 0; i < unique.length; i++) {
    const ts = unique[i];
    const outFile = path.join(framesDir, `frame_${String(i).padStart(4, "0")}_${ts.toFixed(3)}s.png`);
    execSync(`ffmpeg -y -ss ${ts} -i "${project.video_path}" -frames:v 1 -q:v 2 "${outFile}"`, { stdio: "pipe" });

    const endTs = i < unique.length - 1 ? unique[i + 1] : null;

    scenes.push({
      index: i,
      timestamp: ts,
      end_timestamp: endTs,
      frame_path: outFile,
      edited_path: null,
      characters_detected: [],
      scene_description: "",
      edit_instructions: "",
      dialogue_original: "",
      dialogue_new: "",
      audio_path: null,
      video_path: null,
      status: "extracted",
    });
    process.stdout.write(`  Frame ${i + 1}/${unique.length}\r`);
  }

  project.scenes = scenes;
  project.status = "keyframes_extracted";
  saveProject(project);
  console.log(`\n✓ Extracted ${scenes.length} keyframes`);
  return project;
}

// ── Step 3: Whisper transcription ───────────────────────────────────────────
async function stepTranscribe(project) {
  if (!project.video_path) {
    console.log("❌ Download a video first.");
    return project;
  }

  console.log("\n🎙️ Extracting audio and transcribing with Whisper...");

  // Extract audio
  const audioPath = path.join(ROOT, DIRS.audio, "original_audio.mp3");
  execSync(`ffmpeg -y -i "${project.video_path}" -vn -acodec libmp3lame -q:a 2 "${audioPath}"`, { stdio: "pipe" });

  // Transcribe with OpenAI Whisper API
  const openaiKey = process.env.OPENAI_API_KEY;
  if (!openaiKey) {
    // Try local whisper
    console.log("No OPENAI_API_KEY set, trying local whisper...");
    try {
      const outJson = path.join(ROOT, DIRS.audio, "transcript");
      execSync(`whisper "${audioPath}" --model medium --output_format json --output_dir "${path.join(ROOT, DIRS.audio)}"`, {
        stdio: "inherit",
      });
      const transcriptFile = path.join(ROOT, DIRS.audio, "original_audio.json");
      if (fs.existsSync(transcriptFile)) {
        const transcript = JSON.parse(fs.readFileSync(transcriptFile, "utf-8"));
        project.dialogue.original_transcript = transcript;

        // Map segments to scenes
        if (transcript.segments) {
          for (const seg of transcript.segments) {
            for (const scene of project.scenes) {
              const sceneEnd = scene.end_timestamp || scene.timestamp + 10;
              if (seg.start >= scene.timestamp && seg.start < sceneEnd) {
                scene.dialogue_original += (scene.dialogue_original ? " " : "") + seg.text.trim();
              }
            }
          }
        }
        saveProject(project);
        console.log("✓ Transcription complete (local whisper)");
        return project;
      }
    } catch {
      console.log("Local whisper not available.");
      console.log("Install: pip install openai-whisper");
      console.log("Or set OPENAI_API_KEY for API transcription.");
      return project;
    }
  }

  // OpenAI Whisper API
  try {
    const formData = new FormData();
    const audioBlob = new Blob([fs.readFileSync(audioPath)], { type: "audio/mpeg" });
    formData.append("file", audioBlob, "audio.mp3");
    formData.append("model", "whisper-1");
    formData.append("response_format", "verbose_json");
    formData.append("timestamp_granularities[]", "segment");

    const resp = await fetch("https://api.openai.com/v1/audio/transcriptions", {
      method: "POST",
      headers: { Authorization: `Bearer ${openaiKey}` },
      body: formData,
    });
    const transcript = await resp.json();
    project.dialogue.original_transcript = transcript;

    // Map segments to scenes
    if (transcript.segments) {
      for (const seg of transcript.segments) {
        for (const scene of project.scenes) {
          const sceneEnd = scene.end_timestamp || scene.timestamp + 10;
          if (seg.start >= scene.timestamp && seg.start < sceneEnd) {
            scene.dialogue_original += (scene.dialogue_original ? " " : "") + seg.text.trim();
          }
        }
      }
    }

    saveProject(project);
    console.log("✓ Transcription complete");
  } catch (e) {
    console.error("Whisper API error:", e.message);
  }
  return project;
}

// ── Visual Bible management ─────────────────────────────────────────────────
async function stepVisualBible(project) {
  while (true) {
    printHeader("VISUAL BIBLE");
    console.log(`  Style:    ${project.visual_bible.style || "(not set)"}`);
    console.log(`  Universe: ${project.visual_bible.universe || "(not set)"}`);
    console.log(`  Mood:     ${project.visual_bible.mood || "(not set)"}`);
    console.log(`  Palette:  ${project.visual_bible.color_palette.join(", ") || "(not set)"}`);
    console.log(`  Refs:     ${project.visual_bible.references.length} images`);
    console.log(`  Notes:    ${project.visual_bible.notes || "(none)"}`);
    console.log();
    printMenu([
      "Set style (e.g. 'Studio Ghibli anime', 'Cyberpunk noir', 'Wes Anderson')",
      "Set universe description",
      "Set mood / atmosphere",
      "Set color palette",
      "Add reference images (from bible/ folder)",
      "Set free-form notes",
      "Auto-generate bible from a reference image (Claude analysis)",
    ]);

    const choice = await ask("\nChoice: ");
    if (choice === "0") break;

    switch (choice) {
      case "1":
        project.visual_bible.style = await ask("Style: ");
        break;
      case "2":
        project.visual_bible.universe = await ask("Universe: ");
        break;
      case "3":
        project.visual_bible.mood = await ask("Mood: ");
        break;
      case "4":
        project.visual_bible.color_palette = (await ask("Colors (comma-separated): ")).split(",").map(s => s.trim());
        break;
      case "5": {
        const bibleDir = path.join(ROOT, DIRS.bible);
        const imgs = fs.readdirSync(bibleDir).filter(f => /\.(png|jpg|jpeg|webp)$/i.test(f));
        if (!imgs.length) {
          console.log(`No images in ${DIRS.bible}/ — add some and try again.`);
        } else {
          console.log("Available images:");
          imgs.forEach((f, i) => console.log(`  ${i + 1}. ${f}`));
          const sel = await ask("Add which? (number, 'all', or comma-separated): ");
          if (sel === "all") {
            project.visual_bible.references = imgs.map(f => path.join(bibleDir, f));
          } else {
            const nums = sel.split(",").map(n => parseInt(n.trim()) - 1);
            for (const n of nums) {
              if (imgs[n]) project.visual_bible.references.push(path.join(bibleDir, imgs[n]));
            }
          }
          console.log(`✓ ${project.visual_bible.references.length} reference images`);
        }
        break;
      }
      case "6":
        project.visual_bible.notes = await ask("Notes (free text): ");
        break;
      case "7": {
        const imgPath = await ask("Path to reference image: ");
        if (!fs.existsSync(imgPath)) {
          console.log("File not found.");
          break;
        }
        console.log("Analyzing with Claude...");
        const claude = new Anthropic();
        const resp = await claude.messages.create({
          model: "claude-sonnet-4-20250514",
          max_tokens: 1024,
          messages: [{
            role: "user",
            content: [
              { type: "image", source: { type: "base64", media_type: mimeFromPath(imgPath), data: imageToBase64(imgPath) } },
              { type: "text", text: `Analyze this image and create a visual bible entry. Return JSON:
{
  "style": "artistic style description",
  "universe": "world/setting description",
  "mood": "atmosphere and emotional tone",
  "color_palette": ["hex or named colors"],
  "notes": "additional visual details, textures, lighting"
}` },
            ],
          }],
        });
        try {
          const parsed = JSON.parse(resp.content[0].text.match(/\{[\s\S]*\}/)[0]);
          project.visual_bible = { ...project.visual_bible, ...parsed };
          project.visual_bible.references.push(imgPath);
          console.log("✓ Visual bible generated from image");
        } catch {
          console.log("Could not parse. Raw analysis:", resp.content[0].text);
        }
        break;
      }
    }
    saveProject(project);
  }
  return project;
}

// ── Character management ────────────────────────────────────────────────────
async function stepCharacters(project) {
  while (true) {
    printHeader("CHARACTER MANAGER");
    const charNames = Object.keys(project.characters);
    if (charNames.length) {
      console.log("  Current characters:");
      charNames.forEach((name, i) => {
        const c = project.characters[name];
        const refs = c.reference_images?.length || 0;
        console.log(`    ${i + 1}. ${name} — ${refs} ref images — swaps to: ${c.swap_to || "(none)"}`);
      });
    } else {
      console.log("  No characters defined yet.");
    }
    console.log();
    printMenu([
      "Auto-detect characters from keyframes (Claude)",
      "Add character manually",
      "Add reference images to existing character",
      "Set character swap target (who they become)",
      "Edit character description",
      "Identify character from photo",
      "Remove character",
    ]);

    const choice = await ask("\nChoice: ");
    if (choice === "0") break;

    switch (choice) {
      case "1": {
        if (!project.scenes.length) {
          console.log("❌ Extract keyframes first.");
          break;
        }
        console.log("Analyzing keyframes for characters...");
        const claude = new Anthropic();

        // Analyze a sample of frames
        const sampleFrames = project.scenes.filter((_, i) => i % Math.max(1, Math.floor(project.scenes.length / 8)) === 0).slice(0, 8);

        const imageContent = [];
        for (const scene of sampleFrames) {
          if (fs.existsSync(scene.frame_path)) {
            imageContent.push({
              type: "image",
              source: { type: "base64", media_type: "image/png", data: imageToBase64(scene.frame_path) },
            });
          }
        }
        imageContent.push({
          type: "text",
          text: `These are keyframes from a video. Identify ALL distinct characters/people that appear across these frames.
For each character provide:
- A consistent name/label
- Physical description (face, hair, body type, clothing)
- Which frames they appear in (by order, 1-indexed)
- Their role (main character, secondary, background)

Return JSON: { "characters": [{ "name": "...", "description": "...", "appears_in_frames": [1,2,3], "role": "..." }] }`,
        });

        const resp = await claude.messages.create({
          model: "claude-sonnet-4-20250514",
          max_tokens: 2048,
          messages: [{ role: "user", content: imageContent }],
        });

        try {
          const parsed = JSON.parse(resp.content[0].text.match(/\{[\s\S]*\}/)[0]);
          for (const char of parsed.characters) {
            if (!project.characters[char.name]) {
              project.characters[char.name] = {
                description: char.description,
                role: char.role,
                appears_in_scenes: char.appears_in_frames || [],
                reference_images: [],
                swap_to: null,
                swap_description: "",
                swap_reference_images: [],
                voice_id: null,
              };
            }
          }
          console.log(`✓ Detected ${parsed.characters.length} characters`);
        } catch {
          console.log("Raw:", resp.content[0].text);
        }
        break;
      }
      case "2": {
        const name = await ask("Character name: ");
        const desc = await ask("Description: ");
        const role = await ask("Role (main/secondary/background): ");
        project.characters[name] = {
          description: desc,
          role: role || "main",
          appears_in_scenes: [],
          reference_images: [],
          swap_to: null,
          swap_description: "",
          swap_reference_images: [],
          voice_id: null,
        };
        console.log(`✓ Added ${name}`);
        break;
      }
      case "3": {
        const name = await ask("Character name: ");
        if (!project.characters[name]) { console.log("Not found."); break; }
        const refDir = path.join(ROOT, DIRS.references);
        const imgs = fs.readdirSync(refDir).filter(f => /\.(png|jpg|jpeg|webp)$/i.test(f));
        if (!imgs.length) { console.log(`No images in ${DIRS.references}/`); break; }
        imgs.forEach((f, i) => console.log(`  ${i + 1}. ${f}`));
        const sel = await ask("Which images? (numbers, comma-separated or 'all'): ");
        const nums = sel === "all" ? imgs.map((_, i) => i) : sel.split(",").map(n => parseInt(n.trim()) - 1);
        for (const n of nums) {
          if (imgs[n]) project.characters[name].reference_images.push(path.join(refDir, imgs[n]));
        }
        console.log(`✓ ${project.characters[name].reference_images.length} reference images for ${name}`);
        break;
      }
      case "4": {
        const name = await ask("Character name (original): ");
        if (!project.characters[name]) { console.log("Not found."); break; }
        project.characters[name].swap_to = await ask("New character name: ");
        project.characters[name].swap_description = await ask("New character description (appearance, clothes): ");

        const addRef = await ask("Add swap reference images from references/ ? (y/N): ");
        if (addRef.toLowerCase() === "y") {
          const refDir = path.join(ROOT, DIRS.references);
          const imgs = fs.readdirSync(refDir).filter(f => /\.(png|jpg|jpeg|webp)$/i.test(f));
          imgs.forEach((f, i) => console.log(`  ${i + 1}. ${f}`));
          const sel = await ask("Which? ");
          const nums = sel === "all" ? imgs.map((_, i) => i) : sel.split(",").map(n => parseInt(n.trim()) - 1);
          for (const n of nums) {
            if (imgs[n]) project.characters[name].swap_reference_images.push(path.join(refDir, imgs[n]));
          }
        }

        const voiceId = await ask("ElevenLabs voice ID for this character (or Enter to skip): ");
        if (voiceId) project.characters[name].voice_id = voiceId;

        console.log(`✓ ${name} will become ${project.characters[name].swap_to}`);
        break;
      }
      case "5": {
        const name = await ask("Character name: ");
        if (!project.characters[name]) { console.log("Not found."); break; }
        project.characters[name].description = await ask("New description: ");
        console.log("✓ Updated");
        break;
      }
      case "6": {
        console.log("Provide a photo and I'll match it to detected characters.");
        const imgPath = await ask("Image path: ");
        if (!fs.existsSync(imgPath)) { console.log("Not found."); break; }

        const claude = new Anthropic();
        const content = [
          { type: "image", source: { type: "base64", media_type: mimeFromPath(imgPath), data: imageToBase64(imgPath) } },
          { type: "text", text: `Describe this person in detail (face, hair, build, clothing, distinguishing features). Then based on these known characters, tell me which one this person most likely is:

${Object.entries(project.characters).map(([n, c]) => `- ${n}: ${c.description}`).join("\n")}

Return JSON: { "description": "...", "best_match": "character name or null", "confidence": 0.0-1.0 }` },
        ];

        const resp = await claude.messages.create({
          model: "claude-sonnet-4-20250514",
          max_tokens: 512,
          messages: [{ role: "user", content }],
        });

        try {
          const parsed = JSON.parse(resp.content[0].text.match(/\{[\s\S]*\}/)[0]);
          console.log(`\nMatch: ${parsed.best_match || "Unknown"} (confidence: ${(parsed.confidence * 100).toFixed(0)}%)`);
          console.log(`Description: ${parsed.description}`);

          if (parsed.best_match && project.characters[parsed.best_match]) {
            const addAsRef = await ask("Add this image as reference for this character? (y/N): ");
            if (addAsRef.toLowerCase() === "y") {
              project.characters[parsed.best_match].reference_images.push(imgPath);
            }
          } else {
            const addNew = await ask("Add as new character? (y/N): ");
            if (addNew.toLowerCase() === "y") {
              const name = await ask("Name: ");
              project.characters[name] = {
                description: parsed.description,
                role: "main",
                appears_in_scenes: [],
                reference_images: [imgPath],
                swap_to: null,
                swap_description: "",
                swap_reference_images: [],
                voice_id: null,
              };
            }
          }
        } catch {
          console.log(resp.content[0].text);
        }
        break;
      }
      case "7": {
        const name = await ask("Character to remove: ");
        if (project.characters[name]) {
          delete project.characters[name];
          console.log(`✓ Removed ${name}`);
        } else {
          console.log("Not found.");
        }
        break;
      }
    }
    saveProject(project);
  }
  return project;
}

// ── Scene-by-scene editor ───────────────────────────────────────────────────
async function stepSceneEditor(project) {
  if (!project.scenes.length) {
    console.log("❌ Extract keyframes first.");
    return project;
  }

  while (true) {
    printHeader("SCENE EDITOR");
    console.log(`  ${project.scenes.length} scenes total\n`);

    // Summary table
    for (const scene of project.scenes) {
      const status = scene.status === "edited" ? "✓" : scene.status === "video_generated" ? "🎬" : "·";
      const dialogue = scene.dialogue_original ? `"${scene.dialogue_original.slice(0, 30)}..."` : "(no dialogue)";
      const chars = scene.characters_detected.length ? scene.characters_detected.join(", ") : "?";
      console.log(`  ${status} Scene ${scene.index} @ ${scene.timestamp.toFixed(1)}s — chars: ${chars} — ${dialogue}`);
    }

    console.log();
    printMenu([
      "Analyze all scenes (detect characters per scene)",
      "Edit a specific scene",
      "Edit dialogue for a scene",
      "Batch: set edit instructions for all scenes",
      "Preview a scene frame (open in Finder)",
    ]);

    const choice = await ask("\nChoice: ");
    if (choice === "0") break;

    switch (choice) {
      case "1": {
        console.log("Analyzing all scenes with Claude...");
        const claude = new Anthropic();
        const charDescriptions = Object.entries(project.characters)
          .map(([n, c]) => `- ${n}: ${c.description}`)
          .join("\n");

        for (const scene of project.scenes) {
          if (!fs.existsSync(scene.frame_path)) continue;
          process.stdout.write(`  Scene ${scene.index}...`);

          const content = [
            { type: "image", source: { type: "base64", media_type: "image/png", data: imageToBase64(scene.frame_path) } },
          ];

          // Add character reference images for better matching
          for (const [name, char] of Object.entries(project.characters)) {
            for (const refImg of (char.reference_images || []).slice(0, 2)) {
              if (fs.existsSync(refImg)) {
                content.push({
                  type: "image",
                  source: { type: "base64", media_type: mimeFromPath(refImg), data: imageToBase64(refImg) },
                });
                content.push({ type: "text", text: `Reference for "${name}"` });
              }
            }
          }

          content.push({
            type: "text",
            text: `Analyze this video frame. Known characters:
${charDescriptions || "(none defined yet)"}

Identify which known characters appear. Describe the scene.
Return JSON: {
  "scene_description": "...",
  "characters_detected": ["name1", "name2"],
  "character_positions": [{"name": "...", "position": "...", "action": "..."}],
  "environment": "...",
  "lighting": "...",
  "camera_angle": "..."
}`,
          });

          try {
            const resp = await claude.messages.create({
              model: "claude-sonnet-4-20250514",
              max_tokens: 1024,
              messages: [{ role: "user", content }],
            });
            const parsed = JSON.parse(resp.content[0].text.match(/\{[\s\S]*\}/)[0]);
            scene.characters_detected = parsed.characters_detected || [];
            scene.scene_description = parsed.scene_description || "";
            scene._analysis = parsed;
            console.log(` ${scene.characters_detected.join(", ") || "no chars"}`);
          } catch (e) {
            console.log(` error: ${e.message}`);
          }
        }
        saveProject(project);
        break;
      }
      case "2": {
        const idx = parseInt(await ask("Scene number: "));
        const scene = project.scenes[idx];
        if (!scene) { console.log("Invalid."); break; }

        console.log(`\n  Scene ${idx} @ ${scene.timestamp.toFixed(1)}s`);
        console.log(`  Description: ${scene.scene_description}`);
        console.log(`  Characters: ${scene.characters_detected.join(", ")}`);
        console.log(`  Dialogue: ${scene.dialogue_original || "(none)"}`);
        console.log(`  Current edit instructions: ${scene.edit_instructions || "(none)"}`);

        const instructions = await ask("\nEdit instructions for this scene (or Enter to keep): ");
        if (instructions) scene.edit_instructions = instructions;

        saveProject(project);
        break;
      }
      case "3": {
        const idx = parseInt(await ask("Scene number: "));
        const scene = project.scenes[idx];
        if (!scene) { console.log("Invalid."); break; }

        console.log(`\n  Original dialogue: "${scene.dialogue_original || "(none)"}"`);
        console.log(`  Current new dialogue: "${scene.dialogue_new || "(not set)"}"`);

        scene.dialogue_new = await ask("New dialogue text: ");
        saveProject(project);
        break;
      }
      case "4": {
        const instructions = await ask("Edit instructions for ALL scenes: ");
        for (const scene of project.scenes) {
          scene.edit_instructions = instructions;
        }
        saveProject(project);
        console.log(`✓ Applied to ${project.scenes.length} scenes`);
        break;
      }
      case "5": {
        const idx = parseInt(await ask("Scene number: "));
        const scene = project.scenes[idx];
        if (!scene || !fs.existsSync(scene.frame_path)) { console.log("Invalid."); break; }
        execSync(`open "${scene.frame_path}"`);
        break;
      }
    }
  }
  return project;
}

// ── Generate dialogue audio with ElevenLabs ─────────────────────────────────
async function stepGenerateAudio(project) {
  const apiKey = process.env.ELEVENLABS_API_KEY;
  if (!apiKey) {
    console.log("❌ Set ELEVENLABS_API_KEY environment variable.");
    console.log("   export ELEVENLABS_API_KEY=your_key");
    return project;
  }

  const scenesWithDialogue = project.scenes.filter(s => s.dialogue_new);
  if (!scenesWithDialogue.length) {
    console.log("❌ No scenes have new dialogue. Edit dialogue in Scene Editor first.");
    return project;
  }

  console.log(`\n🔊 Generating audio for ${scenesWithDialogue.length} scenes...`);

  // Get default voice if no character-specific voice
  let defaultVoiceId = "21m00Tcm4TlvDq8ikWAM"; // Rachel default
  const customDefault = await ask(`Default ElevenLabs voice ID (Enter for Rachel): `);
  if (customDefault) defaultVoiceId = customDefault;

  for (const scene of scenesWithDialogue) {
    console.log(`  Scene ${scene.index}: "${scene.dialogue_new.slice(0, 50)}..."`);

    // Find voice for the main character in this scene
    let voiceId = defaultVoiceId;
    for (const charName of scene.characters_detected) {
      const char = project.characters[charName];
      if (char?.voice_id) {
        voiceId = char.voice_id;
        break;
      }
    }

    try {
      const resp = await fetch(`https://api.elevenlabs.io/v1/text-to-speech/${voiceId}`, {
        method: "POST",
        headers: {
          "xi-api-key": apiKey,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          text: scene.dialogue_new,
          model_id: "eleven_multilingual_v2",
          voice_settings: { stability: 0.5, similarity_boost: 0.75 },
        }),
      });

      if (!resp.ok) {
        console.log(`    ✗ API error: ${resp.status}`);
        continue;
      }

      const audioBuffer = Buffer.from(await resp.arrayBuffer());
      const audioPath = path.join(ROOT, DIRS.audio, `dialogue_scene_${String(scene.index).padStart(4, "0")}.mp3`);
      fs.writeFileSync(audioPath, audioBuffer);
      scene.audio_path = audioPath;
      console.log(`    ✓ Audio saved`);
    } catch (e) {
      console.error(`    ✗ Error: ${e.message}`);
    }

    await new Promise(r => setTimeout(r, 500));
  }

  saveProject(project);
  return project;
}

// ── Execute: Edit frames with Nano Banana 2 ─────────────────────────────────
async function stepEditFrames(project) {
  if (!project.scenes.length) {
    console.log("❌ Extract keyframes first.");
    return project;
  }

  const bible = project.visual_bible;
  const stylePrompt = [
    bible.style && `Style: ${bible.style}`,
    bible.universe && `Universe: ${bible.universe}`,
    bible.mood && `Mood: ${bible.mood}`,
    bible.color_palette.length && `Color palette: ${bible.color_palette.join(", ")}`,
    bible.notes && `Details: ${bible.notes}`,
  ].filter(Boolean).join(". ");

  if (!stylePrompt) {
    console.log("⚠ No visual bible set. Set one first for best results.");
    const proceed = await ask("Continue anyway? (y/N): ");
    if (proceed.toLowerCase() !== "y") return project;
  }

  console.log(`\n🎨 Editing frames with Nano Banana 2...`);
  console.log(`  Style: ${stylePrompt || "(none)"}`);

  const genai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

  for (const scene of project.scenes) {
    if (scene.status === "edited" && scene.edited_path && fs.existsSync(scene.edited_path)) {
      const redo = await ask(`  Scene ${scene.index} already edited. Redo? (y/N): `);
      if (redo.toLowerCase() !== "y") continue;
    }

    console.log(`  Editing scene ${scene.index}...`);

    // Build content parts
    const parts = [];

    // Add visual bible reference images
    for (const refPath of (bible.references || []).slice(0, 2)) {
      if (fs.existsSync(refPath)) {
        parts.push({ inlineData: { mimeType: mimeFromPath(refPath), data: imageToBase64(refPath) } });
        parts.push({ text: "Visual bible reference image — match this style." });
      }
    }

    // Add character swap references
    for (const charName of scene.characters_detected) {
      const char = project.characters[charName];
      if (!char?.swap_to) continue;
      for (const refImg of (char.swap_reference_images || []).slice(0, 2)) {
        if (fs.existsSync(refImg)) {
          parts.push({ inlineData: { mimeType: mimeFromPath(refImg), data: imageToBase64(refImg) } });
          parts.push({ text: `Reference for "${char.swap_to}" (replacing "${charName}")` });
        }
      }
    }

    // Add the frame to edit
    parts.push({ inlineData: { mimeType: "image/png", data: imageToBase64(scene.frame_path) } });

    // Build prompt
    let charSwapInstructions = "";
    for (const charName of scene.characters_detected) {
      const char = project.characters[charName];
      if (char?.swap_to) {
        charSwapInstructions += `\n- Replace "${charName}" (${char.description}) with "${char.swap_to}" (${char.swap_description}). Keep pose and position.`;
      }
    }

    const analysis = scene._analysis || {};
    const editPrompt = `Edit this video frame:

${stylePrompt ? `VISUAL STYLE: ${stylePrompt}` : ""}

${charSwapInstructions ? `CHARACTER SWAPS:${charSwapInstructions}` : ""}

${scene.edit_instructions ? `SPECIFIC INSTRUCTIONS: ${scene.edit_instructions}` : ""}

PRESERVE:
- Exact camera angle: ${analysis.camera_angle || "maintain original"}
- Composition and framing
- Character poses and positions
- Scene depth and layout
- Lighting direction (adapt to new style)

Generate the edited version.`;

    parts.push({ text: editPrompt });

    try {
      const response = await genai.models.generateContent({
        model: "gemini-3.1-flash-preview-image-generation",
        contents: [{ role: "user", parts }],
        config: {
          responseModalities: ["image", "text"],
        },
      });

      let saved = false;
      for (const part of response.candidates[0].content.parts) {
        if (part.inlineData) {
          const outPath = path.join(ROOT, DIRS.edited, `edited_${String(scene.index).padStart(4, "0")}.png`);
          fs.writeFileSync(outPath, Buffer.from(part.inlineData.data, "base64"));
          scene.edited_path = outPath;
          scene.status = "edited";
          saved = true;
          console.log(`    ✓ Saved`);
          break;
        }
      }

      if (!saved) {
        console.log(`    ⚠ No image returned, keeping original`);
        const copyPath = path.join(ROOT, DIRS.edited, `edited_${String(scene.index).padStart(4, "0")}.png`);
        fs.copyFileSync(scene.frame_path, copyPath);
        scene.edited_path = copyPath;
        scene.status = "edited";
      }
    } catch (err) {
      console.error(`    ✗ Error: ${err.message}`);
      const copyPath = path.join(ROOT, DIRS.edited, `edited_${String(scene.index).padStart(4, "0")}.png`);
      fs.copyFileSync(scene.frame_path, copyPath);
      scene.edited_path = copyPath;
    }

    saveProject(project);
    await new Promise(r => setTimeout(r, 2000));
  }

  console.log("✓ All frames edited");
  return project;
}

// ── Generate videos with Veo 3.1 ───────────────────────────────────────────
async function stepGenerateVideos(project) {
  const editedScenes = project.scenes.filter(s => s.edited_path && fs.existsSync(s.edited_path));
  if (!editedScenes.length) {
    console.log("❌ Edit frames first.");
    return project;
  }

  const bible = project.visual_bible;
  const stylePrompt = [bible.style, bible.universe, bible.mood].filter(Boolean).join(". ");

  console.log(`\n🎬 Generating video clips with Veo 3.1 (${editedScenes.length} scenes)...`);
  const genai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

  for (let i = 0; i < editedScenes.length; i++) {
    const scene = editedScenes[i];
    const nextScene = editedScenes[i + 1] || null;

    if (scene.video_path && fs.existsSync(scene.video_path)) {
      const redo = await ask(`  Scene ${scene.index} already has video. Redo? (y/N): `);
      if (redo.toLowerCase() !== "y") continue;
    }

    const duration = nextScene
      ? Math.min(Math.max(Math.round(nextScene.timestamp - scene.timestamp), 5), 8)
      : 5;

    console.log(`  Scene ${scene.index} (${duration}s)...`);

    const frameB64 = imageToBase64(scene.edited_path);
    const frameMime = mimeFromPath(scene.edited_path);

    const motionDesc = scene._analysis?.character_positions
      ? scene._analysis.character_positions.map(c => c.action).filter(Boolean).join(", ")
      : "subtle natural motion";

    const prompt = `${stylePrompt}. ${motionDesc}. Cinematic, smooth movement, consistent characters. ${scene.edit_instructions || ""}`.trim();

    try {
      let operation = await genai.models.generateVideos({
        model: "veo-3.1",
        request: {
          prompt,
          image: { imageBytes: frameB64, mimeType: frameMime },
          videoConfig: {
            aspectRatio: "16:9",
            numberOfVideos: 1,
            durationSeconds: duration,
            personGeneration: "allow_all",
          },
        },
      });

      process.stdout.write(`    Generating`);
      while (!operation.done) {
        await new Promise(r => setTimeout(r, 10000));
        operation = await genai.operations.get({ operationName: operation.name });
        process.stdout.write(".");
      }
      console.log();

      if (operation.response?.generatedVideos?.length > 0) {
        const video = operation.response.generatedVideos[0];
        const outPath = path.join(ROOT, DIRS.videos, `clip_${String(scene.index).padStart(4, "0")}.mp4`);

        const videoData = await genai.files.download({ fileId: video.video.uri.split("/").pop() });
        const chunks = [];
        for await (const chunk of videoData) chunks.push(chunk);
        fs.writeFileSync(outPath, Buffer.concat(chunks));

        // If scene has generated audio, merge it
        if (scene.audio_path && fs.existsSync(scene.audio_path)) {
          const withAudio = outPath.replace(".mp4", "_audio.mp4");
          execSync(
            `ffmpeg -y -i "${outPath}" -i "${scene.audio_path}" -c:v copy -c:a aac -map 0:v:0 -map 1:a:0 -shortest "${withAudio}"`,
            { stdio: "pipe" }
          );
          fs.renameSync(withAudio, outPath);
          console.log(`    ✓ Video + dialogue audio merged`);
        } else {
          console.log(`    ✓ Video saved`);
        }

        scene.video_path = outPath;
        scene.status = "video_generated";
      } else {
        console.log(`    ⚠ No video generated`);
      }
    } catch (err) {
      console.error(`    ✗ Error: ${err.message}`);
    }

    saveProject(project);
    await new Promise(r => setTimeout(r, 5000));
  }

  return project;
}

// ── Final concatenation ─────────────────────────────────────────────────────
async function stepConcatenate(project) {
  const videoScenes = project.scenes.filter(s => s.video_path && fs.existsSync(s.video_path));
  if (!videoScenes.length) {
    console.log("❌ No video clips to concatenate.");
    return project;
  }

  console.log(`\n🔗 Concatenating ${videoScenes.length} clips...`);

  const listFile = path.join(ROOT, DIRS.output, "concat_list.txt");
  const listContent = videoScenes
    .sort((a, b) => a.index - b.index)
    .map(c => `file '${c.video_path}'`)
    .join("\n");
  fs.writeFileSync(listFile, listContent);

  const outputPath = path.join(ROOT, DIRS.output, `final_${Date.now()}.mp4`);
  execSync(`ffmpeg -y -f concat -safe 0 -i "${listFile}" -c copy "${outputPath}"`, { stdio: "inherit" });

  console.log(`\n✓ Final video: ${outputPath}`);
  execSync(`open "${path.join(ROOT, DIRS.output)}"`);
  return project;
}

// ── Main menu ───────────────────────────────────────────────────────────────
async function main() {
  console.log(`
╔══════════════════════════════════════════════════════════════╗
║           CLIP-STRAP v2 — Interactive Video Swapper          ║
║                                                              ║
║  Download → Keyframes → Analyze → Bible → Edit → Veo 3.1    ║
║  + Whisper transcription + ElevenLabs dialogue               ║
╚══════════════════════════════════════════════════════════════╝
`);

  // Check env
  const missing = [];
  if (!process.env.GEMINI_API_KEY) missing.push("GEMINI_API_KEY");
  if (!process.env.ANTHROPIC_API_KEY) missing.push("ANTHROPIC_API_KEY");
  if (missing.length) {
    console.log(`⚠ Missing env vars: ${missing.join(", ")}`);
    console.log("  Some features will be unavailable.\n");
  }

  ensureDirs();
  let project = loadProject();

  while (true) {
    printHeader("MAIN MENU");
    const sceneCount = project.scenes.length;
    const editedCount = project.scenes.filter(s => s.status === "edited").length;
    const videoCount = project.scenes.filter(s => s.video_path).length;
    const charCount = Object.keys(project.characters).length;

    console.log(`  Project: ${project.video_path ? path.basename(project.video_path) : "(no video)"}`);
    console.log(`  Scenes: ${sceneCount} extracted, ${editedCount} edited, ${videoCount} with video`);
    console.log(`  Characters: ${charCount} defined`);
    console.log(`  Visual Bible: ${project.visual_bible.style || "(not set)"}`);
    console.log();

    printMenu([
      "Download YouTube clip",
      "Extract keyframes (scene detection)",
      "Transcribe dialogue (Whisper)",
      "Visual Bible (style, universe, mood)",
      "Character Manager (detect, identify, swap targets)",
      "Scene Editor (per-scene analysis & edit instructions)",
      "Generate dialogue audio (ElevenLabs)",
      "Execute: Edit all frames (Nano Banana 2)",
      "Execute: Generate video clips (Veo 3.1)",
      "Concatenate final video",
      "Run full pipeline (steps 8→9→10)",
    ]);

    const choice = await ask("\nChoice: ");

    switch (choice) {
      case "0":
        saveProject(project);
        console.log("\n✓ Project saved. Bye!");
        rl.close();
        process.exit(0);
      case "1": project = await stepDownload(project); break;
      case "2": project = await stepExtractKeyframes(project); break;
      case "3": project = await stepTranscribe(project); break;
      case "4": project = await stepVisualBible(project); break;
      case "5": project = await stepCharacters(project); break;
      case "6": project = await stepSceneEditor(project); break;
      case "7": project = await stepGenerateAudio(project); break;
      case "8": project = await stepEditFrames(project); break;
      case "9": project = await stepGenerateVideos(project); break;
      case "10": project = await stepConcatenate(project); break;
      case "11":
        project = await stepEditFrames(project);
        project = await stepGenerateVideos(project);
        project = await stepConcatenate(project);
        break;
      default:
        console.log("Invalid choice.");
    }
  }
}

main().catch(err => {
  console.error("Fatal:", err);
  process.exit(1);
});
