# 🎬 AI Dubbing Pipeline - Phase 1

A hybrid Colab + Local pipeline for generating dubbing-ready scripts from Japanese video/audio.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    GOOGLE COLAB (GPU)                       │
│   Video → FFmpeg → WhisperX (ASR) → Pyannote (Diarization)  │
│                         ↓                                    │
│                  transcription.json                          │
└─────────────────────────────────────────────────────────────┘
                          ↓ download
┌─────────────────────────────────────────────────────────────┐
│                    LOCAL (Your PC)                          │
│   transcription.json → Gemini Translation → Final Script    │
│                         ↓                                    │
│                  dubbing_script.json                         │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

### Step 1: Run Colab Notebook

1. Open `dubbing_phase1_colab.ipynb` in Google Colab
2. Change runtime to GPU (Runtime → Change runtime type → GPU)
3. Get your [HuggingFace token](https://huggingface.co/settings/tokens)
4. Accept model agreements:
   - [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
   - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
5. Run all cells, upload your video
6. Download `transcription.json`

### Step 2: Run Local Translation

1. Get your [Gemini API key](https://aistudio.google.com/apikey)
2. Add it to `config.yaml`:
   ```yaml
   gemini:
     api_key: "your-api-key-here"
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the pipeline:
   ```bash
   python main.py --input transcription.json
   ```

## Output

The final `dubbing_script.json` contains:
- Word-level timestamps for each dialogue
- Speaker identification
- Japanese original text
- Lip-sync-aware English translation
- Emotion tags
- Duration budgets for TTS generation

## Project Structure

```
WhisperX/
├── dubbing_phase1_colab.ipynb  # Colab notebook (run on GPU)
├── main.py                      # Local CLI entry point
├── config.yaml                  # Configuration (API keys)
├── requirements.txt             # Local dependencies
├── src/
│   ├── translator.py           # Gemini translation module
│   └── script_generator.py     # Final JSON builder
└── output/                      # Generated scripts
```

## Next Steps (Phase 2)

Once you have `dubbing_script.json`, Phase 2 will:
1. Clone character voices from reference audio
2. Generate TTS for each line with emotion control
3. Apply lip-sync timing adjustments
