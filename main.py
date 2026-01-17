"""
AI Dubbing Pipeline - Phase 1: Script Generation

CLI tool to process Colab transcription output and generate
a complete dubbing-ready script with translations.

Usage:
    python main.py --input transcription.json --output dubbing_script.json
"""

import argparse
import os
import sys
import yaml
from pathlib import Path

from src.translator import DubbingTranslator, load_transcription
from src.script_generator import ScriptGenerator


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    if not os.path.exists(config_path):
        print(f"⚠️  Config file not found: {config_path}")
        print("   Using default settings. Create config.yaml with your API key.")
        return {}
    
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_api_key(config: dict) -> str:
    """Get Gemini API key from config or environment."""
    # Try config file first
    api_key = config.get("gemini", {}).get("api_key", "")
    
    # Fall back to environment variable
    if not api_key:
        api_key = os.environ.get("GEMINI_API_KEY", "")
    
    # Prompt user if still not found
    if not api_key:
        print("🔑 Gemini API key not found in config or environment.")
        api_key = input("   Enter your Gemini API key: ").strip()
    
    return api_key


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="AI Dubbing Pipeline - Phase 1: Script Generation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python main.py --input transcription.json
    python main.py --input transcription.json --output my_script.json
    python main.py --input transcription.json --episode-id S01E01
        """
    )
    
    parser.add_argument(
        "-i", "--input",
        required=True,
        help="Path to transcription.json from Colab"
    )
    
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output path for dubbing script (default: output/dubbing_script.json)"
    )
    
    parser.add_argument(
        "-e", "--episode-id",
        default=None,
        help="Episode identifier (default: derived from input filename)"
    )
    
    parser.add_argument(
        "-c", "--config",
        default="config.yaml",
        help="Path to config file (default: config.yaml)"
    )
    
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bar"
    )
    
    args = parser.parse_args()
    
    # Banner
    print("""
╔═══════════════════════════════════════════════════════════════╗
║           🎬 AI DUBBING PIPELINE - PHASE 1                    ║
║              Script Generation & Translation                  ║
╚═══════════════════════════════════════════════════════════════╝
    """)
    
    # Load config
    print("📂 Loading configuration...")
    config = load_config(args.config)
    
    # Check input file
    if not os.path.exists(args.input):
        print(f"❌ Input file not found: {args.input}")
        sys.exit(1)
    
    # Get API key
    api_key = get_api_key(config)
    if not api_key:
        print("❌ No API key provided. Exiting.")
        sys.exit(1)
    
    # Load transcription
    print(f"📄 Loading transcription: {args.input}")
    transcription = load_transcription(args.input)
    
    dialogues = transcription.get("dialogues", [])
    speakers = transcription.get("speakers", [])
    
    print(f"   Found {len(dialogues)} dialogues from {len(speakers)} speakers")
    
    # Initialize translator
    print("🔌 Initializing Gemini translator...")
    model_name = config.get("gemini", {}).get("model", "gemini-1.5-flash")
    translator = DubbingTranslator(api_key=api_key, model_name=model_name)
    print(f"   Using model: {model_name}")
    
    # Translate dialogues
    print("\n🌐 Translating dialogues...")
    translation_config = config.get("translation", {})
    
    translated_dialogues = translator.translate_dialogues(
        dialogues=dialogues,
        num_candidates=translation_config.get("num_candidates", 3),
        temperature=translation_config.get("temperature", 0.7),
        show_progress=not args.no_progress
    )
    
    # Generate script
    print("\n📝 Generating dubbing script...")
    output_config = config.get("output", {})
    generator = ScriptGenerator(
        include_word_alignments=output_config.get("include_word_alignments", True)
    )
    
    script = generator.generate_script(
        transcription=transcription,
        translated_dialogues=translated_dialogues,
        episode_id=args.episode_id
    )
    
    # Determine output path
    if args.output:
        output_path = args.output
    else:
        output_dir = output_config.get("directory", "output")
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "dubbing_script.json")
    
    # Ensure output directory exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Save script
    generator.save_script(script, output_path)
    print(f"\n✅ Saved dubbing script to: {output_path}")
    
    # Print summary
    print(generator.get_summary(script))
    
    # Sample output
    print("\n📋 Sample dialogue (first entry):")
    if script["dialogues"]:
        sample = script["dialogues"][0]
        print(f"   Speaker:  {sample['speaker']} ({sample['character']})")
        print(f"   Time:     {sample['timing']['start']:.2f}s - {sample['timing']['end']:.2f}s")
        print(f"   Japanese: {sample['text']['japanese']}")
        print(f"   English:  {sample['text']['english_dubbed']}")
        print(f"   Emotion:  {sample['emotion']}")
    
    print("\n🎉 Phase 1 complete! Ready for Phase 2 (TTS Generation).")


if __name__ == "__main__":
    main()
