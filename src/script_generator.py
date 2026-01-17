"""
Script generator module for building final dubbing script JSON.

This module combines transcription data with translations to produce
the final structured output for Phase 2 (TTS generation).
"""

import json
from datetime import datetime
from typing import Optional


class ScriptGenerator:
    """Generates final dubbing script from translated dialogues."""
    
    def __init__(self, include_word_alignments: bool = True):
        """
        Initialize the script generator.
        
        Args:
            include_word_alignments: Whether to include word-level timing
        """
        self.include_word_alignments = include_word_alignments
    
    def generate_script(
        self,
        transcription: dict,
        translated_dialogues: list,
        episode_id: Optional[str] = None
    ) -> dict:
        """
        Generate the final dubbing script.
        
        Args:
            transcription: Original transcription from Colab
            translated_dialogues: Dialogues with translations added
            episode_id: Optional episode identifier
            
        Returns:
            Complete dubbing script dictionary
        """
        # Extract or generate episode ID
        if not episode_id:
            source_file = transcription.get("metadata", {}).get("source_file", "unknown")
            episode_id = source_file.rsplit(".", 1)[0]
        
        # Build speaker to character mapping (placeholder)
        speakers = transcription.get("speakers", [])
        character_map = {
            speaker: f"Character_{i+1}"
            for i, speaker in enumerate(speakers)
        }
        
        # Build final script
        script = {
            "metadata": {
                "episode_id": episode_id,
                "generated_at": datetime.now().isoformat(),
                "source_file": transcription.get("metadata", {}).get("source_file"),
                "source_language": "ja",
                "target_language": "en",
                "total_dialogues": len(translated_dialogues),
                "total_speakers": len(speakers)
            },
            "characters": [
                {
                    "speaker_id": speaker,
                    "character_name": character_map[speaker],
                    "voice_profile": None  # To be filled in Phase 2
                }
                for speaker in speakers
            ],
            "dialogues": []
        }
        
        # Process each dialogue
        for dialogue in translated_dialogues:
            script_dialogue = {
                "dialog_id": dialogue["dialog_id"],
                "speaker": dialogue["speaker"],
                "character": character_map.get(dialogue["speaker"], "Unknown"),
                "timing": {
                    "start": dialogue["start"],
                    "end": dialogue["end"],
                    "duration_ms": dialogue["duration_ms"]
                },
                "text": {
                    "japanese": dialogue["jp_text"],
                    "english_raw": dialogue.get("translation_raw", ""),
                    "english_dubbed": dialogue.get("translation_dubbed", "")
                },
                "emotion": dialogue.get("emotion", "neutral"),
                "confidence": dialogue.get("translation_confidence", 0.5)
            }
            
            # Add word alignments if enabled
            if self.include_word_alignments and "words" in dialogue:
                script_dialogue["word_alignments"] = dialogue["words"]
            
            # Add translation notes if present
            if dialogue.get("translation_notes"):
                script_dialogue["notes"] = dialogue["translation_notes"]
            
            script["dialogues"].append(script_dialogue)
        
        return script
    
    def save_script(self, script: dict, filepath: str) -> None:
        """
        Save the dubbing script to a JSON file.
        
        Args:
            script: The dubbing script dictionary
            filepath: Output file path
        """
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(script, f, indent=2, ensure_ascii=False)
    
    def get_summary(self, script: dict) -> str:
        """
        Get a human-readable summary of the script.
        
        Args:
            script: The dubbing script dictionary
            
        Returns:
            Summary string
        """
        meta = script["metadata"]
        
        # Calculate total duration
        dialogues = script["dialogues"]
        if dialogues:
            total_duration = dialogues[-1]["timing"]["end"] - dialogues[0]["timing"]["start"]
        else:
            total_duration = 0
        
        # Count emotions
        emotions = {}
        for d in dialogues:
            emotion = d.get("emotion", "neutral")
            emotions[emotion] = emotions.get(emotion, 0) + 1
        
        summary = f"""
╔══════════════════════════════════════════════════════════════╗
║                    DUBBING SCRIPT SUMMARY                     ║
╠══════════════════════════════════════════════════════════════╣
║  Episode ID:     {meta['episode_id']:<43} ║
║  Source File:    {str(meta.get('source_file', 'N/A'))[:43]:<43} ║
║  Total Duration: {total_duration:.1f} seconds{' ':<33} ║
║  Total Lines:    {meta['total_dialogues']:<43} ║
║  Speakers:       {meta['total_speakers']:<43} ║
╠══════════════════════════════════════════════════════════════╣
║  EMOTION BREAKDOWN:                                          ║"""
        
        for emotion, count in sorted(emotions.items(), key=lambda x: -x[1]):
            percentage = (count / len(dialogues)) * 100
            bar = "█" * int(percentage / 5) + "░" * (20 - int(percentage / 5))
            summary += f"\n║  {emotion:<12} {bar} {percentage:>5.1f}%{' ':<12} ║"
        
        summary += """
╚══════════════════════════════════════════════════════════════╝"""
        
        return summary
