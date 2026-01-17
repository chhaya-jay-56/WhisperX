"""
LLM-powered translation module for lip-sync aware dubbing.

This module uses Google Gemini to:
1. Translate Japanese text to English
2. Adapt the translation to match original duration
3. Consider lip-flap patterns for natural dubbing
"""

import json
import google.generativeai as genai
from typing import Optional
from tqdm import tqdm


class DubbingTranslator:
    """Translates Japanese dialogue to lip-sync-aware English."""
    
    def __init__(self, api_key: str, model_name: str = "gemini-1.5-flash"):
        """
        Initialize the translator.
        
        Args:
            api_key: Google Gemini API key
            model_name: Gemini model to use
        """
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)
        self.model_name = model_name
        
    def translate_dialogue(
        self,
        jp_text: str,
        duration_ms: int,
        speaker: str = "UNKNOWN",
        context: Optional[str] = None,
        num_candidates: int = 3,
        temperature: float = 0.7
    ) -> dict:
        """
        Translate a single dialogue line with lip-sync awareness.
        
        Args:
            jp_text: Japanese text to translate
            duration_ms: Target duration in milliseconds
            speaker: Speaker identifier for context
            context: Previous dialogue for context
            num_candidates: Number of translation candidates
            temperature: LLM temperature setting
            
        Returns:
            Dictionary with translation results
        """
        # Build the prompt
        prompt = self._build_translation_prompt(
            jp_text=jp_text,
            duration_ms=duration_ms,
            speaker=speaker,
            context=context,
            num_candidates=num_candidates
        )
        
        # Generate response
        response = self.model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=temperature,
                response_mime_type="application/json"
            )
        )
        
        # Parse response
        try:
            result = json.loads(response.text)
        except json.JSONDecodeError:
            # Fallback if JSON parsing fails
            result = {
                "raw_translation": response.text.strip(),
                "dubbed_translation": response.text.strip(),
                "emotion": "neutral",
                "confidence": 0.5
            }
            
        return result
    
    def _build_translation_prompt(
        self,
        jp_text: str,
        duration_ms: int,
        speaker: str,
        context: Optional[str],
        num_candidates: int
    ) -> str:
        """Build the translation prompt for Gemini."""
        
        context_section = ""
        if context:
            context_section = f"\nPrevious dialogue for context:\n{context}\n"
        
        prompt = f"""You are an expert anime dubbing translator. Translate this Japanese dialogue to English for dubbing.

CRITICAL REQUIREMENTS:
1. The English translation must be speakable within {duration_ms}ms (approximately {duration_ms/150:.0f} syllables)
2. Match the emotional tone and intensity of the original
3. Use natural English that sounds good when spoken aloud
4. Consider mouth movements - use similar bilabial sounds (M, B, P) where the Japanese has them
5. Avoid overly complex or literary phrasing - this is spoken dialogue

Japanese text: {jp_text}
Speaker: {speaker}
Target duration: {duration_ms}ms
{context_section}

Respond with a JSON object containing:
{{
    "raw_translation": "literal accurate translation",
    "dubbed_translation": "adapted version for dubbing that fits the duration",
    "emotion": "detected emotion (excited/angry/sad/calm/surprised/neutral)",
    "confidence": 0.0-1.0 score for how well the dubbed version fits,
    "notes": "any important notes about the adaptation"
}}

Generate the best dubbed translation that balances meaning preservation with speakability."""
        
        return prompt
    
    def translate_dialogues(
        self,
        dialogues: list,
        num_candidates: int = 3,
        temperature: float = 0.7,
        show_progress: bool = True
    ) -> list:
        """
        Translate multiple dialogues.
        
        Args:
            dialogues: List of dialogue dictionaries from transcription
            num_candidates: Number of candidates per translation
            temperature: LLM temperature
            show_progress: Show progress bar
            
        Returns:
            List of dialogues with translations added
        """
        translated = []
        context_window = []
        
        iterator = tqdm(dialogues, desc="Translating") if show_progress else dialogues
        
        for dialogue in iterator:
            # Build context from recent dialogues
            context = None
            if context_window:
                context = "\n".join([
                    f"{d['speaker']}: {d['jp_text']}"
                    for d in context_window[-3:]  # Last 3 lines for context
                ])
            
            # Translate
            result = self.translate_dialogue(
                jp_text=dialogue["jp_text"],
                duration_ms=dialogue["duration_ms"],
                speaker=dialogue.get("speaker", "UNKNOWN"),
                context=context,
                num_candidates=num_candidates,
                temperature=temperature
            )
            
            # Merge results into dialogue
            translated_dialogue = dialogue.copy()
            translated_dialogue["translation_raw"] = result.get("raw_translation", "")
            translated_dialogue["translation_dubbed"] = result.get("dubbed_translation", "")
            translated_dialogue["emotion"] = result.get("emotion", "neutral")
            translated_dialogue["translation_confidence"] = result.get("confidence", 0.5)
            translated_dialogue["translation_notes"] = result.get("notes", "")
            
            translated.append(translated_dialogue)
            
            # Update context window
            context_window.append(dialogue)
            if len(context_window) > 5:
                context_window.pop(0)
        
        return translated


def load_transcription(filepath: str) -> dict:
    """Load transcription JSON from Colab output."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)
