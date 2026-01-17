"""
Grammar-based dialogue reconstruction for WhisperX output.

This module fixes over-segmentation by merging dialogue fragments based on
Japanese grammar rules, speaker continuity, and timing heuristics.
"""

import json
import argparse
from typing import List, Dict, Any
from collections import Counter


class JapaneseGrammarRules:
    """Japanese grammar rules for dialogue segmentation."""
    
    # Absolute sentence boundaries - ALWAYS split after these
    ABSOLUTE_BOUNDARIES = {
        '。', '？', '！', '！？', '…', '――', '——'
    }
    
    # Strong sentence endings - split after these if pause exists
    STRONG_ENDINGS = {
        'だ', 'です', 'ます', 'だった', 'でした',
        'だな', 'だよ', 'ですよ', 'ますよ', 'だぞ',
        'だろ', 'だろう', 'でしょう',
        'か', 'かい', 'かな', 'かね',
        'わ', 'わよ', 'の', 'のよ',
        'んだ', 'んだよ'
    }
    
    # Emotional/spoken endings (anime-specific)
    EMOTIONAL_ENDINGS = {
        'な', 'ね', 'よ', 'ぞ', 'さ', 'ぜ',
        'だな', 'だよ', 'だぞ', 'だぜ',
        'か', 'かよ', 'かな'
    }
    
    # MUST merge - these should NEVER end a sentence
    PARTICLES = {
        'は', 'が', 'を', 'に', 'で', 'と', 'も', 'や', 'の', 'へ', 'まで', 'から', 'より'
    }
    
    CONNECTORS = {
        'て', 'で', 'けど', 'けれど', 'から', 'ので', 'し', 'ながら', 'ばかり'
    }
    
    QUOTING = {
        'の', 'って', 'という', 'とか'
    }
    
    # Broken kana (almost always ASR shards)
    BROKEN_KANA = {
        'あ', 'っ', 'ー', 'ん', 'な', 'さ', 'か', 'よ'
    }
    
    @classmethod
    def should_force_merge(cls, text: str) -> bool:
        """Check if text ending requires forced merge."""
        if not text:
            return True
        
        # Single character is almost always broken
        if len(text) == 1:
            return True
        
        # Check if ends with particles/connectors
        for particle in cls.PARTICLES:
            if text.endswith(particle):
                return True
        
        for connector in cls.CONNECTORS:
            if text.endswith(connector):
                return True
        
        for quote in cls.QUOTING:
            if text.endswith(quote):
                return True
        
        return False
    
    @classmethod
    def should_force_split(cls, text: str) -> bool:
        """Check if text ending requires forced split."""
        if not text:
            return False
        
        # Absolute boundaries always split
        for boundary in cls.ABSOLUTE_BOUNDARIES:
            if text.endswith(boundary):
                return True
        
        return False
    
    @classmethod
    def is_strong_ending(cls, text: str) -> bool:
        """Check if text has strong sentence ending."""
        if not text:
            return False
        
        for ending in cls.STRONG_ENDINGS:
            if text.endswith(ending):
                return True
        
        for ending in cls.EMOTIONAL_ENDINGS:
            if text.endswith(ending):
                return True
        
        return False


class DialogueRebuilder:
    """Rebuilds proper dialogue lines from over-segmented WhisperX output."""
    
    def __init__(self, max_pause_ms: int = 1300, min_pause_for_split: int = 400):
        """
        Initialize the dialogue rebuilder.
        
        Args:
            max_pause_ms: Maximum pause before forcing split (default 1.3s)
            min_pause_for_split: Minimum pause to consider for grammar-based split
        """
        self.max_pause_ms = max_pause_ms
        self.min_pause_for_split = min_pause_for_split
        self.grammar = JapaneseGrammarRules()
    
    def rebuild(self, transcription: Dict[str, Any]) -> Dict[str, Any]:
        """
        Rebuild dialogues using grammar-based merging.
        
        Args:
            transcription: Original transcription with over-segmented dialogues
            
        Returns:
            New transcription with properly merged dialogues
        """
        original_dialogues = transcription.get('dialogues', [])
        
        if not original_dialogues:
            return transcription
        
        print(f"\n📊 Original: {len(original_dialogues)} dialogues")
        print(f"   UNKNOWN speakers: {sum(1 for d in original_dialogues if d['speaker'] == 'UNKNOWN')}")
        
        # Rebuild dialogues
        rebuilt = self._merge_dialogues(original_dialogues)
        
        print(f"\n✅ Rebuilt: {len(rebuilt)} dialogues")
        print(f"   UNKNOWN speakers: {sum(1 for d in rebuilt if d['speaker'] == 'UNKNOWN')}")
        print(f"   Reduction: {len(original_dialogues) - len(rebuilt)} dialogues merged")
        
        # Update transcription
        new_transcription = transcription.copy()
        new_transcription['dialogues'] = rebuilt
        new_transcription['total_dialogues'] = len(rebuilt)
        
        return new_transcription
    
    def _merge_dialogues(self, dialogues: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Merge dialogues based on grammar rules."""
        if not dialogues:
            return []
        
        rebuilt = []
        current_merge = [dialogues[0]]
        
        for i in range(1, len(dialogues)):
            prev = dialogues[i - 1]
            curr = dialogues[i]
            
            if self._should_split(prev, curr):
                # Finalize current merge group
                rebuilt.append(self._create_merged_dialogue(current_merge, len(rebuilt)))
                current_merge = [curr]
            else:
                # Continue merging
                current_merge.append(curr)
        
        # Don't forget last group
        if current_merge:
            rebuilt.append(self._create_merged_dialogue(current_merge, len(rebuilt)))
        
        return rebuilt
    
    def _should_split(self, prev: Dict[str, Any], curr: Dict[str, Any]) -> bool:
        """Determine if we should split between two dialogues."""
        prev_text = prev.get('text', '').strip()
        curr_text = curr.get('text', '').strip()
        pause_ms = (curr['start'] - prev['end']) * 1000
        prev_duration_ms = prev.get('duration_ms', 0)
        curr_duration_ms = curr.get('duration_ms', 0)
        
        # VERY strict fragment detection - only absolute broken fragments
        # Single character OR very short duration (<100ms)
        is_prev_broken = prev_duration_ms < 100 or len(prev_text) == 1
        is_curr_broken = curr_duration_ms < 100 or len(curr_text) == 1
        
        # Rule 1: Absolute boundary → ALWAYS SPLIT
        if self.grammar.should_force_split(prev_text):
            return True
        
        # Rule 2: MUST merge (particles/connectors at end) → FORCE MERGE
        # This is for grammatically incomplete endings
        if self.grammar.should_force_merge(prev_text):
            return False
        
        # Rule 3: Speaker changed → ALWAYS SPLIT (unless curr is single broken char)
        if prev['speaker'] != curr['speaker']:
            # Only merge if current is truly broken (single char fragment)
            if is_curr_broken and len(curr_text) == 1:
                return False
            else:
                return True
        
        # Rule 4: Same speaker
        # Respect original pause threshold (400ms)
        if pause_ms >= self.min_pause_for_split:
            return True
        
        # Short pause (<400ms) - only merge if prev is broken fragment
        if is_prev_broken:
            return False
        
        # Default: SPLIT (be maximally conservative)
        return True
    
    def _create_merged_dialogue(self, dialogues: List[Dict[str, Any]], index: int) -> Dict[str, Any]:
        """Create a single dialogue from merged fragments."""
        # Concatenate text
        text = ''.join(d.get('text', '') for d in dialogues)
        
        # Get majority speaker
        speakers = [d['speaker'] for d in dialogues if d['speaker'] != 'UNKNOWN']
        if speakers:
            speaker = Counter(speakers).most_common(1)[0][0]
        else:
            # All UNKNOWN, keep it
            speaker = 'UNKNOWN'
        
        # Timing
        start = dialogues[0]['start']
        end = dialogues[-1]['end']
        duration_ms = int((end - start) * 1000)
        
        return {
            'id': index,
            'speaker': speaker,
            'start': start,
            'end': end,
            'duration_ms': duration_ms,
            'text': text
        }


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Rebuild WhisperX dialogues using Japanese grammar rules'
    )
    parser.add_argument(
        'input',
        help='Input transcription JSON file'
    )
    parser.add_argument(
        '-o', '--output',
        default=None,
        help='Output file (default: input_rebuilt.json)'
    )
    parser.add_argument(
        '--max-pause',
        type=int,
        default=1300,
        help='Max pause in ms before forcing split (default: 1300)'
    )
    
    args = parser.parse_args()
    
    # Load transcription
    print(f"📂 Loading {args.input}...")
    with open(args.input, 'r', encoding='utf-8') as f:
        transcription = json.load(f)
    
    # Rebuild
    rebuilder = DialogueRebuilder(max_pause_ms=args.max_pause)
    rebuilt = rebuilder.rebuild(transcription)
    
    # Save
    output_path = args.output or args.input.replace('.json', '_rebuilt.json')
    print(f"\n💾 Saving to {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(rebuilt, f, indent=2, ensure_ascii=False)
    
    print("\n✅ Done!")
    
    # Show sample
    print("\n📋 Sample dialogues (first 5):")
    for d in rebuilt['dialogues'][:5]:
        print(f"   [{d['speaker']}] {d['start']:.1f}s-{d['end']:.1f}s: {d['text'][:60]}{'...' if len(d['text'])>60 else ''}")


if __name__ == '__main__':
    main()
