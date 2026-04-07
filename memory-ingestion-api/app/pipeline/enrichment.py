from __future__ import annotations

import re
import logging
from dataclasses import dataclass

import spacy
from textblob import TextBlob

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────
@dataclass
class EnrichedMemory:
    emotion: str
    tags: list[str]
    intensity: int       # 1-10
    entities: list[str]
    summary: str
    sentiment: str       # positive | negative | neutral


# ─────────────────────────────────────────────
# EnrichmentLayer
# ─────────────────────────────────────────────
class EnrichmentLayer:

    # ── Emotion keyword lexicon ────────────────
    EMOTION_LEXICON: dict[str, list[str]] = {
        "anxiety":    ["anxious", "anxiety", "worried", "nervous", "uneasy",
                       "stressed", "panic", "dread", "apprehensive", "tense"],
        "sadness":    ["sad", "depressed", "unhappy", "miserable", "grief",
                       "heartbroken", "tearful", "cry", "cried", "sorrow", "despair"],
        "anger":      ["angry", "furious", "rage", "annoyed", "irritated",
                       "frustrated", "mad", "hate", "resentful", "bitter"],
        "joy":        ["happy", "joyful", "excited", "elated", "thrilled",
                       "glad", "cheerful", "wonderful", "great", "amazing", "love"],
        "fear":       ["scared", "afraid", "fearful", "terrified", "frightened",
                       "horror", "dread", "phobia"],
        "loneliness": ["lonely", "alone", "isolated", "abandoned",
                       "excluded", "disconnected", "unwanted"],
        "guilt":      ["guilty", "ashamed", "regret", "regretful",
                       "sorry", "remorse", "blame"],
        "hope":       ["hopeful", "optimistic", "looking forward",
                       "excited about", "can't wait", "better days"],
        "calm":       ["calm", "peaceful", "relaxed", "serene",
                       "content", "tranquil", "okay", "fine", "settled"],
    }

    BOOSTERS: dict[str, float] = {
        "extremely": 2, "incredibly": 2, "deeply": 2, "absolutely": 2,
        "very": 1,      "really": 1,     "so": 1,     "totally": 1,
        "quite": 0.5,   "somewhat": -0.5, "slightly": -1, "a bit": -0.5,
    }

    TAG_CLUSTERS: dict[str, list[str]] = {
        "relationship":  ["she", "he", "they", "girlfriend", "boyfriend", "partner",
                          "wife", "husband", "friend", "reply", "message", "date",
                          "love", "breakup", "couple", "relationship"],
        "family":        ["mom", "dad", "mother", "father", "sister", "brother",
                          "parent", "family", "home", "sibling"],
        "work":          ["job", "work", "office", "boss", "career", "meeting",
                          "deadline", "project", "colleague", "salary", "promotion"],
        "health":        ["gym", "workout", "exercise", "run", "sleep", "tired",
                          "sick", "doctor", "medicine", "pain", "body", "fitness"],
        "social":        ["party", "friends", "hangout", "conversation", "talk",
                          "chat", "meet", "gathering", "event"],
        "self-growth":   ["learn", "improve", "goal", "habit", "discipline",
                          "growth", "progress", "achievement", "skill"],
        "finance":       ["money", "salary", "rent", "debt", "bills",
                          "savings", "invest", "budget", "finance"],
        "mental-health": ["therapy", "therapist", "anxiety", "depression",
                          "stress", "burnout", "trauma", "mental", "counselor"],
    }

    def __init__(self) -> None:
        log.info("loading_spacy_model", extra={"model": "en_core_web_sm"})
        self._nlp = spacy.load("en_core_web_sm")
        log.info("spacy_ready")

    def enrich(self, text: str, memory_type: str) -> EnrichedMemory:
        text_lower = text.lower()
        blob = TextBlob(text)
        doc = self._nlp(text)

        enriched = EnrichedMemory(
            emotion=self._detect_emotion(text_lower),
            sentiment=self._detect_sentiment(blob),
            intensity=self._compute_intensity(text_lower, blob),
            entities=self._extract_entities(doc),
            tags=self._detect_tags(text_lower, memory_type),
            summary=self._summarize(text),
        )
        log.info(
            "enrichment_complete",
            extra={
                "emotion": enriched.emotion,
                "sentiment": enriched.sentiment,
                "intensity": enriched.intensity,
                "tags": enriched.tags,
            },
        )
        return enriched

    # ── Private helpers ────────────────────────

    def _detect_emotion(self, text_lower: str) -> str:
        scores = {e: 0 for e in self.EMOTION_LEXICON}
        for emotion, keywords in self.EMOTION_LEXICON.items():
            for kw in keywords:
                if kw in text_lower:
                    scores[emotion] += 1
        top = max(scores, key=scores.get)
        return top if scores[top] > 0 else "neutral"

    def _detect_sentiment(self, blob: TextBlob) -> str:
        p = blob.sentiment.polarity
        if p > 0.1:
            return "positive"
        if p < -0.1:
            return "negative"
        return "neutral"

    def _compute_intensity(self, text_lower: str, blob: TextBlob) -> int:
        base = 5
        boost = 0.0
        for word, val in self.BOOSTERS.items():
            if word in text_lower:
                boost += val
        boost += text_lower.count("!") * 0.5
        boost += (blob.sentiment.subjectivity - 0.5) * 2
        return max(1, min(10, int(round(base + boost))))

    def _extract_entities(self, doc) -> list[str]:
        allowed = {"PERSON", "ORG", "GPE", "PRODUCT", "EVENT"}
        seen: set[str] = set()
        entities: list[str] = []
        for ent in doc.ents:
            if ent.label_ in allowed and ent.text.lower() not in seen:
                seen.add(ent.text.lower())
                entities.append(ent.text)
        return entities

    def _detect_tags(self, text_lower: str, memory_type: str) -> list[str]:
        matched = [
            tag for tag, kws in self.TAG_CLUSTERS.items()
            if any(kw in text_lower for kw in kws)
        ]
        if memory_type not in matched:
            matched.insert(0, memory_type)
        return matched[:4]

    def _summarize(self, text: str) -> str:
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        first = sentences[0].strip() if sentences else text
        return first[:117] + "..." if len(first) > 120 else first
