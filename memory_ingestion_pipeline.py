"""
╔══════════════════════════════════════════════════════════════════╗
║      MEMORY INGESTION PIPELINE — 100% Local, No API Keys        ║
║   Validation → Preprocessing → Enrichment → Chunking →          ║
║   Embedding → Storage → Indexing                                 ║
╚══════════════════════════════════════════════════════════════════╝

SETUP (run this cell first in Colab):
    !pip install sentence-transformers chromadb pydantic spacy textblob symspellpy
    !python -m spacy download en_core_web_sm
    !python -m textblob.download_corpora

NO API KEYS REQUIRED — everything runs locally.
"""

# ─────────────────────────────────────────────
# 📦 IMPORTS
# ─────────────────────────────────────────────
import re
import uuid
import json
import time
import hashlib
import logging
from datetime import datetime, timezone
from typing import Optional
from dataclasses import dataclass, asdict

import pkg_resources
from symspellpy import SymSpell
import spacy
import chromadb
from textblob import TextBlob
from pydantic import BaseModel, validator
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────────
# ⚙️ CONFIG
# ─────────────────────────────────────────────
EMBEDDING_MODEL   = "all-MiniLM-L6-v2"   # Free, local, fast (~80MB)
EMBEDDING_VERSION = "v1"
MAX_TEXT_LENGTH   = 5000
MIN_TEXT_LENGTH   = 3
CHUNK_MIN_WORDS   = 5
COLLECTION_NAME   = "memories"

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("MemoryPipeline")


# ─────────────────────────────────────────────
# 🧱 SCHEMA — Step 1: Input Validation Model
# ─────────────────────────────────────────────
class MemoryInput(BaseModel):
    user_id: str
    text: str
    memory_type: str = "general"   # emotion | event | thought | general
    source: str = "manual"         # manual | journal | voice | app
    timestamp: Optional[str] = None

    @validator("text")
    def text_not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("Text cannot be empty")
        return v.strip()

    @validator("user_id")
    def user_id_valid(cls, v):
        if not v or not v.strip():
            raise ValueError("user_id is required")
        return v.strip()


# ─────────────────────────────────────────────
# 🧩 DATACLASSES
# ─────────────────────────────────────────────
@dataclass
class Chunk:
    chunk_id: str
    text: str
    chunk_index: int
    word_count: int

@dataclass
class EnrichedMemory:
    emotion: str
    tags: list
    intensity: int        # 1-10
    entities: list
    summary: str
    sentiment: str        # positive | negative | neutral

@dataclass
class MemoryRecord:
    memory_id: str
    user_id: str
    original_text: str
    clean_text: str
    memory_type: str
    source: str
    timestamp: str
    chunks: list
    enrichment: dict
    embedding_version: str
    created_at: str


# ─────────────────────────────────────────────
# ✅ STEP 2: VALIDATION LAYER
# ─────────────────────────────────────────────
class ValidationLayer:

    def __init__(self):
        self._seen_hashes = set()   # In-memory duplicate detection

    def validate(self, inp: MemoryInput) -> dict:
        errors = []

        if len(inp.text) < MIN_TEXT_LENGTH:
            errors.append(f"Text too short (min {MIN_TEXT_LENGTH} chars)")
        if len(inp.text) > MAX_TEXT_LENGTH:
            errors.append(f"Text too long (max {MAX_TEXT_LENGTH} chars)")

        # Duplicate detection via MD5 hash (user-scoped)
        content_hash = hashlib.md5(f"{inp.user_id}:{inp.text}".encode()).hexdigest()
        if content_hash in self._seen_hashes:
            errors.append("Duplicate memory — same text already ingested")
        else:
            self._seen_hashes.add(content_hash)

        valid_types = {"emotion", "event", "thought", "general"}
        if inp.memory_type not in valid_types:
            errors.append(f"Invalid type '{inp.memory_type}'. Must be one of {valid_types}")

        if errors:
            raise ValueError(f"Validation failed: {'; '.join(errors)}")

        log.info(f"✅ Validation passed for user={inp.user_id}")
        return {"status": "valid", "content_hash": content_hash}


# ─────────────────────────────────────────────
# 🧹 STEP 3: PREPROCESSING LAYER
# ─────────────────────────────────────────────
class PreprocessingLayer:

    def __init__(self):
        # Initialize SymSpell with a max edit distance of 2
        self._sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
        # Load the default English frequency dictionary included with the package
        dictionary_path = pkg_resources.resource_filename(
            "symspellpy", "frequency_dictionary_en_82_765.txt")
        self._sym_spell.load_dictionary(dictionary_path, term_index=0, count_index=1)

    _EMOJI_PATTERN = re.compile(
        "[\U00010000-\U0010ffff"
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F1E0-\U0001F1FF"
        "]+", flags=re.UNICODE
    )

    def preprocess(self, text: str) -> str:
        original = text

        # Remove emojis
        text = self._EMOJI_PATTERN.sub("", text)

        # Collapse repeated punctuation: !!! → !
        text = re.sub(r"([!?.]){2,}", r"\1", text)

        # Remove special characters except basic punctuation
        text = re.sub(r"[^\w\s.,!?'\"-]", " ", text)

        # Collapse whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # Spell Correction via SymSpell (compound lookup handles phrases and joined words)
        suggestions = self._sym_spell.lookup_compound(text, max_edit_distance=2)
        if suggestions:
            text = suggestions[0].term

        text = text.strip("\"'")

        log.info(f"🧹 Preprocessed: '{original[:50]}' → '{text[:50]}'")
        return text


# ─────────────────────────────────────────────
# 🔥 STEP 4: ENRICHMENT LAYER — 100% Local NLP
#    spaCy (NER) + TextBlob (sentiment/polarity)
#    + keyword lexicons (emotion, tags, intensity)
# ─────────────────────────────────────────────
class EnrichmentLayer:

    # ── Emotion keyword lexicon ────────────────
    EMOTION_LEXICON = {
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

    # ── Intensity modifier words ───────────────
    BOOSTERS = {
        "extremely": 2, "incredibly": 2, "deeply": 2, "absolutely": 2,
        "very": 1,      "really": 1,     "so": 1,     "totally": 1,
        "quite": 0.5,   "somewhat": -0.5, "slightly": -1, "a bit": -0.5,
    }

    # ── Topic tag keyword clusters ─────────────
    TAG_CLUSTERS = {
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

    def __init__(self):
        log.info("🔄 Loading spaCy model (en_core_web_sm)...")
        self._nlp = spacy.load("en_core_web_sm")
        log.info("✅ spaCy loaded")

    def enrich(self, text: str, memory_type: str) -> EnrichedMemory:
        text_lower = text.lower()
        blob = TextBlob(text)
        doc  = self._nlp(text)

        emotion   = self._detect_emotion(text_lower)
        sentiment = self._detect_sentiment(blob)
        intensity = self._compute_intensity(text_lower, blob)
        entities  = self._extract_entities(doc)
        tags      = self._detect_tags(text_lower, memory_type)
        summary   = self._summarize(text)

        enriched = EnrichedMemory(
            emotion=emotion,
            tags=tags,
            intensity=intensity,
            entities=entities,
            summary=summary,
            sentiment=sentiment
        )
        log.info(
            f"✨ Enriched → emotion={enriched.emotion}, "
            f"sentiment={enriched.sentiment}, intensity={enriched.intensity}/10, "
            f"entities={enriched.entities}, tags={enriched.tags}"
        )
        return enriched

    def _detect_emotion(self, text_lower: str) -> str:
        """Count keyword matches per emotion, return top hit."""
        scores = {e: 0 for e in self.EMOTION_LEXICON}
        for emotion, keywords in self.EMOTION_LEXICON.items():
            for kw in keywords:
                if kw in text_lower:
                    scores[emotion] += 1
        top = max(scores, key=scores.get)
        return top if scores[top] > 0 else "neutral"

    def _detect_sentiment(self, blob: TextBlob) -> str:
        """TextBlob polarity: >0.1 positive, <-0.1 negative, else neutral."""
        p = blob.sentiment.polarity
        if p > 0.1:   return "positive"
        if p < -0.1:  return "negative"
        return "neutral"

    def _compute_intensity(self, text_lower: str, blob: TextBlob) -> int:
        """
        Combine booster words + exclamation marks + TextBlob subjectivity
        to produce a 1-10 intensity score.
        """
        base  = 5
        boost = 0.0

        for word, val in self.BOOSTERS.items():
            if word in text_lower:
                boost += val

        boost += text_lower.count("!") * 0.5

        # Subjectivity (0=objective → 1=highly subjective)
        boost += (blob.sentiment.subjectivity - 0.5) * 2

        return max(1, min(10, int(round(base + boost))))

    def _extract_entities(self, doc) -> list:
        """spaCy NER — extract PERSON, ORG, GPE, EVENT entities."""
        allowed = {"PERSON", "ORG", "GPE", "PRODUCT", "EVENT"}
        seen, entities = set(), []
        for ent in doc.ents:
            if ent.label_ in allowed and ent.text.lower() not in seen:
                seen.add(ent.text.lower())
                entities.append(ent.text)
        return entities

    def _detect_tags(self, text_lower: str, memory_type: str) -> list:
        """Match topic clusters; always include memory_type; cap at 4."""
        matched = [tag for tag, kws in self.TAG_CLUSTERS.items()
                   if any(kw in text_lower for kw in kws)]
        if memory_type not in matched:
            matched.insert(0, memory_type)
        return matched[:4]

    def _summarize(self, text: str) -> str:
        """First sentence, truncated to 120 chars."""
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        first = sentences[0].strip() if sentences else text
        return first[:117] + "..." if len(first) > 120 else first


# ─────────────────────────────────────────────
# ✂️ STEP 5: CHUNKING LAYER
# ─────────────────────────────────────────────
class ChunkingLayer:
    """
    Sentence-boundary chunking.
    Each chunk = 1 idea / 1 event / 1 emotion.
    """
    _SENT_SPLIT = re.compile(r'(?<=[.!?])\s+')

    def chunk(self, text: str) -> list:
        raw_sentences = self._SENT_SPLIT.split(text)
        chunks, buffer, buf_wc = [], [], 0

        for sentence in raw_sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            wc = len(sentence.split())
            buffer.append(sentence)
            buf_wc += wc

            if buf_wc >= CHUNK_MIN_WORDS:
                chunks.append(Chunk(
                    chunk_id=str(uuid.uuid4()),
                    text=" ".join(buffer),
                    chunk_index=len(chunks),
                    word_count=buf_wc
                ))
                buffer, buf_wc = [], 0

        # Flush remaining
        if buffer:
            chunk_text = " ".join(buffer)
            if len(chunk_text.split()) >= 2:
                chunks.append(Chunk(
                    chunk_id=str(uuid.uuid4()),
                    text=chunk_text,
                    chunk_index=len(chunks),
                    word_count=len(chunk_text.split())
                ))

        log.info(f"✂️  Chunked into {len(chunks)} chunk(s)")
        return chunks


# ─────────────────────────────────────────────
# 🔢 STEP 6: EMBEDDING LAYER
# ─────────────────────────────────────────────
class EmbeddingLayer:

    def __init__(self):
        log.info(f"⬇️  Loading embedding model: {EMBEDDING_MODEL}")
        self._model = SentenceTransformer(EMBEDDING_MODEL)
        log.info("✅ Embedding model loaded")

    def embed(self, texts: list) -> list:
        """Batch embed with one retry on failure."""
        for attempt in range(2):
            try:
                vectors = self._model.encode(texts, show_progress_bar=False)
                log.info(f"🔢 {len(vectors)} embedding(s) generated, dim={len(vectors[0])}")
                return [v.tolist() for v in vectors]
            except Exception as e:
                if attempt == 0:
                    log.warning(f"Embedding failed (attempt 1): {e}. Retrying...")
                    time.sleep(1)
                else:
                    raise RuntimeError(f"Embedding failed: {e}")


# ─────────────────────────────────────────────
# 💾 STEP 7 & 8: STORAGE + INDEXING (ChromaDB)
# ─────────────────────────────────────────────
class VectorStore:

    def __init__(self, persist_directory: Optional[str] = None):
        if persist_directory:
            self._client = chromadb.PersistentClient(path=persist_directory)
            log.info(f"💾 ChromaDB persisting to: {persist_directory}")
        else:
            self._client = chromadb.Client()
            log.info("💾 ChromaDB running in-memory")

        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
        log.info(f"📂 Collection '{COLLECTION_NAME}' ready")

    def store(self, chunks: list, embeddings: list, record: MemoryRecord) -> list:
        ids, docs, metas, vecs = [], [], [], []

        for chunk, embedding in zip(chunks, embeddings):
            doc_id = f"{record.memory_id}_{chunk.chunk_index}"
            ids.append(doc_id)
            docs.append(chunk.text)
            vecs.append(embedding)
            metas.append({
                "memory_id":         record.memory_id,
                "user_id":           record.user_id,
                "chunk_index":       chunk.chunk_index,
                "memory_type":       record.memory_type,
                "source":            record.source,
                "timestamp":         record.timestamp,
                "embedding_version": record.embedding_version,
                "emotion":           record.enrichment.get("emotion", ""),
                "sentiment":         record.enrichment.get("sentiment", ""),
                "intensity":         record.enrichment.get("intensity", 0),
                "summary":           record.enrichment.get("summary", ""),
                "tags":              json.dumps(record.enrichment.get("tags", [])),
                "entities":          json.dumps(record.enrichment.get("entities", [])),
            })

        self._collection.add(
            ids=ids, documents=docs,
            embeddings=vecs, metadatas=metas
        )
        log.info(f"💾 Stored {len(ids)} chunk(s) in vector DB")
        return ids

    def query(self, user_id: str, query_embedding: list, top_k: int = 5) -> list:
        n = min(top_k, self._collection.count())
        if n == 0:
            return []
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n,
            where={"user_id": user_id},
            include=["documents", "metadatas", "distances"]
        )
        return [
            {
                "chunk_id":   results["ids"][0][i],
                "text":       results["documents"][0][i],
                "metadata":   results["metadatas"][0][i],
                "similarity": round(1 - results["distances"][0][i], 4)
            }
            for i in range(len(results["ids"][0]))
        ]

    def get_all(self, user_id: Optional[str] = None) -> list:
        """Retrieve all stored chunks, optionally filtered by user_id."""
        where_clause = {"user_id": user_id} if user_id else None
        results = self._collection.get(where=where_clause, include=["documents", "metadatas"])
        return [
            {"id": rid, "text": doc, "metadata": meta}
            for rid, doc, meta in zip(results["ids"], results["documents"], results["metadatas"])
        ]

    @property
    def count(self) -> int:
        return self._collection.count()


# ─────────────────────────────────────────────
# 🚀 MAIN PIPELINE ORCHESTRATOR
# ─────────────────────────────────────────────
class MemoryPipeline:
    """
    Fully local memory ingestion pipeline.
    No API keys, no external services.
    """

    def __init__(self, persist_directory: Optional[str] = None):
        log.info("🚀 Initializing Memory Pipeline (fully local)...")
        self._validator    = ValidationLayer()
        self._preprocessor = PreprocessingLayer()
        self._enricher     = EnrichmentLayer()
        self._chunker      = ChunkingLayer()
        self._embedder     = EmbeddingLayer()
        self._store        = VectorStore(persist_directory=persist_directory)
        log.info("✅ Pipeline ready — no API keys required!\n")

    def ingest(
        self,
        user_id: str,
        text: str,
        memory_type: str = "general",
        source: str = "manual",
        timestamp: Optional[str] = None
    ) -> dict:
        """
        Full pipeline: validate → preprocess → enrich → chunk → embed → store.
        Returns summary dict.
        """
        log.info(f"\n{'═'*55}")
        log.info(f"📥 INGESTING | user={user_id}")
        log.info(f"{'═'*55}")

        # Step 1 — Schema
        inp = MemoryInput(
            user_id=user_id, text=text,
            memory_type=memory_type, source=source,
            timestamp=timestamp or datetime.now(timezone.utc).isoformat()
        )
        # Step 2 — Content validation
        self._validator.validate(inp)

        # Step 3 — Preprocessing
        clean_text = self._preprocessor.preprocess(inp.text)

        # Step 4 — Local NLP enrichment
        enriched = self._enricher.enrich(clean_text, inp.memory_type)

        # Step 5 — Chunking
        chunks = self._chunker.chunk(clean_text)
        if not chunks:
            raise ValueError("No chunks produced — text may be too short")

        # Step 6 — Embedding
        embeddings = self._embedder.embed([c.text for c in chunks])

        # Build record
        memory_id = str(uuid.uuid4())
        record = MemoryRecord(
            memory_id=memory_id,
            user_id=inp.user_id,
            original_text=inp.text,
            clean_text=clean_text,
            memory_type=inp.memory_type,
            source=inp.source,
            timestamp=inp.timestamp,
            chunks=[asdict(c) for c in chunks],
            enrichment=asdict(enriched),
            embedding_version=EMBEDDING_VERSION,
            created_at=datetime.now(timezone.utc).isoformat()
        )

        # Steps 7 & 8 — Store + Index
        stored_ids = self._store.store(chunks, embeddings, record)

        log.info(f"{'═'*55}")
        log.info(f"✅ DONE | memory_id={memory_id} | chunks={len(stored_ids)}")
        log.info(f"{'═'*55}\n")

        return {
            "status":        "success",
            "memory_id":     memory_id,
            "chunks_stored": len(stored_ids),
            "chunk_texts":   [c.text for c in chunks],
            "enrichment":    asdict(enriched),
            "total_vectors": self._store.count
        }

    def query(self, user_id: str, query_text: str, top_k: int = 5) -> list:
        """Semantic search over a user's stored memories."""
        log.info(f"\n🔍 Querying | user={user_id} | '{query_text}'")
        clean = self._preprocessor.preprocess(query_text)
        [qvec] = self._embedder.embed([clean])
        results = self._store.query(user_id, qvec, top_k)
        log.info(f"📊 Found {len(results)} result(s)")
        return results

    def list_all(self, user_id: Optional[str] = None) -> list:
        """Retrieve all stored memory chunks, optionally filtered by user."""
        log.info(f"📋 Listing memories | user_filter={user_id or 'ALL'}")
        return self._store.get_all(user_id)


# ─────────────────────────────────────────────
# 🎮 DEMO — runs automatically
# ─────────────────────────────────────────────
def run_demo():
    print("\n" + "═"*60)
    print("   🧠 MEMORY PIPELINE DEMO — 100% Local, No API Keys")
    print("═"*60)

    pipeline = MemoryPipeline()

    memories = [
        {
            "user_id": "u123",
            "text": "I felt very anxious when she didn't reply for hours. It reminded me of old insecurities in relationships.",
            "memory_type": "emotion"
        },
        {
            "user_id": "u123",
            "text": "Went to the gym today and had an incredible workout. I'm feeling so much stronger and more confident.",
            "memory_type": "event"
        },
        {
            "user_id": "u123",
            "text": "Had a long conversation with my mom about my career. She thinks I should move to a new city for better opportunities.",
            "memory_type": "thought"
        },
    ]

    for mem in memories:
        r = pipeline.ingest(**mem)
        print(f"\n📌 memory_id : {r['memory_id'][:8]}...")
        print(f"   chunks    : {r['chunks_stored']}")
        e = r['enrichment']
        print(f"   emotion   : {e['emotion']}")
        print(f"   sentiment : {e['sentiment']}")
        print(f"   intensity : {e['intensity']}/10")
        print(f"   tags      : {e['tags']}")
        print(f"   entities  : {e['entities']}")
        print(f"   summary   : {e['summary']}")

    print("\n" + "─"*60)
    print("🔍 QUERY: 'feeling anxious about relationships'")
    print("─"*60)
    hits = pipeline.query(
        user_id="u123",
        query_text="feeling anxious about relationships",
        top_k=3
    )
    for i, hit in enumerate(hits, 1):
        print(f"\n  [{i}] similarity : {hit['similarity']}")
        print(f"       text      : {hit['text'][:80]}")
        print(f"       emotion   : {hit['metadata']['emotion']}")
        print(f"       tags      : {hit['metadata']['tags']}")

    print(f"\n✅ Total vectors in DB: {pipeline._store.count}")
    return pipeline


# ─────────────────────────────────────────────
# ▶️  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # Initialize the pipeline
    pipeline = MemoryPipeline()

    print("\n" + "═"*60)
    print("   🧠 INTERACTIVE MEMORY INGESTION")
    print("   Enter your text below to process and store it locally.")
    print("   Commands: 'list' (view all), 'exit' (quit)")
    print("═"*60)

    while True:
        try:
            text_input = input("\n📝 Memory Text: ").strip()
            if text_input.lower() in ["exit", "quit"]:
                print("Exiting. Goodbye!")
                break
            
            if not text_input:
                continue

            # Special command: List all contents
            if text_input.lower() in ["list", "view", "show"]:
                u_id_filter = input("👤 Filter by User ID? (Leave blank for all): ").strip() or None
                memories = pipeline.list_all(u_id_filter)
                if not memories:
                    print("📭 Database is empty.")
                else:
                    print(f"\n📚 Found {len(memories)} entries in database:")
                    for m in memories:
                        meta = m['metadata']
                        print(f" 🔹 ID: {m['id']} | User: {meta['user_id']} | Type: {meta['memory_type']}")
                        print(f"    Text: {m['text'][:100]}...")
                continue

            u_id = input("👤 User ID [u123]: ").strip() or "u123"
            m_type = input("🏷️  Type (emotion/event/thought/general) [general]: ").strip() or "general"

            result = pipeline.ingest(user_id=u_id, text=text_input, memory_type=m_type)
            
            print(f"✅ Success! Memory stored with ID: {result['memory_id']}")
            print(f"✨ Enrichment: {result['enrichment']['sentiment']} sentiment, {result['enrichment']['emotion']} emotion.")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"❌ Error during ingestion: {e}")


# ═══════════════════════════════════════════════════════════
# QUICK START IN COLAB
# ═══════════════════════════════════════════════════════════
#
# Cell 1 — Install:
#   !pip install sentence-transformers chromadb pydantic spacy textblob symspellpy
#   !python -m spacy download en_core_web_sm
#   !python -m textblob.download_corpora
#
# Cell 2 — Ingest your text:
#   from memory_ingestion_pipeline import MemoryPipeline
#
#   pipeline = MemoryPipeline()   # no API key needed!
#
#   result = pipeline.ingest(
#       user_id="u123",
#       text="I felt extremely anxious when she didn't reply.",
#       memory_type="emotion"
#   )
#   print(result)
#
# Cell 3 — Query:
#   hits = pipeline.query(
#       user_id="u123",
#       query_text="anxiety relationships",
#       top_k=3
#   )
#   for hit in hits:
#       print(hit['text'], "→ similarity:", hit['similarity'])
#
# ═══════════════════════════════════════════════════════════
