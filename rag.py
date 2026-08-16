"""RAG pipeline: load documents, chunk them, retrieve context, generate answers.

Follows the structure from class (Campus Assistant): word-based chunking with
overlap, Top-k retrieval from ChromaDB, and a grounded prompt sent to Ollama.

Domain additions for the MTG Judge Assistant:
  * each chunk's metadata records the Comprehensive Rules numbers it contains,
    so answers can cite rules and the UI can show real sources
  * [[Card Name]] references are resolved against Scryfall bulk data and the
    card's Oracle text is added to the context
"""
import re
from pathlib import Path

from ollama import chat

import cards
import database
import embed

OLLAMA_MODEL = "llama3.1:8b"
TEMPERATURE = 0.2
NUM_CTX = 8192             # Ollama's default context is small; retrieved chunks need room
NUMBER_OF_RESULTS = 5
MAX_HISTORY_MESSAGES = 12  # sliding window: raw recent turns kept for multi-turn context

SUMMARIZE_PROMPT = """You maintain a running memory note for a Magic: The Gathering rules \
assistant. Summarize the conversation turns below into a short factual note (under 120 words) \
that preserves: which cards and scenarios were discussed, what rulings were given (with rule \
numbers), and any corrections. Third person, no filler. Output ONLY the note."""

DATA_DIR = Path(__file__).resolve().parent / "data"
RULES_FILE = DATA_DIR / "comprehensive_rules.txt"

# Matches rule numbers like 601.2 or 601.2a
RULE_NUMBER_PATTERN = re.compile(r"\b\d{3}\.\d+[a-z]?\b")

SYSTEM_PROMPT = """You are an MTG Judge Assistant used at a trading card game store's \
tournaments and casual events. You answer Magic: The Gathering rules questions the way \
a calm, precise judge would.

Rules you must follow:
1. Answer using ONLY the provided Comprehensive Rules context and card data.
2. Cite rule numbers inline, for example (CR 601.2a), for every rules claim.
3. If the context does not contain enough information, say: "I do not have enough \
verified rules text to answer that question — please check with a certified judge." \
Never invent a rule number.
4. Before concluding where an effect (damage, an ability, a triggered event) goes, \
explicitly identify every object or player that is still legally able to receive it at \
the moment it happens. A rule stating something "remains" a certain way (e.g. a creature \
remains blocked after its blocker leaves combat) is NOT the same as saying its effect \
gets redirected to someone else — if there is no legal recipient left, the default is \
that nothing happens, not that it goes to the nearest player. Only conclude a redirect if \
a specific rule says so explicitly.
   Worked example (status vs. redirect): A creature blocks, then its controller \
sacrifices it before combat damage. The attacker remains a blocked creature (CR 510.1c) \
— but "remains blocked" describes its status, it does not say the damage now goes to \
the defending player. With no blocking creature left to assign damage to, and without \
trample, the attacker assigns no combat damage to anyone. The correct ruling is "no \
damage is dealt," not "the damage hits the player instead."
5. When a rule uses "greater than or equal to" (≥) or a phrase like "toughness or \
greater," that is NOT the same as "greater than" (>). Read numeric comparisons in a \
retrieved rule exactly as written and check the boundary case explicitly.
   Worked example (boundary damage): A creature has 1 damage marked and toughness 4. \
An instant deals it 3 more damage, for a total of 4 marked damage. Lethal damage is \
damage marked that is greater than OR EQUAL TO toughness (CR 704.5g uses ≥, not >). \
4 marked damage on a creature with toughness 4 meets that threshold exactly, so it IS \
lethal and the creature IS destroyed as a state-based action — do not conclude it \
survives just because the marked damage does not exceed toughness.
6. Give the ruling first in one or two sentences, then a short explanation.
7. If the question is not about Magic: The Gathering, say you only handle MTG rules \
questions."""


REWRITE_PROMPT = """You translate casual Magic: The Gathering player questions into the \
technical vocabulary of the Comprehensive Rules, so a search engine can find the right rules.

You do NOT have the Comprehensive Rules text available to you right now — you are rewriting \
the question, not answering it. NEVER invent, quote, or state the text of a rule, and NEVER \
write a rule number followed by a description of what that rule says — you cannot know that \
is correct. It is fine to mention a rule number the user themselves already used in the \
conversation, but do not attach your own explanation of what it means. Describe only the \
game scenario and the concepts involved (targets, resolution, priority, the stack, activated \
abilities, state-based actions, replacement effects, etc.) in plain terms — retrieval will \
find the actual rules text, you don't need to supply it.

If the question is already self-contained — it names specific cards, creatures, or numbers \
and does not use an ambiguous reference like "it", "that ability", or "the creature" — ignore \
the conversation excerpt entirely and rewrite the question directly. Do not let an earlier, \
unrelated topic leak into a question that doesn't need it.

Only when the question actually contains an ambiguous reference, use the conversation excerpt \
to resolve it — the rewritten question must be fully self-contained and mention the actual \
ability, card, or scenario by name. Never guess a referent the conversation does not support, \
and never blend two separate scenarios from different turns into one question.

Preserve every specific number, quantity, or comparison from the original question exactly as \
given — damage amounts, toughness, power, counts. Never drop them or generalize them into \
vaguer wording; the numbers are what retrieval and the final answer depend on.

Output ONLY the rewritten question, nothing else."""


# --- Load Documents ---------------------------------------------------------
def load_documents():
    """Load the Comprehensive Rules TXT into memory.

    Skips the table of contents (the file lists every header twice; the real
    body starts at the second occurrence of "100. General").
    """
    text = RULES_FILE.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    starts = [
        index
        for index, line in enumerate(lines)
        if line.strip().startswith("100. General")
    ]
    if len(starts) >= 2:
        lines = lines[starts[1]:]

    return "\n".join(lines)


# --- Split into Chunks ------------------------------------------------------
def split_text_into_chunks(text, chunk_size=300, overlap=50):
    """Word-based chunking with overlap (same approach as class)."""
    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def chunk_documents(text, chunk_size=300, overlap=50, mode="rules"):
    """Split the rules text into chunks and build metadata for each.

    mode="words": the class approach — fixed-size word chunks with overlap.
    mode="rules": structure-aware — one chunk per numbered rule (e.g. 601.2)
        with ALL of its lettered subrules kept together. Long rules like
        608.2 span multiple word-chunks and blind splitting can separate the
        decisive subrule from the part that matches the query; rule-aware
        chunking makes that impossible. (Both modes kept for the evaluation
        comparison in the report.)

    Metadata records which rule numbers appear in each chunk — that is what
    lets the assistant cite sources (the class 'Challenge' step).
    """
    if mode == "words":
        chunks = split_text_into_chunks(text, chunk_size, overlap)
    else:
        chunks = split_text_by_rule(text)

    metadata = []
    for chunk_number, chunk in enumerate(chunks):
        rule_numbers = sorted(set(RULE_NUMBER_PATTERN.findall(chunk)))
        metadata.append(
            {
                "source": "MTG Comprehensive Rules",
                "chunk_number": chunk_number,
                "rules": ", ".join(rule_numbers[:12]),
            }
        )
    return chunks, metadata


# Matches the START of a rule line: "601.2." or "601.2a" (subrule)
RULE_LINE_PATTERN = re.compile(r"^(\d{3})\.(\d+)([a-z]?)\.?\s")
# Matches a section header line like "601. Casting Spells"
SECTION_LINE_PATTERN = re.compile(r"^\d{3}\.\s+\D")


def split_text_by_rule(text):
    """One chunk per numbered rule, subrules included; glossary entries too.

    A section header line (e.g. "601. Casting Spells") is prepended to each
    of its rules' chunks so the embedding gets topic context.
    """
    lines = text.splitlines()
    chunks = []

    current_section = ""
    current_lines = []
    in_glossary = False
    glossary_term = None
    glossary_lines = []

    def flush_rule():
        nonlocal current_lines
        if current_lines:
            chunk = current_section + "\n" + "\n".join(current_lines)
            chunks.append(chunk.strip())
        current_lines = []

    def flush_glossary():
        nonlocal glossary_term, glossary_lines
        if glossary_term and glossary_lines:
            chunks.append(f"Glossary: {glossary_term}\n" + "\n".join(glossary_lines))
        glossary_term, glossary_lines = None, []

    for line in lines:
        stripped = line.strip()

        if stripped == "Glossary" and not in_glossary:
            flush_rule()
            in_glossary = True
            continue

        if in_glossary:
            if stripped == "Credits":
                flush_glossary()
                break
            if not stripped:
                flush_glossary()
            elif glossary_term is None:
                glossary_term = stripped
            else:
                glossary_lines.append(stripped)
            continue

        match = RULE_LINE_PATTERN.match(stripped)
        if match:
            letter = match.group(3)
            if letter:
                # Subrule — stays inside the current rule's chunk.
                current_lines.append(stripped)
            else:
                flush_rule()
                current_lines = [stripped]
        elif SECTION_LINE_PATTERN.match(stripped):
            flush_rule()
            current_section = stripped
        elif stripped and current_lines:
            # Continuation line (examples, wrapped text).
            current_lines.append(stripped)

    flush_rule()
    flush_glossary()
    return chunks


# --- Build the database -----------------------------------------------------
def build_rules_database(chunk_size=300, overlap=50):
    """Full ingestion pipeline: load → chunk → embed → store in ChromaDB."""
    text = load_documents()
    chunks, metadata = chunk_documents(text, chunk_size, overlap)
    embeddings = embed.create_embeddings(chunks)
    collection = database.build_database(chunks, embeddings, metadata)
    return collection.count()


# --- Retrieve Top-k Chunks --------------------------------------------------
def retrieve_context(question, number_of_results=NUMBER_OF_RESULTS):
    """Embed the question and return the most relevant chunks."""
    question_embedding = embed.embed_question(question)

    results = database.get_collection().query(
        query_embeddings=[question_embedding],
        n_results=number_of_results,
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    return documents, metadatas, distances


def expand_with_neighbors(documents, metadatas, distances):
    """Add each retrieved chunk's immediate neighbors to the context.

    Word-based chunking can split a rule across a chunk boundary (e.g. rule
    608.2's lettered subrules landing in two different chunks). Pulling the
    chunks directly before and after each hit repairs those splits without
    rebuilding the database.
    """
    collection = database.get_collection()
    seen = {metadata["chunk_number"] for metadata in metadatas}

    out_documents, out_metadatas, out_distances = [], [], []
    for document, metadata, distance in zip(documents, metadatas, distances):
        chunk_number = metadata["chunk_number"]
        for offset in (-1, 0, 1):
            neighbor_number = chunk_number + offset

            if offset == 0:
                out_documents.append(document)
                out_metadatas.append(metadata)
                out_distances.append(distance)
                continue

            if neighbor_number in seen or neighbor_number < 0:
                continue

            result = collection.get(ids=[f"chunk_{neighbor_number}"])
            if result["ids"]:
                seen.add(neighbor_number)
                neighbor_metadata = dict(result["metadatas"][0])
                neighbor_metadata["via"] = f"neighbor of chunk {chunk_number}"
                out_documents.append(result["documents"][0])
                out_metadatas.append(neighbor_metadata)
                out_distances.append(distance)

    return out_documents, out_metadatas, out_distances


# --- Build the Prompt + Query Ollama ----------------------------------------
def estimate_tokens(text):
    """Rough token estimate (words x 1.3), for context-budget tracking."""
    return int(len(text.split()) * 1.3)


def summarize_history(messages, previous_summary=""):
    """Compress older conversation turns into a short memory note.

    Used with the sliding window: recent turns stay raw, everything older
    gets folded into this summary (pattern from class — summary + recent).
    Falls back to the previous summary if the LLM call fails.
    """
    transcript = "\n".join(
        f"{message['role']}: {message['content'][:500]}" for message in messages
    )
    if previous_summary:
        transcript = f"Existing memory note: {previous_summary}\n\nNew turns:\n{transcript}"

    try:
        response = chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": SUMMARIZE_PROMPT},
                {"role": "user", "content": transcript},
            ],
            options={"temperature": 0.0, "num_ctx": 4096},
        )
        summary = response["message"]["content"].strip()
        return summary if summary else previous_summary
    except Exception:
        return previous_summary


def build_memory(history, memory_summary=""):
    """Split history into (summary_message_or_None, recent_raw_messages).

    Sliding window: the last MAX_HISTORY_MESSAGES stay raw. The summary of
    everything older (maintained by the app) rides along as a system note so
    facts from dropped turns aren't simply forgotten.
    """
    recent = history[-MAX_HISTORY_MESSAGES:]
    summary_message = None
    if memory_summary:
        summary_message = {
            "role": "system",
            "content": "Summary of earlier conversation: " + memory_summary,
        }
    return summary_message, recent


def rewrite_query(question, card_text="", history=None):
    """Translate a player-phrased question into Comprehensive Rules vocabulary.

    Players say "can I stop them by exiling the card" — the rules say "the
    spell's targets are illegal and it doesn't resolve." Embedding search
    can only match words that overlap, so retrieval uses this rewritten
    query while the model still answers the user's original question.

    History-aware: recent turns are included so follow-ups like "can a
    creature with that ability attack?" resolve to the actual ability under
    discussion instead of the rewriter guessing. Falls back to the original
    question if the rewrite call fails.
    """
    prompt = ""
    if history:
        excerpt = "\n".join(
            f"{m['role']}: {m['content'][:300]}" for m in history[-4:]
        )
        prompt += "Recent conversation (for resolving references only):\n" + excerpt + "\n\n"
    prompt += "Question to rewrite:\n" + question
    if card_text:
        prompt += "\n\nOracle text of the cards involved:\n" + card_text

    try:
        response = chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": REWRITE_PROMPT},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.0, "num_ctx": 4096},
        )
        rewritten = response["message"]["content"].strip()
    except Exception:
        return question

    # Sanity guard: a rewrite that is empty or suspiciously long gets ignored.
    if not rewritten or len(rewritten) > len(question) * 4 + 500:
        return question
    return rewritten


def generate_answer(question, history=None, memory_summary="",
                    number_of_results=NUMBER_OF_RESULTS):
    """Answer a rules question with retrieved context and card data.

    history: prior chat turns as [{"role": ..., "content": ...}, ...]
    memory_summary: compressed note covering turns older than the window.
    Returns a dict with the answer plus everything needed for source display.
    """
    # Card oracle text uses the same wording as the rules, so adding it to
    # the retrieval query pulls in the right mechanics.
    referenced_cards, missing_cards = cards.extract_referenced(question)
    card_text = "\n\n".join(cards.format_card(c) for c in referenced_cards)

    rewritten_question = rewrite_query(question, card_text, history=history)

    retrieval_query = rewritten_question
    if card_text:
        retrieval_query += "\n" + card_text

    documents, metadatas, distances = retrieve_context(
        retrieval_query, number_of_results
    )
    documents, metadatas, distances = expand_with_neighbors(
        documents, metadatas, distances
    )

    context = "\n\n".join(documents)

    prompt = f"""Answer the question using only the context below.

Context (MTG Comprehensive Rules):
{context}
"""
    if card_text:
        prompt += f"""
Referenced cards (Scryfall Oracle data):
{card_text}
"""
    if missing_cards:
        prompt += f"""
These card names were NOT found — ask the user to check the spelling:
{", ".join(missing_cards)}
"""
    prompt += f"""
Question:
{question}

Answer:"""

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    summary_message, recent = build_memory(history or [], memory_summary)
    if summary_message:
        messages.append(summary_message)
    messages += recent
    messages.append({"role": "user", "content": prompt})

    context_tokens = sum(estimate_tokens(m["content"]) for m in messages)

    response = chat(
        model=OLLAMA_MODEL,
        messages=messages,
        options={"temperature": TEMPERATURE, "num_ctx": NUM_CTX},
    )

    answer = response["message"]["content"]

    return {
        "question": question,
        "rewritten_question": rewritten_question,
        "answer": answer,
        "documents": documents,
        "metadata": metadatas,
        "distances": distances,
        "cards": [c["name"] for c in referenced_cards],
        "missing_cards": missing_cards,
        "context_tokens": context_tokens,
        "context_budget": NUM_CTX,
    }
