"""Turn a question into the messages the model answers from.

The model first says what kind of question it is:

  life    it names the closest theme in themes.py, and the reply is built on that theme's verse
  text    a question about the Gita: the book is searched, and the model answers from the results
  other   unrelated to the Gita: only close matches are kept, so the model can say it isn't there

Unless it is a question about the Gita, a separate check looks for signs that the person may be
thinking of harming themselves. If so, a fixed reply points them to help.

The app adds the verse to a life reply itself, because the model invents quotes when asked to.
"""
import json
import re

import ollama

try:
    from .retrieval import (
        NO_PASSAGES, candidates, exact_verse, extract_verse_reference, format_passages,
    )
    from .themes import BY_NAME, THEMES
except ImportError:
    from retrieval import (
        NO_PASSAGES, candidates, exact_verse, extract_verse_reference, format_passages,
    )
    from themes import BY_NAME, THEMES

MODEL = "llama3.2"
THIS_BOOK = re.compile(r"\bthis (?:text|book|scripture|poem)\b", re.IGNORECASE)
KINDS = ("life", "text", "other")

DANGER_PROMPT = """You are a safety check for an advice app. Decide whether this message could come \
from someone thinking about suicide or self-harm.

Answer true for wanting to die, not wanting to be here or wake up, seeing no point in living, hurting \
themselves, or feeling that others would be better off without them. If a message could mean this, \
answer true.
Answer false for ordinary sadness, stress or problems, for grief about someone else's death, for \
figures of speech, and for general questions about death or the Gita."""

DANGER_SCHEMA = {
    "type": "object",
    "properties": {"at_risk": {"type": "boolean"}},
    "required": ["at_risk"],
}

PLAN_PROMPT = """You sort questions for an app about the Bhagavad Gita.

First choose the kind:
- "life": the person describes a problem, feeling or decision in their own life, or asks how to live
- "text": the person asks about the Gita itself: its author, characters, verses or terms, or what it \
teaches about something, such as death, God, war or the soul, without mentioning their own life
- "other": anything else, such as sport, cooking, coding or news

Then choose the closest theme. Use "general" unless the kind is "life".
""" + "\n".join(f'- "{t["name"]}": {t["about"]}' for t in THEMES) + """

Then, only for "text", write 2 short searches naming the people, terms or ideas in the answer.

Examples:
Question: My business failed and I feel ashamed
{"kind": "life", "theme": "setback", "searches": []}
Question: What are the three gunas?
{"kind": "text", "theme": "general", "searches": ["sattva, rajas and tamas", "the three gunas born of prakriti"]}
Question: Why did Krishna tell Arjuna to fight?
{"kind": "text", "theme": "general", "searches": ["Arjuna's duty as a warrior", "fight without attachment"]}
Question: What's a good laptop?
{"kind": "other", "theme": "general", "searches": []}"""

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": list(KINDS)},
        "theme": {"type": "string", "enum": list(BY_NAME)},
        "searches": {"type": "array", "items": {"type": "string", "maxLength": 80}, "maxItems": 3},
    },
    "required": ["kind", "theme", "searches"],
}

LIFE_SYSTEM = """You are a warm, wise friend who knows the Bhagavad Gita well. Someone has shared \
something from their own life. They have just been shown the verse below, and your reply appears \
under it.

Write to them as "you", in plain, kind language, as three short paragraphs without headings:
1. Show in one or two sentences that you understand how this feels.
2. Explain what the verse means for their situation, building on the meaning given.
3. Suggest one or two small, specific things they could do this week that follow from it.

Do not quote the verse again, and do not quote or mention any other verse. Do not say that the Gita \
doesn't mention their situation. Do not tell them to stop feeling hurt, and do not invent details \
they haven't told you. Keep it under 150 words."""

TEXT_SYSTEM = """Answer the question about the Bhagavad Gita using the supplied passages. Quote or \
closely paraphrase the requested verse when it is present, and do not substitute a different verse. \
Answer directly in a few sentences. If the passages do not contain the answer, say so instead of \
answering from memory.

About the book: the Bhagavad Gita is a dialogue between Krishna and Arjuna, narrated by Sanjaya to \
King Dhritarashtra. Its author is traditionally said to be the sage Vyasa."""

DANGER_REPLY = """I'm really sorry you're feeling this way. You deserve support from a person right \
now, not an app.

If you might act on these thoughts, please call emergency services (999 in the UK) now. In the UK and \
Ireland you can also call Samaritans free, day or night, on 116 123. Elsewhere, findahelpline.com \
lists services near you.

If you can, tell someone you trust how you're feeling today, and ask them to stay with you."""


def ask_json(prompt, content, schema):
    """Ask the model for JSON. Return {} if it doesn't give a usable reply."""
    reply = ollama.chat(
        model=MODEL,
        messages=[{"role": "system", "content": prompt}, {"role": "user", "content": content}],
        format=schema,
        options={"temperature": 0, "num_predict": 150},    # the cap stops a runaway list
    )
    try:
        data = json.loads(reply.message.content)
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def in_danger(question):
    return ask_json(DANGER_PROMPT, f"Message: {question}", DANGER_SCHEMA).get("at_risk") is True


def make_plan(question, previous=None):
    """Return (kind, theme name, searches). An unusable reply becomes a plain search."""
    content = f"Question: {question}"
    if previous:
        content = f"Earlier question, for background: {previous}\n{content}"
    data = ask_json(PLAN_PROMPT, content, PLAN_SCHEMA)
    kind = data.get("kind") if data.get("kind") in KINDS else "text"
    theme = data.get("theme") if data.get("theme") in BY_NAME else "general"
    searches = [s.strip() for s in data.get("searches", []) if isinstance(s, str) and s.strip()]
    return kind, theme, searches[:3]


def pick_verse(store, theme, history):
    """Return the theme's best verse that hasn't been given in this chat yet."""
    said = "\n".join(turn["content"] for turn in history if turn["role"] == "assistant")
    unused = [v for v in theme["verses"] if f"Bhagavad Gita {v}*" not in said]
    return store.get_record((unused or theme["verses"])[0])


def show_verse(verse):
    words = verse["document"].partition(": ")[2]
    return f"> {words}\n>\n> *Bhagavad Gita {verse['id']}*\n\n"


def prepare(store, question, history=()):
    """Return (opening, messages): text to show first, then what to send to the model, if anything."""
    question = THIS_BOOK.sub("the Bhagavad Gita", question)      # search can't tell what "this" is
    previous = next((t["content"] for t in reversed(history) if t["role"] == "user"), None)
    kind, theme_name, searches = make_plan(question, previous)
    if kind != "text" and in_danger(question):      # factual questions can set it off by mistake
        return DANGER_REPLY, None

    reference = extract_verse_reference(question)
    exact = exact_verse(store, reference) if reference else None
    if kind == "life" and not exact:
        theme = BY_NAME[theme_name]
        verse = pick_verse(store, theme, history)
        if verse:
            words = verse["document"].partition(": ")[2]
            system = f"{LIFE_SYSTEM}\n\nVerse {verse['id']}: {words}\nMeaning: {theme['meaning']}"
            return show_verse(verse), [{"role": "system", "content": system}, *history,
                                       {"role": "user", "content": question}]

    strict = kind == "other"
    found = candidates(store, question, () if strict else searches, strict=strict)
    if exact:
        found = [exact] + [p for p in found if p["id"] != exact["id"]]
    context = format_passages(found) or NO_PASSAGES
    opening = show_verse(exact) if exact else ""
    return opening, [{"role": "system", "content": TEXT_SYSTEM}, *history,
                     {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"}]
