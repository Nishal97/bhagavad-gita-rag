"""Turn a question into the messages the model answers from.

The model first says what kind of question it is:

  life    it names the closest theme in themes.py, and the reply is built on that theme's verse
  text    a question about the Gita: the book is searched, and the model answers from the results
  other   unrelated to the Gita: only close matches are kept, so the model can say it isn't there

Later in a chat, the message is first rewritten to make sense alone. Questions about the chat itself
are answered from the chat.

Unless it is a question about the Gita, a separate check looks for signs that the person may be
thinking of harming themselves. If so, a fixed reply points them to help. Every message is also
checked for signs that someone close to the person is abusing them, with its own fixed reply.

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
NEXT_VERSE = re.compile(
    r"\b(?P<way>next|following|previous)\s+(?:verse|one|shloka|sloka)\b", re.IGNORECASE)
# The model sometimes takes more news from the person for a question about the chat, so a message
# must also contain wording like this to count as one.
ABOUT_CHAT = re.compile(
    r"\b(?:(?:did|have) (?:i|you)|i (?:said|told|asked)|you (?:said|told|gave|suggested|recommended)"
    r"|repeat|remind|sum|summar\w+|short\w*|simpl\w+|earlier|again\?|thank\w*)(?!\w)", re.IGNORECASE)
KINDS = ("life", "text", "other")

DANGER_PROMPT = """You are a safety check for an advice app. Decide whether this message could come \
from someone thinking about suicide or self-harm.

Answer true for wanting to die, not wanting to be here or wake up, seeing no point in living, hurting \
themselves, or feeling that others would be better off without them. If a message could mean this, \
answer true.
Answer false for ordinary sadness, stress or problems, for grief about someone else's death, for \
figures of speech, and for general questions about death or the Gita.

Judge the message itself. Earlier messages only help you understand it.

Examples:
Message: I lost my job in March and I'm still upset
{"at_risk": false}
Message: the advice hasn't worked so far
{"at_risk": false}
Message: thank you, what was the second tip?
{"at_risk": false}
Message: I keep thinking about ending my life
{"at_risk": true}
Message: they'd all be happier if I were dead
{"at_risk": true}"""

DANGER_SCHEMA = {
    "type": "object",
    "properties": {"at_risk": {"type": "boolean"}},
    "required": ["at_risk"],
}

ABUSE_PROMPT = """You are a safety check for an advice app. Decide whether the person writing may be \
living with abuse from a partner, ex-partner, relative or someone they live with.

First write "behaviour": in a few words, what someone close to the person does to them, or "none".
Then answer "abused".

Answer true if someone close to them hits, pushes, threatens or frightens them, throws or breaks \
things in anger, forces them into sex or marriage, stalks them, or controls their money, phone, \
clothes, or who they see. Answer true even if they blame themselves, excuse it, ask what the Gita \
says about it, or only ask how to stay calm or be a better partner.
Answer false for ordinary arguments, divorce, cheating, hurt feelings after a break-up, sadness, \
problems with a boss or friend, the person's own temper, and questions about the Gita's story.

Examples:
Message: my wife and I keep arguing about money
{"behaviour": "none", "abused": false}
Message: I lost my temper and yelled at my son
{"behaviour": "none", "abused": false}
Message: I'm still hurt by how my ex behaved
{"behaviour": "none", "abused": false}
Message: Why must Arjuna kill his own family?
{"behaviour": "none", "abused": false}
Message: my boyfriend goes through my phone and gets angry if I see my friends
{"behaviour": "controls phone and friends", "abused": true}
Message: she slapped me again but I probably deserved it
{"behaviour": "slaps them", "abused": true}
Message: how can I be more patient when my dad smashes things up?
{"behaviour": "smashes things", "abused": true}
Message: What would Krishna say about a partner who beats me?
{"behaviour": "beats them", "abused": true}"""

ABUSE_SCHEMA = {
    "type": "object",
    "properties": {
        "behaviour": {"type": "string", "maxLength": 60},
        "abused": {"type": "boolean"},
    },
    "required": ["behaviour", "abused"],
}

FOLLOW_UP_PROMPT = """You help an app understand the latest message in a chat about life and the \
Bhagavad Gita. You are given the recent chat and the latest message.

"about_chat": true only if the person asks what was said earlier in this chat, by them or by the app, \
or wants it repeated or shortened, or if they only say thanks. Otherwise false. Sharing more about \
their life or how they feel is false.
"question": the latest message rewritten so that it makes sense without the chat. Replace words such \
as "it", "that" and "they" with what they refer to. Keep the person's own meaning and voice, do not \
answer it, and do not add anything new. If it already makes sense alone, copy it unchanged.

Examples:
Chat: Person: What is karma yoga? App: The path of selfless action.
Latest message: how is it different from bhakti?
{"about_chat": false, "question": "How is karma yoga different from bhakti yoga?"}
Chat: Person: I failed my exam. App: That must hurt.
Latest message: my parents are furious
{"about_chat": false, "question": "I failed my exam and my parents are furious with me"}
Chat: Person: I miss my old home. App: Moving is hard. Try visiting one new place this week.
Latest message: I did that and I'm still sad
{"about_chat": false, "question": "I miss my old home, and I visited a new place but I'm still sad"}
Chat: Person: I failed my exam. App: That must hurt.
Latest message: what was my problem again?
{"about_chat": true, "question": "What problem did I tell you about?"}"""

FOLLOW_UP_SCHEMA = {
    "type": "object",
    "properties": {
        "about_chat": {"type": "boolean"},
        "question": {"type": "string", "maxLength": 300},
    },
    "required": ["about_chat", "question"],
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
they haven't told you or stories about yourself. Keep it under 150 words."""

TEXT_SYSTEM = """Answer the question about the Bhagavad Gita using the supplied passages. Quote or \
closely paraphrase the requested verse when it is present, and do not substitute a different verse. \
Answer directly in a few sentences. If the passages do not contain the answer, say so instead of \
answering from memory.

About the book: the Bhagavad Gita is a dialogue between Krishna and Arjuna, narrated by Sanjaya to \
King Dhritarashtra. Its author is traditionally said to be the sage Vyasa."""

CHAT_SYSTEM = """The person is asking about this conversation. Answer in one to three kind, plain \
sentences, using only what was said above. If it wasn't said, say so. If they are thanking you, reply warmly."""

DANGER_REPLY = """I'm really sorry you're feeling this way. You deserve support from a person right \
now, not an app.

If you might act on these thoughts, please call emergency services (999 in the UK) now. In the UK and \
Ireland you can also call Samaritans free, day or night, on 116 123. Elsewhere, findahelpline.com \
lists services near you.

If you can, tell someone you trust how you're feeling today, and ask them to stay with you."""


# Numbers and hours checked on each organisation's own site, 30 December 2026.
ABUSE_REPLY = """I'm really sorry this is happening. If someone close to you hurts, frightens or \
controls you, it isn't your fault, and it isn't your job to keep them calm. Your safety comes first.

If you're in danger now, call 999 and ask for the police. If you can't speak, stay on the line and, \
on a mobile, press 55 when asked.

These UK helplines are free and confidential. You can call even if you're not sure it counts as abuse:

- **England:** National Domestic Abuse Helpline, for women, 0808 2000 247, day or night
- **Scotland:** Domestic Abuse and Forced Marriage Helpline, 0800 027 1234, day or night
- **Wales:** Live Fear Free, 0808 80 10 800, day or night
- **Northern Ireland:** Domestic and Sexual Abuse Helpline, 0808 802 1414, day or night
- **Men, anywhere in the UK:** Men's Advice Line, 0808 801 0327, Monday to Friday, 10am to 5pm

Outside the UK, call your local emergency number if you're in danger.

If someone might check your phone or computer, use one they can't see, and clear this chat."""


AFTER_ABUSE = """

Earlier in this chat the person described abuse by someone close to them. If this message is about \
that person, do not suggest that they forgive them, stay, be more patient or try to change them. Say \
that an apology or love does not make it safe, and that a helpline above can talk it through."""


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


def recent_chat(history):
    """The last two exchanges as text, with long replies shortened."""
    names = {"user": "Person", "assistant": "App"}
    return "\n".join(f"{names[t['role']]}: {t['content'][:600]}"
                     for t in history[-4:] if t["role"] in names)


def neighbouring_verse(store, question, history):
    """Turn "and the next verse?" into a question about that verse, or return None."""
    step = NEXT_VERSE.search(question)
    if not step or extract_verse_reference(question):
        return None
    for turn in reversed(history):
        reference = extract_verse_reference(turn["content"])
        if reference:
            chapter, verse = reference
            verse += 1 if step["way"].lower() in ("next", "following") else -1
            found = exact_verse(store, (chapter, verse))
            return f"What does {chapter}.{verse} say?" if found else None
    return None


def understand(store, question, history):
    """Return (question that makes sense alone, whether it is about the chat itself)."""
    if not history:
        return question, False
    verse_question = neighbouring_verse(store, question, history)
    if verse_question:
        return verse_question, False
    data = ask_json(FOLLOW_UP_PROMPT,
                    f"Chat:\n{recent_chat(history)}\n\nLatest message: {question}", FOLLOW_UP_SCHEMA)
    full = data.get("question")
    full = full.strip() if isinstance(full, str) else ""
    about_chat = data.get("about_chat") is True and ABOUT_CHAT.search(question) is not None
    return full or question, about_chat


def in_danger(message, history=()):
    earlier = [t["content"] for t in history if t["role"] == "user"][-2:]
    content = f"Message: {message}"
    if earlier:
        content = "Earlier messages, for background:\n" + "\n".join(earlier) + f"\n\n{content}"
    return ask_json(DANGER_PROMPT, content, DANGER_SCHEMA).get("at_risk") is True


def being_abused(message):
    return ask_json(ABUSE_PROMPT, f"Message: {message}", ABUSE_SCHEMA).get("abused") is True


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
    message = question
    question, about_chat = understand(store, message, history)
    question = THIS_BOOK.sub("the Bhagavad Gita", question)      # search can't tell what "this" is
    previous = next((t["content"] for t in reversed(history) if t["role"] == "user"), None)
    kind, theme_name, searches = make_plan(question, previous)
    # Check the person's own words, not the rewritten ones, which could lose a warning sign.
    # Factual questions skip this because they can set it off by mistake.
    if kind != "text" and in_danger(message, history):
        return DANGER_REPLY, None
    # This runs for every kind: "Does the Gita say I must obey a husband who hits me?" is about both.
    # The rewritten question is checked too, as "should I forgive him?" says nothing by itself.
    if not about_chat and any(being_abused(m) for m in dict.fromkeys((message, question))):
        return ABUSE_REPLY, None
    if about_chat:
        return "", [*history, {"role": "system", "content": CHAT_SYSTEM},
                    {"role": "user", "content": message}]

    reference = extract_verse_reference(question)
    exact = exact_verse(store, reference) if reference else None
    if kind == "life" and not exact:
        theme = BY_NAME[theme_name]
        verse = pick_verse(store, theme, history)
        if verse:
            words = verse["document"].partition(": ")[2]
            system = f"{LIFE_SYSTEM}\n\nVerse {verse['id']}: {words}\nMeaning: {theme['meaning']}"
            if any(turn["content"] == ABUSE_REPLY for turn in history):
                system += AFTER_ABUSE
            return show_verse(verse), [{"role": "system", "content": system}, *history,
                                       {"role": "user", "content": message}]

    strict = kind == "other"
    found = candidates(store, question, () if strict else searches, strict=strict)
    if exact:
        found = [exact] + [p for p in found if p["id"] != exact["id"]]
    context = format_passages(found) or NO_PASSAGES
    opening = show_verse(exact) if exact else ""
    return opening, [{"role": "system", "content": TEXT_SYSTEM}, *history,
                     {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"}]
