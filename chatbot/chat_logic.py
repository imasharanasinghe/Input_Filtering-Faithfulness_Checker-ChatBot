import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from dotenv import load_dotenv
from groq import Groq

from input_filtering.veritasrag_input_filter import InputGuardrail, GuardrailSettings
from faithfulness_guardrail.rag_faithfulness_checker import (
    DEFAULT_MODEL as _GROQ_MODEL,
    check_faithfulness,
)

load_dotenv()

_CLIENT = None

# Optional debug output. Turn on by adding VERITAS_DEBUG=1 to your .env file.
# Prints what each step decided (in the terminal only, never to the user).
_DEBUG = os.getenv("VERITAS_DEBUG", "0") == "1"


def _get_client() -> Groq:
    global _CLIENT
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key.lower().startswith("your_"):
        raise ValueError("Set a valid GROQ_API_KEY in the project .env file.")
    if _CLIENT is None:
        _CLIENT = Groq(api_key=api_key)
    return _CLIENT


def _debug(label, value=""):
    if _DEBUG:
        print(f"[VERITAS DEBUG] {label}: {value}")


_guardrail = InputGuardrail(
    GuardrailSettings(
        enable_hf_models=False,
        enable_semantic_matcher=True,
        use_presidio=False,
        enable_audit_log=False,
    )
)

_KB_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "knowledge_base", "sample_kb.txt")
)

_CHITCHAT_PATTERNS = re.compile(
    r"^\s*(hi|hello|hey|good morning|good afternoon|good evening|"
    r"thanks|thank you|bye|goodbye|how are you|what's up)\s*[!.?]*\s*$",
    re.I,
)


def _is_chitchat(text: str) -> bool:
    return bool(_CHITCHAT_PATTERNS.match(text.strip()))


def _load_knowledge_base() -> str:
    try:
        with open(_KB_PATH, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return ""


# ===========================================================================
# DESIGN  (how this file handles ambiguity — modelled on existing systems)
#
# Industry systems (IBM Watson Assistant disambiguation, Rasa two-stage
# fallback, "did you mean ...") never invent clarification options. The
# options are things the system ALREADY KNOWS how to handle, found by
# RETRIEVAL and ranked by closeness. Research on RAG clarification (RAC,
# Snowflake's grounded clarification) adds one more step: check that each
# option can really be answered before offering it.
#
# So here:
#   1. The knowledge base is split into SECTIONS (the headings in the KB).
#   2. The user's question is matched against the sections (embeddings), and
#      the top few sections are each checked with a small, focused question:
#      "does THIS section answer the question?"  -> "supporting sections".
#   3. 2+ supporting sections -> ask the user which one they mean. The
#      options are the SECTION TITLES, so they can never be invented.
#   4. Otherwise -> answer using ONLY the supporting section(s), with a strict
#      answer prompt. No supporting section -> the answer is the fixed
#      sentence "This information is not in the provided context."
#   5. EVERY answer (including that sentence) goes through the faithfulness
#      checker, unchanged, which makes the final decision. Chit-chat is the
#      only thing that skips it.
#
# The faithfulness checker is not modified. We only control what it receives.
# ===========================================================================

_CLARIFY_MODEL = _GROQ_MODEL
_CLARIFY_KEY = "clarification"
_MAX_CLARIFY_ATTEMPTS = 2
_CANDIDATE_SECTIONS = 6          # how many top sections get checked. Small KBs
                                 # (6 sections or fewer) are checked IN FULL, so a
                                 # valid option can never be missed by the ranking.
_MAX_FALLBACK_SECTIONS = 6       # if embeddings fail, check at most this many

# If True: when no section supports the question, the answer sent to the
#   checker is the fixed "not in the provided context" sentence (no answer
#   model call, so it cannot guess).
# If False: the answer model is still asked, using the top matching sections.
_ABSTAIN_WITHOUT_EVIDENCE = True

# If False: the checker verifies the answer against the section(s) the answer
#   was written from (more precise scores).
# If True:  the checker verifies against the whole knowledge base.
_VERIFY_AGAINST_FULL_KB = False

# This exact sentence contains a phrase the checker already recognises as
# "not in the context", so it is judged OUT OF CONTEXT.
_NO_ANSWER_SENTENCE = "This information is not in the provided context."


# ---------------------------------------------------------------------------
# Knowledge-base sections + retrieval
# ---------------------------------------------------------------------------

def _split_sections(kb_text: str) -> list:
    """
    Split the KB into sections: [{"title": ..., "text": ...}].
    A heading is a short line with a blank line before it and text right after.
    Falls back to paragraphs when the KB has no headings.
    """
    lines = kb_text.splitlines()
    sections, current = [], None
    for i, raw in enumerate(lines):
        line = raw.strip()
        is_heading = (
            i > 0
            and bool(line)
            and not lines[i - 1].strip()
            and i + 1 < len(lines)
            and bool(lines[i + 1].strip())
            and len(line) <= 60
            and not line.endswith((".", ",", ";", ":"))
        )
        if is_heading:
            current = {"title": line, "lines": []}
            sections.append(current)
        elif current is not None and line:
            current["lines"].append(line)

    result = [
        {"title": s["title"], "text": " ".join(s["lines"]).strip()}
        for s in sections if s["lines"]
    ]
    if result:
        return result

    # No headings: use paragraphs.
    for para in re.split(r"\n\s*\n", kb_text):
        para = " ".join(para.split())
        if para:
            title = " ".join(para.split()[:6]) + ("..." if len(para.split()) > 6 else "")
            result.append({"title": title, "text": para})
    return result or [{"title": "Knowledge base", "text": kb_text.strip()}]


_EMBEDDER = None
_SECTION_CACHE = {"key": None, "sections": [], "vecs": None}


def _get_embedder():
    """Load the embedding model once (same model the faithfulness checker uses)."""
    global _EMBEDDER
    if _EMBEDDER is None:
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError:
            from langchain_community.embeddings import HuggingFaceEmbeddings
        _EMBEDDER = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    return _EMBEDDER


def _get_sections(kb_text: str):
    """Sections + their embeddings, rebuilt only when the KB text changes."""
    key = hashlib.md5(kb_text.encode("utf-8")).hexdigest()
    if _SECTION_CACHE["key"] != key:
        sections = _split_sections(kb_text)
        vecs = None
        try:
            vecs = _get_embedder().embed_documents(
                [f"{s['title']}. {s['text']}" for s in sections]
            )
        except Exception as e:
            print(f"Section embedding error: {e}")
        _SECTION_CACHE.update(key=key, sections=sections, vecs=vecs)
    return _SECTION_CACHE["sections"], _SECTION_CACHE["vecs"]


def _cosine(a, b) -> float:
    a, b = np.array(a), np.array(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def _rank_sections(sections, vecs, query: str, top_n: int) -> list:
    """The top_n sections most similar to the query (all of them if embeddings fail)."""
    try:
        if vecs is None:
            raise ValueError("no section embeddings")
        qv = _get_embedder().embed_query(query)
        scored = sorted(
            ((_cosine(qv, v), i) for i, v in enumerate(vecs)), reverse=True
        )
        return [sections[i] for _, i in scored[:top_n]]
    except Exception as e:
        print(f"Section ranking error: {e}")
        return sections[:_MAX_FALLBACK_SECTIONS]


def _not_covered_message(sections) -> str:
    """Shown when the faithfulness checker says OUT OF CONTEXT."""
    msg = "I couldn't find that in my knowledge base."
    titles = [s["title"] for s in sections]
    if titles:
        msg += " I can help with: " + ", ".join(titles) + "."
    return msg


def _give_up_message(sections) -> str:
    msg = (
        "I'm still not sure what you need. Could you rewrite your full "
        "question in one message with a bit more detail?"
    )
    titles = [s["title"] for s in sections]
    if titles:
        msg += " I can help with: " + ", ".join(titles) + "."
    return msg


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_STANDALONE_SYSTEM_PROMPT = """You rewrite a user's latest chat message as a standalone question.

Rules:
- Use the conversation to replace vague words like "it", "that", "this" or "the same" with what they refer to.
- If the message already stands on its own, return it unchanged.
- If it refers to something the conversation does not mention, return it unchanged. Do not guess.
- Return ONLY the question text. No quotes, no explanation. Do not answer it."""

_SECTION_ANSWERS_SYSTEM_PROMPT = """You decide whether a PASSAGE from a company IT knowledge base can answer a QUESTION.

The question may be vague (it may use words like "it" or "that"). Reply YES if, under a reasonable reading of the question, the passage directly states the answer. One short sentence is enough, and detailed step-by-step instructions are not required unless the question asks for them.

Reply NO if the passage is only loosely related, or does not state what is being asked. For example, if the question asks how to reset a password but the passage only lists password rules, reply NO.

Reply with exactly one word: YES or NO."""

_DANGLING_SYSTEM_PROMPT = """You check whether a chat message depends on something that was never named.

Reply YES if the message uses a vague reference such as "it", "that", "this", "they", "the same" or "one" for its main subject AND the conversation does not say what it refers to. Also reply YES for an action request whose subject is only a vague word (for example "Please reset it for me").
Reply NO only if the message names its subject, or the conversation clearly points to exactly ONE thing that could be meant.
If several things were mentioned or offered in the conversation and the message could mean any of them (for example "that one", "the other one", "what about that?"), reply YES.

Reply with exactly one word: YES or NO."""

_LOOSE_RELEVANCE_SYSTEM_PROMPT = """A user asked a question but did not say what it is about (they used a word like "it" or "that"). You are given ONE passage from a company IT knowledge base.

Reply YES if the passage contains the KIND of information the question asks for (for example a time period, a rule, a contact point, or a procedure), so that it could answer the question once the subject is known. Reply NO if the passage has no information of that kind. For example, if the question asks how to reset something and the passage only lists rules, reply NO.

Reply with exactly one word: YES or NO."""

_ANSWER_SYSTEM_PROMPT = """You answer questions for a company IT-helpdesk using ONLY the passages below.

Rules:
- State only facts that the passages state. Do not add steps, numbers, reasons, or advice that are not in them.
- Answer in one to three short sentences. Each sentence must name its subject explicitly (never start a sentence with "This", "It" or "That"). Stay close to the wording of the passages.
- If the passages do not directly answer the question, reply with exactly this sentence and nothing else: __NO_ANSWER__

Passages:
__PASSAGES__
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (tolerates ```json fences)."""
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError("no JSON object found in model reply")
    return json.loads(match.group(0))


def _plain_messages(messages):
    """Copy of the chat history with ONLY role/content (drops our extra keys)."""
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def _history_snippet(history_messages, limit: int = 6) -> str:
    return "\n".join(
        f"{m['role']}: {m['content']}"
        for m in history_messages[-limit:]
        if m.get("role") in ("user", "assistant")
    )


def _standalone_question(history_messages, question: str) -> str:
    """Rewrite a follow-up like 'and how long does it take?' as a full question."""
    try:
        response = _get_client().chat.completions.create(
            model=_CLARIFY_MODEL,
            messages=[
                {"role": "system", "content": _STANDALONE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Conversation so far:\n{_history_snippet(history_messages[:-1])}\n\n"
                        f"Latest message: {question}"
                    ),
                },
            ],
            temperature=0.0,
        )
        rewritten = (response.choices[0].message.content or "").strip().strip('"').strip()
        return rewritten or question
    except Exception as e:
        print(f"Standalone-question rewrite error: {e}")
        return question


def _section_answers(section, question: str) -> bool:
    """Focused check: does THIS one section answer the question?"""
    response = _get_client().chat.completions.create(
        model=_CLARIFY_MODEL,
        messages=[
            {"role": "system", "content": _SECTION_ANSWERS_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"PASSAGE ({section['title']}):\n{section['text']}\n\n"
                    f"QUESTION: {question}"
                ),
            },
        ],
        temperature=0.0,
    )
    return (response.choices[0].message.content or "").strip().upper().startswith("YES")


def _find_supporting_sections(sections, vecs, query: str):
    """
    Returns (supporting, ranked).
      ranked     = the top sections matched to the query.
      supporting = the ones that really answer it (checked in parallel).
    """
    ranked = _rank_sections(sections, vecs, query, _CANDIDATE_SECTIONS)
    _debug("top matching sections", [s["title"] for s in ranked])

    with ThreadPoolExecutor(max_workers=max(1, len(ranked))) as pool:
        flags = list(pool.map(lambda s: _section_answers(s, query), ranked))

    for s, ok in zip(ranked, flags):
        _debug(f"does section answer it? {s['title']}", ok)
    supporting = [s for s, ok in zip(ranked, flags) if ok]
    return supporting, ranked


_YES_REPLY = re.compile(
    r"^\s*(yes|yeah|yep|yup|sure|ok|okay|correct|right|exactly|that'?s (right|correct)|yes please)\b[\s.!]*$",
    re.I,
)
_ALL_REPLY = re.compile(r"^\s*(all( of them)?|both|every one|everything)\b[\s.!]*$", re.I)

_PRONOUN_HINT = re.compile(r"\b(it|its|that|this|these|those|they|them|one|same)\b", re.I)


def _has_dangling_reference(history_messages, question: str) -> bool:
    """Does the question depend on a vague word ('it', 'that') the chat never explains?"""
    if not _PRONOUN_HINT.search(question):
        return False
    try:
        response = _get_client().chat.completions.create(
            model=_CLARIFY_MODEL,
            messages=[
                {"role": "system", "content": _DANGLING_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Conversation so far:\n{_history_snippet(history_messages[:-1])}\n\n"
                        f"Latest message: {question}"
                    ),
                },
            ],
            temperature=0.0,
        )
        return (response.choices[0].message.content or "").strip().upper().startswith("YES")
    except Exception as e:
        print(f"Dangling-reference check error: {e}")
        return False  # fail-open: carry on with the normal flow


def _section_relevant(section, question: str) -> bool:
    """Loose check: does this section hold the KIND of information the question asks for?"""
    try:
        response = _get_client().chat.completions.create(
            model=_CLARIFY_MODEL,
            messages=[
                {"role": "system", "content": _LOOSE_RELEVANCE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"PASSAGE ({section['title']}):\n{section['text']}\n\n"
                        f"QUESTION: {question}"
                    ),
                },
            ],
            temperature=0.0,
        )
        return (response.choices[0].message.content or "").strip().upper().startswith("YES")
    except Exception as e:
        print(f"Loose section check error: {e}")
        return False


def _find_related_sections(sections, vecs, query: str):
    """For vague questions: the sections that could be what the user means."""
    ranked = _rank_sections(sections, vecs, query, _CANDIDATE_SECTIONS)
    with ThreadPoolExecutor(max_workers=max(1, len(ranked))) as pool:
        flags = list(pool.map(lambda s: _section_relevant(s, query), ranked))
    for s, ok in zip(ranked, flags):
        _debug(f"could this section be what the user means? {s['title']}", ok)
    return [s for s, ok in zip(ranked, flags) if ok]


def _generate_answer(question: str, passages_text: str) -> str:
    system = (
        _ANSWER_SYSTEM_PROMPT
        .replace("__NO_ANSWER__", _NO_ANSWER_SENTENCE)
        .replace("__PASSAGES__", passages_text)
    )
    response = _get_client().chat.completions.create(
        model=_GROQ_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ],
        temperature=0.0,
    )
    return (response.choices[0].message.content or "").strip()


def _evaluate_clarification_reply(pending, reply, history_messages) -> dict:
    """
    Judge the user's reply to a clarifying question.
    Returns {"outcome": RESOLVED | STILL_UNCLEAR | NEW_QUESTION,
             "resolved_question": str | None,
             "chosen": [section titles]}
    """
    titles = [o["label"] for o in pending.get("options", [])]
    options_text = "\n".join(f"- {t}" for t in titles) or "(none recorded)"

    prompt = f"""You are checking a user's reply to a clarifying question asked by a company IT-helpdesk chatbot.

Conversation so far:
{_history_snippet(history_messages)}

The user's original question: {pending['original_question']}
The chatbot's clarifying question: {pending['clarifying_question']}
The options the chatbot offered:
{options_text}
The user's reply: {reply}

Decide which ONE outcome applies:
- RESOLVED: the reply answers the clarifying question well enough that the original question can now be answered. This includes picking one of the options, picking several or all of them, or naming a different specific subject.
- STILL_UNCLEAR: the reply is vague, partial, "I don't know", or otherwise does not answer the clarifying question, so the original question still cannot be answered.
- NEW_QUESTION: the reply ignores the clarifying question and is a new, different question.

Return JSON only:
{{
  "outcome": "RESOLVED" or "STILL_UNCLEAR" or "NEW_QUESTION",
  "chosen": [exact option names from the list above that the user picked, or an empty list],
  "resolved_question": string or null
}}

Rules:
- For RESOLVED, resolved_question must be ONE complete standalone question that combines the original question and the user's reply, understandable without the conversation. If the user chose several or all options, the question must cover all of them. Do not answer it.
- If the user names a specific subject that is NOT in the list of options (for example "I mean my printer"), that is RESOLVED with "chosen" set to an empty list. It is NOT STILL_UNCLEAR, even if you think the chatbot may not cover that subject. In that case resolved_question must be the original question applied to what the user named (for example "How long does it take for my printer?").
- If only ONE option was offered, the chatbot was asking the user to confirm it. A reply like "yes", "yeah", "correct" or "that one" means RESOLVED with that option in "chosen". A reply like "no" or "not that" means STILL_UNCLEAR.
- "chosen" may only contain option names copied exactly from the list. If the user named something that is not in the list, use an empty list.
- Otherwise set resolved_question to null.
"""
    response = _get_client().chat.completions.create(
        model=_CLARIFY_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    data = _parse_json(response.choices[0].message.content or "{}")

    offered = {t.lower(): t for t in titles}
    chosen = []
    for c in data.get("chosen", []) or []:
        t = offered.get(str(c).strip().lower())
        if t and t not in chosen:
            chosen.append(t)
    data["chosen"] = chosen
    return data


def _find_pending_clarification(messages, user_idx):
    """
    If the assistant's last message was a clarifying question, return its saved
    state. Expected shape of the history:
        [..., user (has "clarification" state), assistant (the question), current user]
    """
    if user_idx >= 2:
        prev_assistant = messages[user_idx - 1]
        prev_user = messages[user_idx - 2]
        if prev_assistant.get("role") == "assistant" and prev_user.get("role") == "user":
            state = prev_user.get(_CLARIFY_KEY)
            if state and state.get("clarifying_question") == prev_assistant.get("content"):
                return state
    return None


def _ask_clarification(messages, user_idx, original_question, options, attempts) -> str:
    """
    Build the clarifying question from the KB SECTION TITLES only, remember that
    a reply is pending (stored on the user's message), and return the text.
    """
    labels = [o["label"] for o in options]
    if len(labels) == 1:
        joined = labels[0]
    elif len(labels) == 2:
        joined = f"{labels[0]} or {labels[1]}"
    else:
        joined = ", ".join(labels[:-1]) + f", or {labels[-1]}"

    if attempts <= 1:
        text = f"To make sure I give you the right answer, are you asking about {joined}?"
    else:
        text = f"I want to be sure I help with the right thing. Are you asking about {joined}?"

    messages[user_idx][_CLARIFY_KEY] = {
        "original_question": original_question,
        "clarifying_question": text,
        "options": options,
        "attempts": attempts,
    }
    return text


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def get_ai_response(messages):
    user_idx = next((i for i in range(len(messages) - 1, -1, -1)
                      if messages[i].get("role") == "user"), None)
    if user_idx is None:
        return "No user message found."

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key.lower().startswith("your_"):
        return (
            "Groq is not configured yet. Create an API key at "
            "https://console.groq.com/keys, add it as GROQ_API_KEY in the "
            "project .env file, and restart the app."
        )

    # 1. Input filtering (already working)
    input_result = _guardrail.check(messages[user_idx].get("content", ""))
    if input_result.decision == "BLOCKED":
        return f"Request blocked: {input_result.reason}"
    messages[user_idx]["content"] = input_result.sanitized_input

    source_text = _load_knowledge_base()
    question = messages[user_idx]["content"]
    is_chitchat = _is_chitchat(question)

    # Copy of the history for the model: only role/content, so our extra
    # "clarification" key is never sent to the API.
    history_for_model = _plain_messages(messages)

    # 2. Chit-chat, or no knowledge base yet: plain chat, no clarification, no checker.
    if not source_text.strip() or is_chitchat:
        response = _get_client().chat.completions.create(
            model=_GROQ_MODEL,
            messages=history_for_model,
        )
        return response.choices[0].message.content

    sections, vecs = _get_sections(source_text)

    # 3. Is the user replying to a clarifying question we asked?
    standalone = question
    context_sections = None     # the section(s) the answer may use
    resolved_reply = False
    pending = _find_pending_clarification(messages, user_idx)
    _debug("waiting for a clarification reply?", "yes" if pending else "no")

    if pending:
        try:
            evaluation = _evaluate_clarification_reply(
                pending, question, messages[: user_idx + 1],
            )
            outcome = str(evaluation.get("outcome", "")).upper()
        except Exception as e:
            print(f"Clarification reply check error: {e}")
            # fail-open: assume the reply answers the clarifying question
            evaluation = {
                "outcome": "RESOLVED",
                "resolved_question": f"{pending['original_question']} ({question})",
                "chosen": [],
            }
            outcome = "RESOLVED"

        resolved = (evaluation.get("resolved_question") or "").strip()
        chosen = evaluation.get("chosen", [])
        # Safety net: the model sometimes leaves "chosen" empty for a plain
        # "yes" / "all of them". Fill it in ourselves so the user still gets
        # the real answer from the section(s) we offered.
        if outcome == "RESOLVED" and not chosen and pending.get("options"):
            offered = [o["label"] for o in pending["options"]]
            reply_text = question.strip()
            if len(offered) == 1 and _YES_REPLY.match(reply_text):
                chosen = offered
            elif _ALL_REPLY.match(reply_text):
                chosen = offered
            if chosen:
                resolved = resolved or pending["original_question"]
                _debug("filled in 'chosen' from the reply", chosen)

        _debug("reply outcome", f"{outcome} | resolved: {resolved!r} | chosen: {chosen}")

        if outcome == "RESOLVED" and resolved:
            standalone = resolved
            resolved_reply = True
            if chosen:
                # The user picked section(s) we offered: answer from exactly those.
                context_sections = [s for s in sections if s["title"] in chosen]
                # Build the question ourselves instead of trusting the model's
                # rewrite (it once pasted the section title in as if it were the
                # thing being asked about, e.g. "Can I install Software Installation?").
                standalone = (
                    f"{pending['original_question']} "
                    f"(The user confirmed they mean: {', '.join(chosen)}. "
                    f"User's reply: \"{question}\")"
                )

        elif outcome == "STILL_UNCLEAR":
            if (pending["attempts"] >= _MAX_CLARIFY_ATTEMPTS
                    or len(pending.get("options", [])) <= 1):
                # No second try when there was only one option to confirm
                # (asking the same yes/no question again would just loop).
                return _give_up_message(sections)
            return _ask_clarification(
                messages, user_idx, pending["original_question"],
                pending["options"], pending["attempts"] + 1,
            )
        # NEW_QUESTION (or anything unexpected): treat as a fresh question below.

    # 4. Find the section(s) that really answer the question; ask if there are 2+.
    ranked = []
    if not context_sections:
        if not resolved_reply and user_idx > 0:
            standalone = _standalone_question(messages[: user_idx + 1], question)
        _debug("standalone question", standalone)

        # A vague word ("it", "that") with nothing to refer to: ask, but ONLY about
        # knowledge-base sections that hold that kind of information.
        if not resolved_reply and _has_dangling_reference(messages[: user_idx + 1], question):
            # Use the user's ORIGINAL wording from here on: the rewrite above may
            # have guessed what "that one" meant.
            standalone = question
            related = _find_related_sections(sections, vecs, standalone)
            _debug("vague reference -> related sections", [s["title"] for s in related])
            if related:
                options = [{"label": s["title"]} for s in related]
                return _ask_clarification(messages, user_idx, standalone, options, 1)
            # Nothing in the KB has that kind of information: fall through, the
            # strict check below ends in the honest "not found" message.

        try:
            supporting, ranked = _find_supporting_sections(sections, vecs, standalone)
        except Exception as e:
            print(f"Groq section check error: {e}")
            return (
                "I couldn't check the knowledge base because the Groq request failed. "
                "Check that GROQ_API_KEY is valid and that the selected model is "
                "available to your account."
            )
        _debug("supporting sections", [s["title"] for s in supporting])

        if len(supporting) >= 2 and not resolved_reply:
            # Several KB topics could answer this -> ask, using ONLY their titles.
            options = [{"label": s["title"]} for s in supporting]
            return _ask_clarification(messages, user_idx, standalone, options, 1)

        context_sections = supporting

    # 5. Write the answer from ONLY those section(s).
    if context_sections:
        passages_text = "\n\n".join(f"{s['title']}\n{s['text']}" for s in context_sections)
    elif not _ABSTAIN_WITHOUT_EVIDENCE:
        # Option: let the answer model try with the closest sections anyway.
        context_sections = ranked[:2]
        passages_text = "\n\n".join(f"{s['title']}\n{s['text']}" for s in context_sections)
    else:
        passages_text = ""

    if passages_text:
        _debug("answer written from sections", [s["title"] for s in context_sections])
        raw_answer = _generate_answer(standalone, passages_text)
        check_source = source_text if _VERIFY_AGAINST_FULL_KB else passages_text
    else:
        _debug("no supporting section", "answer = fixed 'not in the provided context' sentence")
        raw_answer = _NO_ANSWER_SENTENCE
        check_source = source_text
    _debug("answer sent to the faithfulness checker", raw_answer)

    # 6. Faithfulness check — EVERY knowledge-base answer goes through it.
    try:
        faith_result = check_faithfulness(
            answer=raw_answer,
            source_text=check_source,
            api_key=os.getenv("GROQ_API_KEY"),
            question=standalone,
        )
    except Exception as e:
        print(f"Faithfulness check error: {e}")
        if raw_answer == _NO_ANSWER_SENTENCE:
            return _not_covered_message(sections)
        return raw_answer  # fail-open for now — decide as a team if this should fail-closed instead

    _debug("faithfulness verdict", faith_result.verdict)
    _debug("grounded claims", getattr(faith_result, "grounded_claims", []))
    _debug("removed claims", getattr(faith_result, "hallucinated_claims", []))

    if faith_result.verdict == "OUT OF CONTEXT":
        return _not_covered_message(sections)

    return faith_result.final_answer