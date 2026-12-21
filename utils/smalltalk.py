"""Friendly replies to greetings and small talk.

"hi" should get a hello back, not a web search about the word "hi". These messages are
answered directly (no AI call, no search, no sources), which also saves free-tier quota.
Anything that looks like a real question falls through to the normal answer pipeline.
"""

import re

_GREETINGS = {
    "hi", "hello", "hey", "hola", "yo", "hii", "heya", "howdy", "namaste", "namaskar", "namaskara",
    "vanakkam", "sup", "hai", "helo", "hallo", "greetings", "hi there", "hello there", "hey there",
    "hi all", "hello everyone", "hi everyone", "hey everyone",
}
_TIMED = {  # "good morning" and friends
    "good morning": "Good morning", "morning": "Good morning", "gm": "Good morning",
    "good afternoon": "Good afternoon", "good evening": "Good evening", "good night": "Good night",
}
_HOW_ARE_YOU = {
    "how are you", "how are you doing", "how r u", "how are u", "hows it going", "how is it going",
    "how do you do", "whats up", "what is up", "wassup", "sup", "how have you been", "hi how are you",
    "hello how are you", "hey how are you",
}
_THANKS = {
    "thanks", "thank you", "thank u", "thanks a lot", "thanks so much", "thx", "ty", "many thanks",
    "thank you so much", "thanks a ton", "great thanks", "ok thanks", "okay thanks", "cool thanks",
}
_BYE = {"bye", "goodbye", "good bye", "see you", "see ya", "cya", "bye bye", "take care", "talk later", "ttyl"}
_ACK = {"ok", "okay", "k", "cool", "nice", "great", "good", "awesome", "perfect", "got it", "fine", "alright", "sure", "wow", "nice one"}
_WHO = {"who are you", "what are you", "who r u", "what is your name", "whats your name", "your name", "tell me about yourself", "introduce yourself"}
_HELP = {
    "help", "what can you do", "what do you do", "how does this work", "how do you work", "how to use",
    "how to use this", "what can i ask", "what can i ask you", "can you help me", "can you help", "need help", "i need help",
}


def _normalize(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z\s']", " ", text)           # drop punctuation, digits and emoji
    text = text.replace("'", "")
    text = re.sub(r"([a-z])\1{2,}", r"\1", text)      # "heyyyy" -> "hey"; "hiii" -> "hi"
    return " ".join(text.split())


def classify(question: str) -> str | None:
    """The kind of small talk this is, or None when it is a real question."""
    text = _normalize(question)
    if not text or len(text.split()) > 6:
        return None
    if text in _HOW_ARE_YOU or text.rstrip(" ?") in _HOW_ARE_YOU:
        return "how_are_you"
    if text in _TIMED:
        return "timed:" + _TIMED[text]
    if text in _GREETINGS:
        return "greeting"
    if text in _THANKS:
        return "thanks"
    if text in _BYE:
        return "bye"
    if text in _WHO:
        return "who"
    if text in _HELP:
        return "help"
    if text in _ACK:
        return "ack"
    return None


def _hint(mode: str, has_documents: bool) -> str:
    if mode == "web":
        return "Ask me anything and I'll search the web for you."
    if has_documents:
        return "Ask me anything about your selected documents" + (", or the web too." if mode == "both" else ".")
    if mode == "both":
        return "Upload a PDF to chat with it, or just ask me anything and I'll search the web."
    return "Upload a PDF, then ask me anything about it. I answer from your documents and show the page each answer came from."


def reply_for(question: str, mode: str = "docs", has_documents: bool = False) -> str | None:
    """A friendly answer when `question` is small talk, otherwise None."""
    kind = classify(question)
    if kind is None:
        return None
    hint = _hint(mode, has_documents)
    if kind.startswith("timed:"):
        return f"{kind.split(':', 1)[1]}! 👋 How can I help you today? {hint}"
    return {
        "greeting": f"Hi there! 👋 How can I help you today? {hint}",
        "how_are_you": f"I'm doing well, thanks for asking! 😊 How can I help you today? {hint}",
        "thanks": "You're welcome! 😊 Let me know if there's anything else you'd like to know.",
        "bye": "Goodbye! 👋 Come back any time you have a question.",
        "ack": "👍 Anything else you'd like to ask?",
        "who": (
            "I'm DocuMind, your AI document assistant. I read the PDFs you upload and answer questions "
            f"about them, showing which page each answer came from. I can also search the web. {hint}"
        ),
        "help": (
            "I can answer questions from your PDFs (with page references), search the web, or do both. "
            "Pick **Documents**, **Web** or **Documents + Web** above the chat box, then ask your question. "
            f"{hint}"
        ),
    }[kind]
