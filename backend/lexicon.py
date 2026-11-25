"""English emotion lexicon for live-chat messages (phase 1: rule based).

Each message can carry several emotions. Tune freely - this file is meant to grow.
Later phases replace / augment this with a trained classifier.
"""
from __future__ import annotations

import re

EMOTIONS = ["funny", "hype", "shock", "sad", "love", "clip"]

EMOTION_LABELS = {
    "funny": "Funny",
    "hype": "Hype",
    "shock": "Shock",
    "sad": "Sad / F",
    "love": "Wholesome",
    "clip": "Clip request",
}

# --- unicode emoji -----------------------------------------------------------
# Note: 💀 and 😭 are used as "I'm dying laughing" in modern chat, so they're funny.
EMOJI_MAP: dict[str, list[str]] = {
    "funny": ["😂", "🤣", "💀", "☠", "😭", "😆", "😹", "🤡", "😅", "😝", "😜", "🙈"],
    "hype": ["🔥", "🚀", "💪", "🏆", "👑", "🐐", "😤", "🎉", "👏", "🙌", "⚡", "💯", "🥳", "😎", "🤩", "🫡"],
    "shock": ["😱", "😳", "🤯", "😮", "😲", "😨", "🫢", "👀", "😧", "⁉", "❓", "❗", "😦", "😯", "🫨", "😵"],
    "sad": ["😢", "😞", "💔", "😔", "😿", "😥", "😓", "🥲", "😩", "🙁", "☹", "🪦", "🕊"],
    "love": ["❤", "♥", "💖", "💕", "😍", "🥰", "💜", "💙", "💚", "💛", "🧡", "🫶", "😊", "🥺", "🤗", "💗", "😘"],
}
_EMOJI_LOOKUP: dict[str, str] = {}
for _emo, _chars in EMOJI_MAP.items():
    for _c in _chars:
        _EMOJI_LOOKUP[_c] = _emo

# --- custom emoji shortcuts (channel emotes + YouTube's built-in set) ---------
# Matched as substrings of the shortcut name, e.g. ':face-blue-laughing:' -> funny
CUSTOM_EMOJI_KEYWORDS: list[tuple[str, str]] = [
    ("clip", "clip"),
    ("laugh", "funny"), ("lol", "funny"), ("lul", "funny"), ("kek", "funny"), ("lmao", "funny"),
    ("haha", "funny"), ("rofl", "funny"), ("dead", "funny"), ("skull", "funny"), ("clown", "funny"),
    ("pog", "hype"), ("hype", "hype"), ("fire", "hype"), ("clap", "hype"), ("party", "hype"),
    ("letsgo", "hype"), ("gg", "hype"), ("win", "hype"), ("crown", "hype"), ("goat", "hype"),
    ("shock", "shock"), ("wow", "shock"), ("surpris", "shock"), ("omg", "shock"), ("wtf", "shock"),
    ("scream", "shock"), ("eyes", "shock"), ("monka", "shock"), ("what", "shock"),
    ("cry", "sad"), ("sad", "sad"), ("rip", "sad"), ("tear", "sad"), ("pain", "sad"),
    ("heart", "love"), ("love", "love"), ("hug", "love"), ("cute", "love"), ("wave", "love"),
]

# --- text patterns -------------------------------------------------------------
# Whole-message or word-level regexes, case-insensitive. Elongations (lmaooo) handled.
TEXT_PATTERNS: dict[str, list[str]] = {
    "clip": [
        r"\bclip+(?:\s*(?:it|that|this|pls|please))?\b", r"\bclipped\b", r"\bclipping\b",
        r"\bsomeone\s+clip\b", r"\bclip\s*farm",
    ],
    "funny": [
        r"\bl+o+l+\b", r"\bl+m+f*a+o+\b", r"\brofl\b", r"\b(?:a?ha){2,}h?\b", r"\bhe(?:he)+\b",
        r"\bxd+\b", r"\bkek+w?\b", r"\blu+l+\b", r"\bomegalul\b", r"\bi'?m\s+dead\b", r"\bdead+\b",
        r"\bdying\b", r"\bcrying\b", r"\bhilarious\b", r"\bfunny\b", r"\bbruh+\b", r"\bjoever\b",
        r"\bskull\b", r"\bclown\b", r"\bcringe\b", r"\b(?:i'?m\s+)?wheezing\b",
    ],
    "hype": [
        r"\bpog+(?:gers|champ|u|ers)?\b", r"\blet'?s+\s*g+o+\b", r"\blets+go+\b", r"\bw+\b",
        r"\bgoat(?:ed)?\b", r"\binsane\b", r"\bcracked\b", r"\bclutch\b", r"\bhuge\b", r"\bhype\b",
        r"\bfire\b", r"\bshe+sh\b", r"\bgg+\b", r"\bez+\b", r"\bbased\b", r"\bkin+g\b", r"\bbeast\b",
        r"\bfire+\b", r"\bsheesh\b", r"\bunreal\b", r"\bmonster\b", r"\bgod\s*like\b", r"\bpeak\b",
        r"\bsick\b", r"\bpopped\s+off\b", r"\b1v[2-5]\b", r"\bace\b",
        # sports / watchalongs
        r"\bg+o+a+l+\w*\b", r"\bgo+l+a+z+o+\b", r"\bgo+l+\b", r"\bsi+u+\b", r"\bva+mo+s+\b",
        r"\bwhat\s+a\s+(?:goal|save|shot|pass|strike|finish|play|hit|catch|six|block)\b",
        r"\bscreamer\b", r"\bbanger\b", r"\bworldie\b", r"\bhat\s*-?\s*trick\b", r"\bbicycle\s+kick\b",
        r"\bwe\s+(?:won|win)\b", r"\bchampions?\b", r"\bsix+\b", r"\bwicket\b", r"\btouchdown\b", r"\bbuzzer\s*beater\b",
    ],
    "shock": [
        r"\bno+\s*wa+y+\b", r"\bw+t+f+\b", r"\bwth\b", r"\bo+m+g+\b",
        r"\?{2,}", r"\bholy\b", r"\bwait\s+what\b", r"\bda+mn\b", r"\bbro\s+what\b",
        r"\bjesus\b", r"\bjeez\b", r"\bimpossible\b", r"\bunbelievable\b",
        r"\bscary\b", r"\bjump\s*scare\b", r"\bmonka\w*\b", r"\bsus\b", r"!{3,}",
    ],
    "sad": [
        r"^\s*f+\s*$", r"\brip\b", r"\bnoo+\b", r"\bsad+\b", r"\bpain\b", r"\bunlucky\b",
        r"^\s*l+\s*$", r"\bunlucko\b", r"\boof+\b", r"\bheartbreak\w*\b", r"\bdevastat\w*\b",
        r"\bnot\s+like\s+this\b", r"\bpress\s+f\b", r"\bso\s+close\b",
    ],
    "love": [
        r"\blove\b", r"\bcute\b", r"\bwholesome\b", r"<3+", r"\baw+\b", r"\bsweet\b",
        r"\bbless\w*\b", r"\bproud\b", r"\bty+\b", r"\bthank\s*(?:s|you)\b", r"\bheart\w*\b",
    ],
}
# Words that are only a reaction when they make up (almost) the whole message,
# e.g. "WHAT" / "yooo" / "huh??" - but not "what game is this".
SHORT_ONLY_PATTERNS: dict[str, list[str]] = {
    "shock": [r"\bwha+t+\b", r"\byo+\b", r"\bhuh+\b", r"\bnah+\b", r"\bhow+\b", r"\bbro+\b"],
    "sad": [r"\bwhy+\b"],
}
SHORT_MAX_WORDS = 3

_TEXT_RE = {emo: re.compile("|".join(pats), re.IGNORECASE) for emo, pats in TEXT_PATTERNS.items()}
_SHORT_RE = {emo: re.compile("|".join(pats), re.IGNORECASE) for emo, pats in SHORT_ONLY_PATTERNS.items()}

# --- noise filters ---------------------------------------------------------------
BOT_NAMES = {"nightbot", "streamelements", "streamlabs", "moobot", "fossabot", "wizebot", "botrix"}
GREETING_RE = re.compile(
    r"^\s*(?:hi+|hello+|hey+|yo+\s*chat|gm|good\s*(?:morning|evening|night)|first|"
    r"bye+|gn|goodnight|hola|sup|wassup|wsp|i\s*was\s*here+|early|hi+\s+\w+|hello+\s+\w+|"
    r"(?:hi|hello|hey)\s+from\s+[\w\s]+)\b[\s!.]*$",
    re.IGNORECASE,
)
POLL_RE = re.compile(r"^\s*[0-9]{1,2}\s*$")  # "1", "2" ... streamer polls / "type 1 if"
COMMAND_RE = re.compile(r"^\s*!")
_NORM_RE = re.compile(r"(.)\1{2,}")  # collapse elongations: lmaooooo -> lmaoo


def normalize(text: str) -> str:
    return _NORM_RE.sub(r"\1\1", text.lower().strip())


def is_noise(msg: dict) -> str | None:
    """Return a reason string if the message should be ignored for reactions."""
    if msg.get("r") == "owner":
        return "owner"
    if (msg.get("n") or "").lower().lstrip("@") in BOT_NAMES:
        return "bot"
    text = msg.get("x") or ""
    if COMMAND_RE.match(text):
        return "command"
    if not msg.get("e") and POLL_RE.match(text):
        return "poll"
    if not msg.get("e") and GREETING_RE.match(text):
        return "greeting"
    return None


def classify_text(msg: dict) -> set[str]:
    """Emotions from the words only (no emoji). Used to learn what emojis mean in a channel."""
    found: set[str] = set()
    text = msg.get("x") or ""
    if text:
        for emo, rx in _TEXT_RE.items():
            if rx.search(text):
                found.add(emo)
        if len(text.split()) <= SHORT_MAX_WORDS:
            for emo, rx in _SHORT_RE.items():
                if rx.search(text):
                    found.add(emo)
    return found


# skin tones and the emoji variation selector: 🙏🏾 and 🙏 are the same reaction
_EMOJI_STRIP_RE = re.compile("[🏻-🏿️‍]")


def _is_emoji_char(ch: str) -> bool:
    o = ord(ch)
    if 0x1F3FB <= o <= 0x1F3FF:      # skin-tone modifier belongs to the emoji before it
        return False
    return ch in _EMOJI_LOOKUP or 0x1F000 <= o <= 0x1FAFF or 0x2600 <= o <= 0x27BF


def norm_emoji(tok: str) -> str:
    if tok.startswith(":"):
        return tok.lower()
    return _EMOJI_STRIP_RE.sub("", tok) or tok


def emoji_tokens(msg: dict) -> list[str]:
    """Distinct emoji in a message: channel emotes (':_name:'), unicode emoji from the emoji runs
    and emoji typed inside the text. Normalized (skin tone / variation selector removed)."""
    out: list[str] = []
    for tok in msg.get("e") or []:
        if tok:
            out.append(norm_emoji(tok))
    for ch in msg.get("x") or "":
        if _is_emoji_char(ch):
            out.append(norm_emoji(ch))
    return list(dict.fromkeys(out))


def default_emoji_emotion(tok: str) -> str | None:
    """What the built-in lexicon thinks an emoji / emote means (None = unknown)."""
    if tok.startswith(":"):
        for kw, emo in CUSTOM_EMOJI_KEYWORDS:
            if kw in tok:
                return emo
        return None
    return _EMOJI_LOOKUP.get(tok) or _EMOJI_LOOKUP.get(tok.replace("️", ""))


def emoji_emotions(toks: list[str], learned: dict[str, str | None] | None = None) -> set[str]:
    """Emotions carried by emoji. `learned` (channel / stream profile) overrides the lexicon:
    e.g. in one community 😭 means laughing, in another it means sad; an emote like
    ':_channelpog:' gets a meaning only from how the audience uses it."""
    found = set()
    for tok in toks:
        if learned and tok in learned:
            emo = learned[tok]
        else:
            emo = default_emoji_emotion(tok)
        if emo:
            found.add(emo)
    return found


def classify(msg: dict, learned_emoji: dict[str, str | None] | None = None) -> set[str]:
    """Emotions expressed by one chat message (may be empty)."""
    return classify_text(msg) | emoji_emotions(emoji_tokens(msg), learned_emoji)


# =============================================================================
# Language-independent signals (work for any chat, any language)
# =============================================================================
_ELONG_RE = re.compile(r"([^\W\d_])\1{2,}", re.IGNORECASE)   # goallll, viniiii, yesss
_EXCL_RE = re.compile(r"[!?]{3,}")
_TOKEN_RE = re.compile(r"[^\W\d_][\w']*", re.UNICODE)
_RUN_RE = re.compile(r"(.)\1+")

# Very common words that never mean "reaction". English + common Hinglish fillers,
# because many English-language streams have Hinglish / Spanglish chats.
STOPWORDS = set("""
a an the and or but if so to of in on at for from by with as is are was were be been am do does did
i me my you your he she it its we us our they them their this that these those there here what which who
whom when where why how not no yes just like get got go going can could will would should have has had
im u ur pls please one all any some more most very too also than then now still even only really
bhai bro bhaiya yaar ka ki ke ko hai hain ho hoga tha thi the ye yeh woh wo kya kyu kyun kaise mai main
mein me mera meri tera teri apna aur bhi na nahi nhi toh to se pe par ek kar karo kr raha rahi rhe
sir bro chat stream streamer guys guy man dude hello hi hey
""".split())


def excitement(msg: dict) -> bool:
    """Typing style that signals excitement regardless of language:
    stretched words, ALL CAPS, !!!/???, or an emoji burst."""
    text = msg.get("x") or ""
    if _ELONG_RE.search(text) or _EXCL_RE.search(text):
        return True
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 4 and sum(c.isupper() for c in letters) / len(letters) >= 0.7:
        return True
    return len(msg.get("e") or []) >= 3


def tokens(msg: dict) -> set[str]:
    """Normalized word tokens + emoji tokens for burst discovery.
    Elongations are folded (goallll / goaal -> goal, viniiii -> vini) so variants count together."""
    out = set()
    for w in _TOKEN_RE.findall((msg.get("x") or "").lower()):
        w = _RUN_RE.sub(r"\1", w)
        if len(w) >= 2 and w not in STOPWORDS:
            out.add(w)
    for e in msg.get("e") or []:
        if e:
            out.add(norm_emoji(e))
    return out
