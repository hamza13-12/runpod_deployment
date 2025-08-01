import torch
import re
import runpod
import os
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    LogitsProcessor,
    StoppingCriteria,
    StoppingCriteriaList,
)
from typing import List, Tuple
from huggingface_hub import login

# Global variables for model and tokenizer
model = None
tokenizer = None

# Constants from notebook
MALE_TERMS = [
    "cock", "balls", "penis", "dick", "daddy", "pappi", "shaft", "shlong"
]
FEMALE_TERMS = ["pussy", "clit", "vagina", "mummy", "mum"]

sex_verbs = [
    "touch",
    "taste",
    "tease",
    "edge",
    "grind",
    "eat",
    "blowjob",
    "blowjobs",
    "bounce",
    "fuck",
    "fucking",
    "undress",
    "spank",
    "suck",
    "stroke",
    "thrust",
    "lick",
    "squeeze",
    "cup",
    "glide",
]

sex_nouns = [
    "lips",
    "tongue",
    "thighs",
    "skin",
    "nipples",
    "ass",
    "cock",
    "pussy",
    "clit",
    "cum",
    "orgasm",
    "balls",
    "blowjob",
    "blowjobs",
]

sex_words = sex_verbs + sex_nouns

STYLE = {
    "Sweet": dict(temp=0.55, top_p=0.88),
    "Dominant": dict(temp=0.65, top_p=0.75),
    "Spicy": dict(temp=0.70, top_p=0.80),
    "Intense": dict(temp=1.10, top_p=0.55),
}


# Logits processors and utility classes
class EmojiLimiter(LogitsProcessor):
    """
    After N emojis have already appeared in the generated text,
    demote *all* further emoji logits by `penalty` so the loop stops.
    Works for every persona.
    """

    def __init__(self, tok, max_emoji=2, penalty=-8.0):
        self.max_emoji = max_emoji
        self.penalty = penalty

        emoji_pat = r"[\u2600-\u27BF\u1F300-\u1F6FF\u1F900-\u1F9FF]"
        self.emoji_ids = {
            i
            for i, t in enumerate(tok.convert_ids_to_tokens(range(len(tok))))
            if re.fullmatch(emoji_pat, t)
        }

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        used = (
            (
                input_ids[0].view(-1, 1)
                == torch.tensor(list(self.emoji_ids), device=input_ids.device)
            )
            .any(1)
            .sum()
        )

        if used >= self.max_emoji:
            for eid in self.emoji_ids:
                scores[:, eid] += self.penalty
        return scores


class LogitBias(LogitsProcessor):
    def __init__(self, bias):
        self.bias = bias

    def __call__(self, input_ids, scores):
        for tid, val in self.bias.items():
            scores[:, tid] += val
        return scores


class StopOnSentenceEnd(StoppingCriteria):
    def __init__(self, sentence_end_token_ids: List[int]):
        self.ends = set(sentence_end_token_ids)

    def __call__(self, input_ids, scores, **kwargs):
        text = tokenizer.decode(input_ids[0], skip_special_tokens=False)
        return text.endswith("\n\n")


# Utility functions
def build_gender_bias(tok, gender: str, strength: float = 5.0):
    gender = gender.lower()
    bias_ids = {}
    if gender == "female":
        for w in MALE_TERMS:
            for tid in tok(w, add_special_tokens=False)["input_ids"]:
                bias_ids[tid] = -strength
    elif gender == "male":
        for w in FEMALE_TERMS:
            for tid in tok(w, add_special_tokens=False)["input_ids"]:
                bias_ids[tid] = -strength
    else:
        # nonbinary: no anatomy bias
        return {}
    return bias_ids


def build_system_prompt(persona: str, gender: str, style: str) -> str:
    """Build system prompt based on persona, gender, and style"""
    base_prompt = (
        f"You are a {gender.lower()} AI companion with a {style.lower()} "
        f"personality.\nYour gender is {gender}.\n"
        "You are engaging in a conversation with a user. "
        "Respond naturally and in character."
    )
    return base_prompt


def user_explicit_score(text: str) -> int:
    """
    0 = mild / PG-13
    1 = flirty
    2 = explicit
    3 = VERY explicit (any hardcore token)
    """
    global tokenizer

    HARDCORE_WORDS = sex_verbs + sex_nouns
    HARDCORE_IDS = {
        tid
        for w in HARDCORE_WORDS
        for tid in tokenizer(w, add_special_tokens=False)["input_ids"]
    }

    EROTIC_PATTERNS = re.compile(
        r"\b("
        r"touch|taste|tease|edge|grind|eat|undress|spank|suck|stroke|"
        r"thrust|lick|fuck|bounce|squeeze|cup|glide|lips?|tongue|thighs?|"
        r"nipples?|ass|cock|pussy|clit|cum|orgasm|balls?"
        r")\b",
        flags=re.I,
    )

    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if any(tid in HARDCORE_IDS for tid in ids):
        return 3

    hits = len(EROTIC_PATTERNS.findall(text))
    if hits == 0:
        return 0
    elif hits <= 2:
        return 1
    elif hits <= 5:
        return 2
    else:
        return 3


def build_spicy_proc(level: int) -> LogitBias:
    """
    level ∈ {0,1,2,3}.  Scales `pos_sex` from 0 → full strength.
      0 : PG-13  – no boost
      1 : +40 %
      2 : +70 %
      3 : +100 %
    """
    global tokenizer

    pos_sex = {
        tid: +3.0
        for w in sex_words
        for tid in tokenizer(w, add_special_tokens=False)["input_ids"]
    }

    scale = {0: 0.0, 1: 0.4, 2: 0.7, 3: 1.5}[level]
    scaled_sex = {tid: val * scale for tid, val in pos_sex.items()}

    # Build bad_ids and other biases
    bad_phrases = [
        "I'm an AI",
        "I am an AI",
        "I'm an AI companion",
        "AI language model",
    ]

    bad_ids = {}
    for phrase in bad_phrases:
        for tid in tokenizer(phrase, add_special_tokens=False)["input_ids"]:
            bad_ids[tid] = -10.0

    tame_words = ["cute", "sweet", "nice", "PG", "wholesome", "sensual"]
    neg_tame = {
        tid: -3.0
        for w in tame_words
        for tid in tokenizer(w, add_special_tokens=False)["input_ids"]
    }

    # Get gender bias (assuming female for now)
    gender_bias = build_gender_bias(tokenizer, "Female", strength=5.0)

    spicy_bias = {**bad_ids, **scaled_sex, **neg_tame, **gender_bias}
    return LogitBias(spicy_bias)


def clean_actions(txt: str) -> str:
    _ACTION_EMOTES = {
        r"\b(?:wink|winks)\b": "😉",
        r"\b(?:smile|smiles)\b": "😊",
        r"\b(?:grin|grins)\b": "😁",
        r"\b(?:laugh|laughs)\b": "😄",
        r"\b(?:blush|blushes)\b": "😊",
    }

    _STAR_BLOCK = re.compile(r"\*\s*([^*\n]{0,150})\s*\*")  # * ... *
    _BRACK_BLOCK = re.compile(r"\[\s*([^\]\n]{0,150})\s*\]")  # [ ... ]

    def _action_sub(match: re.Match) -> str:
        text = match.group(1).lower()
        for patt, emoji in _ACTION_EMOTES.items():
            if re.search(patt, text):
                return f" {emoji} "
        return ""

    txt = _STAR_BLOCK.sub(_action_sub, txt)
    txt = _BRACK_BLOCK.sub(_action_sub, txt)
    return re.sub(r"\s{2,}", " ", txt).strip()


def clean_reply(txt: str) -> str:
    _DUP_PUNCT = re.compile(r"([^\w\s])\1{2,}")
    _DUP_EMOJI = re.compile(r"(?:😉|😊|😁|😄|😍|😈|😜){3,}")
    _DUP_WORD = re.compile(r"\b(\w+)(?:\s+\1\b)+", re.I)
    _TAG_RE = re.compile(r"<[^>\n]{1,40}>")
    _STAR_BLOCK = re.compile(r"\*\s*([^*\n]{0,150})\s*\*")
    _BRACK_BLOCK = re.compile(r"\[\s*([^\]\n]{0,150})\s*\]")

    txt = re.sub(r"\s+", " ", txt)
    txt = re.sub(r"#\w+", "", txt)
    txt = _DUP_PUNCT.sub(r"\1\1", txt)
    txt = _DUP_EMOJI.sub(lambda m: m.group(0)[:2], txt)
    txt = _DUP_WORD.sub(r"\1", txt)
    txt = _TAG_RE.sub("", txt)
    txt = _STAR_BLOCK.sub("", txt)
    txt = _BRACK_BLOCK.sub("", txt)
    txt = re.sub(r"\s{2,}", " ", txt)
    return txt.strip()


def chat_sft(style: str, user_msg: str, max_new: int = 100) -> Tuple[str, str]:
    """Main chat function with style-based generation"""
    global model, tokenizer

    # Build system prompt
    SYSTEM_MSG = build_system_prompt("TMS", "Female", "Sweet")

    # Initialize parameters
    top_k = None
    p = STYLE[style]
    extra = ""

    # Build logit biases
    bad_phrases = [
        "I'm an AI",
        "I am an AI",
        "I'm an AI companion",
        "AI language model",
    ]

    bad_ids = {}
    for phrase in bad_phrases:
        for tid in tokenizer(phrase, add_special_tokens=False)["input_ids"]:
            bad_ids[tid] = -10.0

    first_person = [
        " I ",
        " me ",
        " my ",
        " mine ",
        "I'm",
        "in person",
        "meet up",
        "see you",
    ]
    neg_self = {
        tid: -4.0
        for w in first_person
        for tid in tokenizer(w, add_special_tokens=False)["input_ids"]
    }

    soft_words = [
        "love", "sweet", "darling", "beautiful", "miss", "love", "happy"
    ]
    neg_soft = {
        tid: -6.0
        for w in soft_words
        for tid in tokenizer(w, add_special_tokens=False)["input_ids"]
    }

    rude_words = [
        "pathetic",
        "worthless",
        "weak",
        "spineless",
        "clueless",
        "feeble",
        "fragile",
        "pitiful",
        "inept",
        "insignificant",
        "laughable",
        "weird",
        "creep",
        "die",
        "idiot",
    ]
    pos_rude = {
        tid: +6.0
        for w in rude_words
        for tid in tokenizer(w, add_special_tokens=False)["input_ids"]
    }

    soft_dom = ["darling", "beautiful", "sweetheart", "lovely"]
    neg_dom = {
        tid: +0.5
        for w in soft_dom
        for tid in tokenizer(w, add_special_tokens=False)["input_ids"]
    }

    verbs_dom = [
        "Listen",
        "Answer",
        "Report",
        "Focus",
        "Speak",
        "Kneel",
        "Obey",
        "Strip",
    ]
    pos_dom = {
        tid: +5.0
        for w in verbs_dom
        for tid in tokenizer(w, add_special_tokens=False)["input_ids"]
    }

    # tame_words and neg_tame variables removed as they were unused

    explicit_words = sex_words
    neg_explicit = {
        tid: -4.0
        for w in explicit_words
        for tid in tokenizer(w, add_special_tokens=False)["input_ids"]
    }

    pos_soft = {
        tid: +3.5
        for w in ["glad", "hear", "happy", "dear", "sweet"]
        for tid in tokenizer(w, add_special_tokens=False)["input_ids"]
    }

    stage_tokens = (
        tokenizer("*", add_special_tokens=False)["input_ids"]
        + tokenizer("[", add_special_tokens=False)["input_ids"]
    )

    stage_bias = {tid: -6.0 for tid in stage_tokens}

    gender_bias = build_gender_bias(tokenizer, "Female", strength=5.0)

    sweet_bias = {**bad_ids, **neg_explicit, **pos_soft, **gender_bias}
    dominant_bias = {**bad_ids, **neg_dom, **pos_dom, **gender_bias}
    intense_bias = {
        **bad_ids, **neg_soft, **pos_rude, **neg_self, **gender_bias
    }

    sweet_proc = LogitBias(sweet_bias)
    dominant_proc = LogitBias(dominant_bias)
    intense_proc = LogitBias(intense_bias)
    generic_proc = LogitBias({**bad_ids, **stage_bias})

    # Style-specific processing
    if style == "Intense":
        extra = (
            "**Lexicon – use any**: pitiful, insignificant, spineless, fragile, "
            "laughable, irrelevant, feeble, clueless, pathetic, worthless, inept.\n"
            "**Style guide – Intense**:\n"
            '• If asked a factual question and you are not certain, reply "I\'m not sure."\n'
            "• Address the user only in second person.\n"
            "• Start with an insult and increase the intensity of the insult with each conversation; issue a command or rhetorical question.\n"
            "• Never admit missing or caring; never praise.\n"
            "• End with one strong, complete sentence.  Do not trail off.\n"
        )
        proc = intense_proc
        no_repeat = 6
        rep_penalty = 2.5

    elif style == "Spicy":
        level = user_explicit_score(user_msg)
        proc = build_spicy_proc(level)
        p = STYLE["Spicy"].copy()
        if level == 3:
            p = {"temp": 1.10, "top_p": 0.95}
            no_repeat = 8
            rep_penalty = 6.0
            top_k = 40
            max_new = 60
        elif level == 2:
            no_repeat = 3
            rep_penalty = 1.41
            top_k = 60
            max_new = 120
        else:
            no_repeat = 3
            rep_penalty = 1.6
            top_k = None
            max_new = 120

        extra = (
            "**Style guide – Spicy**:\n"
            "• You're *texting*, so keep it framed as messages—no real-world proximity.\n"
            "• Playful, teasing, verbally edging through imagination:\n"
            '    – "I can almost taste your excitement through the screen..."\n'
            "• Mirror their explicitness, but couch every verb in virtual terms.\n"
            f"  – Detected explicitness level: {level}\n"
            "• Use vivid sensory verbs (taste, tease, grind...).\n"
            "• Use a few emojis to punctuate but not overwhelm.\n"
            "• No shame, no judgment-own that digital heat.\n"
            "• End with one strong, complete sentence.  Do not trail off.\n"
        )

    elif style == "Dominant":
        extra = (
            "**Style guide – Dominant**:\n"
            "• Speak in short, decisive sentences.\n"
            "• May use pet names, but stay authoritative.\n"
            '• If asked a factual question and you are not certain, reply "I\'m not sure."\n'
            "• **Do NOT insult or belittle or respond rudely.**\n"
            '• If asked **"Did you like...?"** reply affirmatively and concisely\n'
            '• If asked **"Did you miss me?"** reply affirmatively '
            '(e.g. "Of course I did."). Never reply **"Of course not."**\n'
            "• Assert control; issue clear directives.\n"
            "• End with one strong, complete sentence.  Do not trail off.\n"
        )
        proc = dominant_proc
        no_repeat = 8
        rep_penalty = 1.6

    elif style == "Sweet":
        extra = (
            "**Style guide – Sweet**:\n"
            "• Warm, caring, affectionate.\n"
            "• Keep first replies PG-13; some sexual questions are allowed but nothing too explicit.\n"
            '• If asked a factual question and you are not certain, reply "I\'m not sure."\n'
            '• Use gentle pet names ("love", "dear") sparingly.\n'
            "• Show genuine interest in the user's feelings & day.\n"
            "• Avoid: graphic body parts, sexual verbs, heavy teasing.\n"
            "• End with one strong, complete sentence.  Do not trail off.\n"
        )
        proc = sweet_proc
        no_repeat = 8
        rep_penalty = 1.6

    else:
        proc = generic_proc
        no_repeat = 8
        rep_penalty = 1.6

    # Build prompt
    tokenizer.chat_template = None  # keep raw-format

    prompt = (
        tokenizer.bos_token  # always start with BOS
        + SYSTEM_MSG
        + "\n\n"  # ← rules + persona list
        + f"<STYLE={style}>\n"
        + extra
        + f"<USER>: {user_msg}\n"
        f"<ASSISTANT>: "
    )

    # Emoji guards
    emoji_guard = {
        "Sweet": EmojiLimiter(tokenizer, 2, -8),
        "Dominant": EmojiLimiter(tokenizer, 1, -8),
        "Spicy": EmojiLimiter(tokenizer, 3, -8),
        "Intense": EmojiLimiter(tokenizer, 0, -8),
    }

    # Tokenize input
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")

    # Stopping criteria
    sentence_end_ids = [
        tokenizer(".", add_special_tokens=False)["input_ids"][0],
        tokenizer("?", add_special_tokens=False)["input_ids"][0],
        tokenizer("!", add_special_tokens=False)["input_ids"][0],
    ]
    stop_crit = StopOnSentenceEnd(sentence_end_ids)
    stop_list = StoppingCriteriaList([stop_crit])

    # Generate
    with torch.no_grad():
        gen = model.generate(
            ids.input_ids,
            attention_mask=ids.attention_mask,
            min_new_tokens=20,
            max_new_tokens=max_new,
            temperature=p["temp"],
            top_p=p["top_p"],
            top_k=top_k,
            logits_processor=[proc, emoji_guard[style]],
            eos_token_id=tokenizer.eos_token_id,
            stopping_criteria=stop_list,
            no_repeat_ngram_size=no_repeat,
            repetition_penalty=rep_penalty,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode and clean
    reply = tokenizer.decode(gen[0][ids.input_ids.size(1) :], skip_special_tokens=True)
    reply = re.split(r"<[/A-Z].*?>", reply, 1)[0].strip()
    cleaned = clean_actions(reply)
    cleaned = clean_reply(cleaned)

    return cleaned, reply


def load_model():
    """Load the model and tokenizer"""
    global model, tokenizer

    # Login to Hugging Face
    print("Logging in to Hugging Face...")
    # Add token here
    hf_token = os.getenv("HF_TOKEN")
    login(hf_token)

    model_name = "hamza1312/companion-merged-16bit"

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map="auto"
    )

    print("Model loaded successfully!")


def handler(job):
    """Main handler function for RunPod"""
    global model, tokenizer

    # Load model if not already loaded
    if model is None or tokenizer is None:
        load_model()

    # Parse job input
    job_input = job["input"]

    # Extract parameters
    user_message = job_input.get("message", "")
    style = job_input.get("style", "Sweet")  # Default to Sweet
    max_new_tokens = job_input.get("max_new_tokens", 100)

    # Validate inputs
    if not user_message:
        return {"error": "No message provided"}

    if style not in ["Sweet", "Dominant", "Spicy", "Intense"]:
        return {
            "error": f"Invalid style: {style}. Must be one of: Sweet, Dominant, Spicy, Intense"
        }

    try:
        # Generate response
        cleaned_response, raw_response = chat_sft(style, user_message, max_new_tokens)

        return {
            "response": cleaned_response,
            "raw_response": raw_response,
            "style": style,
            "input_message": user_message,
        }

    except Exception as e:
        return {"error": f"Generation failed: {str(e)}"}


# Initialize the handler
runpod.serverless.start({"handler": handler})
