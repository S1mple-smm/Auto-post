#!/usr/bin/env python3
"""
Telegram ZIP Bot
- Auto-groups photos by product using Gemini Vision
- Strict Album Sorting: Custom order for Jerseys vs Boots
- Caps albums at 10 images, skips excess
- Excludes color/season from generated titles
- Applies custom user-selected description templates
"""

import os, sys, json, asyncio, zipfile, shutil, io, time, logging, re, base64, itertools
from pathlib import Path
from telegram import Update
from telegram.ext import ContextTypes
from telegram.constants import ParseMode
from telethon import TelegramClient

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO
)
log = logging.getLogger(__name__)

# ── Deps ───────────────────────────────────────────────────────────────────────
try:
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup
    from telegram.ext import (Application, CommandHandler, MessageHandler,
                              CallbackQueryHandler, filters)
except ImportError:
    sys.exit("❌  Run:  pip install python-telegram-bot")

try:
    from google import genai
    from google.genai import types
except ImportError:
    sys.exit("❌  Run:  pip install google-genai")

try:
    from PIL import Image as PILImage
except ImportError:
    sys.exit("❌  Run:  pip install Pillow")

# ── Config (from environment variables) ───────────────────────────────────────
API_ID         = int(os.environ["TELEGRAM_API_ID"])      
API_HASH       = os.environ["TELEGRAM_API_HASH"]        
BOT_TOKEN      = os.environ["TELEGRAM_BOT_TOKEN"]    
CHANNEL_ID     = os.environ["TELEGRAM_CHAT_ID"]      
GEMINI_KEY     = os.environ["GEMINI_API_KEY"]
ALLOWED_USERS  = set(os.getenv("ALLOWED_USER_IDS", "").split(","))

SHOP_CONFIG_FILE = "shop.json"
SUPPORTED_EXT    = {".jpg", ".jpeg", ".png", ".webp"}
MAX_ALBUM_SIZE   = 10

# Actual model rate limits (from Google AI Studio quota dashboard)
MODEL_RATE_LIMITS = {
    "gemini-4-hydrogen":     {"rpm": 5,   "tpm": 250_000, "rpd": 20},
    "gemini-3.8-flash":      {"rpm": 5,   "tpm": 250_000, "rpd": 20},
    "gemini-3.5-flash-lite": {"rpm": 15,  "tpm": 250_000, "rpd": 500},
    "gemini-3.1-flash-lite": {"rpm": 15,  "tpm": 250_000, "rpd": 500},
    "gemini-decision-2":     {"rpm": 200, "tpm": 50_000,  "rpd": 10_000},
    "gemini-helium":         {"rpm": 5,   "tpm": 250_000, "rpd": 20},
}

GEMINI_RPM       = int(os.getenv("GEMINI_RPM", MODEL_RATE_LIMITS["gemini-3.5-flash-lite"]["rpm"]))
GEMINI_TPM       = int(os.getenv("GEMINI_TPM", MODEL_RATE_LIMITS["gemini-3.5-flash-lite"]["tpm"]))
GEMINI_RPD       = int(os.getenv("GEMINI_RPD", MODEL_RATE_LIMITS["gemini-3.5-flash-lite"]["rpd"]))

DECISION_RPM     = int(os.getenv("DECISION_RPM", MODEL_RATE_LIMITS["gemini-decision-2"]["rpm"]))
DECISION_TPM     = int(os.getenv("DECISION_TPM", MODEL_RATE_LIMITS["gemini-decision-2"]["tpm"]))
DECISION_RPD     = int(os.getenv("DECISION_RPD", MODEL_RATE_LIMITS["gemini-decision-2"]["rpd"]))
DECISION_MIN_INTERVAL = float(os.getenv("DECISION_MIN_INTERVAL", "1.0"))

# Initialize Telethon client (MTProto for >20MB downloads)
telethon_client = TelegramClient("bot_session", API_ID, API_HASH)

# ── Rate limiter ───────────────────────────────────────────────────────────────
class RateLimiter:
    def __init__(self, rpm, rpd):
        self.rpm = rpm; self.rpd = rpd
        self.minute_log = []; self.day_log = []

    def wait_if_needed(self):
        now = time.time()
        self.minute_log = [t for t in self.minute_log if now - t < 60]
        self.day_log    = [t for t in self.day_log    if now - t < 86400]

        if len(self.day_log) >= self.rpd:
            wait = 86400 - (now - self.day_log[0])
            raise RuntimeError(f"Daily Gemini limit ({self.rpd}/day) reached. Try in {int(wait//3600)}h {int((wait%3600)//60)}m.")

        if len(self.minute_log) >= self.rpm:
            wait = 60 - (now - self.minute_log[0]) + 1
            log.info(f"Rate limit: waiting {int(wait)}s …")
            time.sleep(wait)
            now = time.time()
            self.minute_log = [t for t in self.minute_log if now - t < 60]

        self.minute_log.append(time.time())
        self.day_log.append(time.time())

    @property
    def remaining_today(self):
        now = time.time()
        self.day_log = [t for t in self.day_log if now - t < 86400]
        return self.rpd - len(self.day_log)

rate_limiter = RateLimiter(GEMINI_RPM, GEMINI_RPD)

# ── Config Helpers ──────────────────────────────────────────────────────────────
def escape_md(text: str) -> str:
    if not text: return text
    for ch in ("_", "*", "`", "["):
        text = text.replace(ch, f"\\{ch}")
    return text

def load_shop_config() -> dict:
    if os.path.exists(SHOP_CONFIG_FILE):
        with open(SHOP_CONFIG_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}

# ── Description templates ───────────────────────────────────────────────────────
TEMPLATES_FILE = "templates.json"

def load_templates() -> dict:
    if os.path.exists(TEMPLATES_FILE):
        with open(TEMPLATES_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_templates(templates: dict):
    with open(TEMPLATES_FILE, "w", encoding="utf-8") as f:
        json.dump(templates, f, ensure_ascii=False, indent=2)

# ── Gemini helpers ─────────────────────────────────────────────────────────────
def load_image_bytes(path: str, max_size=(512, 512)) -> bytes:
    """Downscaled to 512x512 so massive batches (26+ images) won't timeout."""
    with PILImage.open(path) as img:
        img.thumbnail(max_size)
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=80)
        return buf.getvalue()

def safe_int(val):
    """Safely converts stringified JSON numbers to ints so they aren't ignored."""
    try:
        return int(val)
    except (ValueError, TypeError):
        return None

def gemini_call(
    parts: list,
    max_retries: int = 5,
    is_json: bool = False,
    media_resolution=None,
    thinking_level=None,
) -> str:
    rate_limiter.wait_if_needed()
    client = genai.Client(api_key=GEMINI_KEY)
    
    # Disable safety filters (sports mannequins often trigger false positives)
    config = types.GenerateContentConfig(
        temperature=0.1,
        safety_settings=[
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                threshold=types.HarmBlockThreshold.BLOCK_NONE,
            ),
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                threshold=types.HarmBlockThreshold.BLOCK_NONE,
            ),
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                threshold=types.HarmBlockThreshold.BLOCK_NONE,
            ),
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                threshold=types.HarmBlockThreshold.BLOCK_NONE,
            ),
        ]
    )
    if is_json:
        config.response_mime_type = "application/json"
    if media_resolution is not None and hasattr(config, "media_resolution"):
        config.media_resolution = media_resolution
    if thinking_level is not None and hasattr(types, "ThinkingConfig"):
        config.thinking_config = types.ThinkingConfig(thinking_level=thinking_level)

    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite", 
                contents=parts,
                config=config
            )
            usage = getattr(response, "usage_metadata", None)
            if usage:
                log.info(
                    f"Gemini tokens: prompt={usage.prompt_token_count}, "
                    f"output={usage.candidates_token_count}, total={usage.total_token_count}"
                )
            text = response.text
            if not text:
                raise RuntimeError("Gemini returned an empty response")
            return text.strip()
        except Exception as e:
            err = str(e)
            if ("503" in err or "429" in err) and attempt < max_retries:
                wait = attempt * 15
                log.info(f"Gemini busy, retrying in {wait}s (attempt {attempt}) …")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Exhausted Gemini retries")

# ── Gemini Decisions API (gemini-decision-2) image sorting ─────────────────────
DECISION_MODEL           = "gemini-decision-2"
SORT_SMALL_LIMIT         = 12
SORT_CLASSIFY_BATCH      = 12
SORT_CHUNK_SIZE          = 10
SORT_ANCHOR_MAX_IMAGES   = 10
SORT_ANCHOR_MAX_PAIRS    = 40
SORT_TOP1_CONF_THRESHOLD = 0.72
SORT_TOP2_PROB_THRESHOLD = 0.14
TRICKY_SHOT_TYPES        = {"detail_closeup", "packaging", "lifestyle"}

PRODUCT_CATEGORIES = {
    "footwear_shoes":    "Footwear & Shoes (boots, cleats, sneakers, sandals, footwear).",
    "apparel_clothing":  "Apparel & Clothing (jerseys, shirts, kits, shorts, tracksuits, jackets, clothing).",
    "bags_accessories":  "Bags & Accessories (bags, backpacks, caps, gloves, socks, scarves, sports accessories).",
    "electronics_audio": "Electronics & Audio (headphones, earbuds, speakers, gadgets, electronics).",
    "drinkware_bottles": "Drinkware & Bottles (water bottles, mugs, flasks, cups, drinkware).",
    "watches_jewelry":   "Watches & Jewelry (watches, rings, bracelets, necklaces, jewelry).",
    "home_kitchen":      "Home & Kitchen (home goods, decor, kitchenware, towels, bedding).",
    "beauty_skincare":   "Beauty & Skincare (cosmetics, skincare, perfume, grooming products).",
    "packaging_labels":  "Packaging & Labels (boxes, tags, labels, infographics, size charts, spec sheets).",
    "other":             "Other (anything outside the above categories).",
}

SHOT_TYPES = {
    "front_hero":     "Front / Hero (full front product view, main render, or mannequin/hanger front).",
    "detail_closeup": "Detail / Close-up (zoomed-in texture, crest, logo, stitching, laces, collar, hardware).",
    "side_back":      "Side / Back (full side profile, back view, heel view, or bottom sole).",
    "packaging":      "Packaging (box, tag, label, spec sheet, or infographic with text).",
    "lifestyle":      "Lifestyle (worn on a person, in action, or staged in a real-world scene).",
    "other":          "Other (flatlay or anything outside the above shot types).",
}

SHOT_ORDER_APPAREL = {
    "front_hero": 0, "side_back": 1, "detail_closeup": 2,
    "lifestyle": 3, "other": 4, "packaging": 5,
}
SHOT_ORDER_BOOTS = {
    "packaging": 0, "front_hero": 1, "side_back": 2,
    "detail_closeup": 3, "lifestyle": 4, "other": 5,
}
ANCHOR_PRIORITY = {
    "front_hero": 0, "side_back": 1, "lifestyle": 2,
    "other": 3, "detail_closeup": 4, "packaging": 5,
}

MATCH_POLICIES = {
    "exact_item_and_color": (
        "Both design identity (shape, logo/crest, text, stitching, hardware) AND primary/secondary colors MUST match. "
        "Different colorways (home vs. away, black vs. white, red vs. blue) are explicitly DIFFERENT products."
    ),
    "same_base_model": (
        "Match brand, design, silhouette, logo, or model while ignoring camera angles, close-ups, "
        "lighting, packaging, and colorway differences."
    ),
    "product_family": (
        "Group items from the same brand, team, or collection across colors, sizes, angles, and companion views."
    ),
}

SIMILARITY_LEVELS = [
    "Unrelated products",
    "Same department, different product type",
    "Same product/team/design, different color or model",
    "Same product and same color (different angle, lighting, close-up, or box)",
    "Exact same product, color, and shot",
]

def resolve_sort_options(cfg: dict = None) -> dict:
    """Reads optional sorting filter overrides from shop.json, defaulting to the standard Decision 2 filters."""
    cfg = cfg or {}
    policy = str(cfg.get("sort_policy", "same_base_model")).strip().lower()
    if policy not in MATCH_POLICIES:
        policy = "same_base_model"
    try:
        match_threshold = float(cfg.get("sort_match_threshold", 0.70))
    except (TypeError, ValueError):
        match_threshold = 0.70
    if match_threshold > 1.0:
        match_threshold /= 100.0
    try:
        min_similarity = float(cfg.get("sort_min_similarity", 3.0))
    except (TypeError, ValueError):
        min_similarity = 3.0
    return {
        "policy": policy,
        "match_threshold": max(0.0, min(1.0, match_threshold)),
        "min_similarity": max(0.0, min(4.0, min_similarity)),
        "same_category_only": bool(cfg.get("sort_same_category_only", False)),
        "high_detail": bool(cfg.get("sort_high_detail", False)),
        "include_filenames": bool(cfg.get("sort_include_filenames", True)),
        "match_hint": str(cfg.get("sort_match_hint", "")).strip()[:280],
    }

def _extract_retry_delay(err_str: str, fallback: float) -> float:
    for pattern in (
        r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)\s*s",
        r"retry[_-]?delay[\"']?\s*[:=]\s*[\"']?([0-9]+(?:\.[0-9]+)?)",
        r"retry\s+after\s+([0-9]+(?:\.[0-9]+)?)",
    ):
        m = re.search(pattern, err_str, re.IGNORECASE)
        if m:
            return max(1.0, float(m.group(1)) + 1.0)
    return fallback

class TokenRateLimiter:
    """Rolling 60s RPM + TPM limiter for Decisions API calls (prevents bursting large ZIPs into 429s)."""
    def __init__(self, rpm: int, tpm: int, min_interval: float = 0.0):
        self.rpm = max(1, rpm)
        self.tpm = max(0, tpm)
        self.min_interval = max(0.0, min_interval)
        self.req_log = []      # list of timestamps
        self.tok_log = []      # list of (timestamp, token_count)
        self.last_call = 0.0
        self.cooldown_until = 0.0

    def _prune(self, now: float):
        self.req_log = [t for t in self.req_log if now - t < 60.0]
        self.tok_log = [(t, tok) for t, tok in self.tok_log if now - t < 60.0]

    def estimate_tokens(self, input_blocks: list, questions: dict) -> int:
        image_count = sum(1 for b in input_blocks if isinstance(b, dict) and b.get("type") == "image")
        return image_count * 260 + len(questions) * 120

    def wait_if_needed(self, estimated_tokens: int = 0):
        while True:
            now = time.time()
            self._prune(now)

            wait = 0.0
            if now < self.cooldown_until:
                wait = max(wait, self.cooldown_until - now)

            if self.min_interval > 0 and self.last_call > 0:
                since_last = now - self.last_call
                if since_last < self.min_interval:
                    wait = max(wait, self.min_interval - since_last)

            if len(self.req_log) >= self.rpm:
                wait = max(wait, 60.0 - (now - self.req_log[0]) + 1.0)

            if self.tpm > 0 and self.tok_log:
                used_tokens = sum(tok for _, tok in self.tok_log)
                if used_tokens + estimated_tokens > self.tpm:
                    wait = max(wait, 60.0 - (now - self.tok_log[0][0]) + 1.0)

            if wait <= 0:
                now = time.time()
                self.req_log.append(now)
                self.last_call = now
                return

            log.info(f"Decisions rate limiter: waiting {wait:.1f}s (RPM={len(self.req_log)}/{self.rpm}, TPM={sum(tok for _, tok in self.tok_log)}/{self.tpm}) …")
            time.sleep(wait)

    def record_usage(self, total_tokens: int):
        if total_tokens > 0:
            self.tok_log.append((time.time(), int(total_tokens)))

    def record_429(self, wait_seconds: float):
        self.cooldown_until = max(self.cooldown_until, time.time() + max(1.0, wait_seconds))

decision_limiter = TokenRateLimiter(DECISION_RPM, DECISION_TPM, DECISION_MIN_INTERVAL)
_decision_client = None

def _get_decision_client():
    global _decision_client
    if _decision_client is None:
        _decision_client = genai.Client(api_key=GEMINI_KEY, http_options={"api_version": "v1beta"})
    return _decision_client

def decisions_call(input_blocks: list, questions: dict, max_retries: int = 8):
    """Calls gemini-decision-2 via the Decisions API (v1beta) with TPM/RPM pacing & 429 cooldown wait."""
    client = _get_decision_client()
    if not hasattr(client, "decisions"):
        raise RuntimeError(
            "Installed google-genai SDK does not support client.decisions. "
            "Upgrade with: pip install -U 'google-genai>=3.2'"
        )
    est_tokens = decision_limiter.estimate_tokens(input_blocks, questions)
    for attempt in range(1, max_retries + 1):
        decision_limiter.wait_if_needed(estimated_tokens=est_tokens)
        try:
            result = client.decisions.create(
                model=DECISION_MODEL,
                input=input_blocks,
                questions=questions,
            )
            usage = getattr(result, "usage", None)
            if usage:
                in_tok = int(getattr(usage, "total_input_tokens", 0) or 0)
                out_tok = int(getattr(usage, "total_output_tokens", 0) or 0)
                decision_limiter.record_usage(in_tok + out_tok)
                log.info(
                    f"Decision 2 tokens: input={in_tok}, output={out_tok}, "
                    f"questions={len(questions)}"
                )
            else:
                decision_limiter.record_usage(est_tokens)
            return result
        except Exception as e:
            err = str(e)
            is_rate_limit = any(tok in err.lower() for tok in ("429", "resource_exhausted", "rate limit", "quota"))
            is_transient = "503" in err or "500" in err or "unavailable" in err.lower()
            if (is_rate_limit or is_transient) and attempt < max_retries:
                wait = _extract_retry_delay(err, fallback=min(60.0, attempt * 10.0))
                if is_rate_limit:
                    decision_limiter.record_429(wait)
                log.info(f"Decisions API cooldown ({'429' if is_rate_limit else 'transient'}): waiting {wait:.1f}s (attempt {attempt}/{max_retries}) …")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Exhausted Gemini Decisions API retries")

class _UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def groups(self):
        buckets = {}
        for x in self.parent:
            buckets.setdefault(self.find(x), []).append(x)
        return list(buckets.values())

def _build_image_input_blocks(
    indices: list,
    encoded_images: list,
    labels: list,
    resolution: str,
) -> list:
    blocks = []
    for idx in indices:
        blocks.append({"type": "text", "text": f"Image {idx} ({labels[idx]}):\n"})
        blocks.append({
            "type": "image",
            "data": encoded_images[idx],
            "mime_type": "image/jpeg",
            "resolution": resolution,
        })
        blocks.append({"type": "text", "text": "\n"})
    return blocks

def _build_classification_questions(indices: list) -> dict:
    questions = {}
    for idx in indices:
        questions[f"cat_{idx}"] = {
            "type": "choice",
            "instructions": f"Classify Image {idx} into its primary product category.",
            "criteria": PRODUCT_CATEGORIES,
        }
        questions[f"shot_{idx}"] = {
            "type": "choice",
            "instructions": f"Classify the camera/shot type of Image {idx}.",
            "criteria": SHOT_TYPES,
        }
    return questions

def _build_pair_questions(pairs: list, policy: str, match_hint: str, include_filenames: bool) -> dict:
    policy_rule = MATCH_POLICIES[policy]
    extras = []
    if include_filenames:
        extras.append("Treat filename, subfolder, and SKU prefixes as helpful clues when visually consistent.")
    if match_hint:
        extras.append(f"Additional user rule: {match_hint}")
    extra_text = (" " + " ".join(extras)) if extras else ""

    questions = {}
    for a, b in pairs:
        questions[f"match_{a}_{b}"] = {
            "type": "noul",
            "instructions": (
                f"Under the active policy, are Image {a} and Image {b} the same product? "
                f"Policy: {policy_rule}{extra_text}"
            ),
            "criteria": {
                "true_description": f"Image {a} and Image {b} match under this policy.",
                "false_description": f"Image {a} and Image {b} are different products under this policy.",
            },
        }
        questions[f"sim_{a}_{b}"] = {
            "type": "score",
            "instructions": f"Rate the visual similarity between Image {a} and Image {b} on the 0–4 scale.",
            "criteria": SIMILARITY_LEVELS,
        }
    return questions

def _parse_classification_answers(answers: dict, indices: list, meta: dict):
    for idx in indices:
        cat_ans = answers.get(f"cat_{idx}")
        shot_ans = answers.get(f"shot_{idx}")

        probs = dict(getattr(cat_ans, "probabilities", {}) or {}) if cat_ans else {}
        if probs:
            ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
            top1_cat, top1_prob = ranked[0]
            top2_cat, top2_prob = ranked[1] if len(ranked) > 1 else (None, 0.0)
        else:
            top1_cat = getattr(cat_ans, "choice", "other") if cat_ans else "other"
            top1_prob = float(getattr(cat_ans, "confidence", 0.0) or 0.0) if cat_ans else 0.0
            top2_cat, top2_prob = None, 0.0

        shot_type = getattr(shot_ans, "choice", "other") if shot_ans else "other"
        meta[idx] = {
            "primary_cat": top1_cat,
            "top1_prob": float(top1_prob),
            "top2_cat": top2_cat,
            "top2_prob": float(top2_prob),
            "shot_type": shot_type,
        }

def _parse_pair_answers(answers: dict, pairs: list, pair_scores: dict):
    for a, b in pairs:
        key = (min(a, b), max(a, b))
        m_ans = answers.get(f"match_{a}_{b}")
        s_ans = answers.get(f"sim_{a}_{b}")
        match_prob = float(getattr(m_ans, "noul", 0.0) or 0.0) if m_ans else 0.0
        sim_score = float(getattr(s_ans, "score", 0.0) or 0.0) if s_ans else 0.0
        pair_scores[key] = {"match": match_prob, "sim": sim_score}

def _can_link(a: int, b: int, pair_scores: dict, meta: dict, opts: dict) -> bool:
    key = (min(a, b), max(a, b))
    score = pair_scores.get(key)
    if not score:
        return False
    if opts["same_category_only"] and meta.get(a, {}).get("primary_cat") != meta.get(b, {}).get("primary_cat"):
        return False
    return score["match"] >= opts["match_threshold"] and score["sim"] >= opts["min_similarity"]

def _pick_anchor(member_indices: list, meta: dict) -> int:
    return min(
        member_indices,
        key=lambda idx: (
            ANCHOR_PRIORITY.get(meta.get(idx, {}).get("shot_type", "other"), 9),
            -meta.get(idx, {}).get("top1_prob", 0.0),
            idx,
        ),
    )

def _pack_anchor_batches(
    anchor_pairs: list,
    max_images: int = SORT_ANCHOR_MAX_IMAGES,
    max_pairs: int = SORT_ANCHOR_MAX_PAIRS,
) -> list:
    batches = []
    remaining = list(anchor_pairs)
    while remaining:
        batch_pairs = []
        batch_imgs = set()
        next_remaining = []
        for a, b in remaining:
            new_imgs = batch_imgs | {a, b}
            if len(batch_pairs) < max_pairs and len(new_imgs) <= max_images:
                batch_pairs.append((a, b))
                batch_imgs = new_imgs
            else:
                next_remaining.append((a, b))
        if not batch_pairs:
            # Safety guard: should never happen since max_images >= 2 and max_pairs >= 1
            pair = next_remaining.pop(0)
            batches.append((sorted(set(pair)), [pair]))
        else:
            batches.append((sorted(batch_imgs), batch_pairs))
        remaining = next_remaining
    return batches

def _map_to_bot_category(primary_cat: str) -> str:
    if primary_cat == "footwear_shoes":
        return "boots"
    if primary_cat == "apparel_clothing":
        return "jersey"
    return "other"

def _order_group_images(member_indices: list, meta: dict, bot_category: str) -> list:
    order_map = SHOT_ORDER_BOOTS if bot_category == "boots" else SHOT_ORDER_APPAREL
    return sorted(
        member_indices,
        key=lambda idx: (
            order_map.get(meta.get(idx, {}).get("shot_type", "other"), 9),
            idx,
        ),
    )

def ai_group_images(image_paths: list, rel_paths: list = None, cfg: dict = None) -> tuple:
    """
    Returns (grouped_lists, categories, error_message) using gemini-decision-2:
    - <= 12 images: single pass classifying every photo + scoring all pairs
    - > 12 images: 2-stage pipeline (classify in batches of 12, soft top-2 bucketing,
      within-chunk pair scoring in chunks of 10, cross-chunk anchor scoring up to 10 imgs / 40 pairs)
    - Union-Find clustering using match threshold, min similarity, and optional same-category-only filter.
    """
    n = len(image_paths)
    if n == 0:
        return [], [], None
    if n == 1:
        return [[image_paths[0]]], [None], None

    opts = resolve_sort_options(cfg)
    resolution = "medium" if opts["high_detail"] else "low"

    if opts["include_filenames"] and rel_paths and len(rel_paths) == n:
        labels = [rp.replace("\\", "/") for rp in rel_paths]
    else:
        labels = [Path(p).name for p in image_paths]

    log.info(
        f"Sorting {n} images with {DECISION_MODEL} "
        f"(policy={opts['policy']}, threshold={opts['match_threshold']:.2f}, "
        f"min_sim={opts['min_similarity']:.1f}, same_cat={opts['same_category_only']}, "
        f"res={resolution}, filenames={opts['include_filenames']})"
    )

    try:
        # Prepare resized copies capped at 512px on longest side (originals untouched)
        encoded_images = [
            base64.b64encode(load_image_bytes(path, max_size=(512, 512))).decode("utf-8")
            for path in image_paths
        ]

        all_indices = list(range(n))
        meta = {}
        pair_scores = {}

        if n <= SORT_SMALL_LIMIT:
            # Small archive: classify every photo AND compare every pair in one request
            all_pairs = list(itertools.combinations(all_indices, 2))
            blocks = _build_image_input_blocks(all_indices, encoded_images, labels, resolution)
            questions = _build_classification_questions(all_indices)
            questions.update(_build_pair_questions(all_pairs, opts["policy"], opts["match_hint"], opts["include_filenames"]))
            res = decisions_call(blocks, questions)
            _parse_classification_answers(res.answers, all_indices, meta)
            _parse_pair_answers(res.answers, all_pairs, pair_scores)
        else:
            # Stage 1: Category & shot classification in batches of 12
            for start in range(0, n, SORT_CLASSIFY_BATCH):
                batch_idx = all_indices[start:start + SORT_CLASSIFY_BATCH]
                blocks = _build_image_input_blocks(batch_idx, encoded_images, labels, resolution)
                questions = _build_classification_questions(batch_idx)
                res = decisions_call(blocks, questions)
                _parse_classification_answers(res.answers, batch_idx, meta)

            # Soft top-2 bucketing
            buckets = {}
            for idx in all_indices:
                info = meta[idx]
                primary = info["primary_cat"]
                buckets.setdefault(primary, []).append(idx)
                is_uncertain = info["top1_prob"] < SORT_TOP1_CONF_THRESHOLD
                is_tricky = info["shot_type"] in TRICKY_SHOT_TYPES
                if (is_uncertain or is_tricky) and info["top2_cat"] and info["top2_prob"] >= SORT_TOP2_PROB_THRESHOLD:
                    top2 = info["top2_cat"]
                    if idx not in buckets.setdefault(top2, []):
                        buckets[top2].append(idx)

            # Stage 2: Within-chunk comparisons + cross-chunk anchor comparisons per bucket
            for cat_name, bucket_indices in buckets.items():
                if len(bucket_indices) < 2:
                    continue

                chunks = [
                    bucket_indices[s:s + SORT_CHUNK_SIZE]
                    for s in range(0, len(bucket_indices), SORT_CHUNK_SIZE)
                ]
                chunk_anchors = []

                for chunk in chunks:
                    unseen_pairs = [
                        (a, b)
                        for a, b in itertools.combinations(chunk, 2)
                        if (min(a, b), max(a, b)) not in pair_scores
                    ]
                    if unseen_pairs:
                        blocks = _build_image_input_blocks(chunk, encoded_images, labels, resolution)
                        questions = _build_pair_questions(
                            unseen_pairs, opts["policy"], opts["match_hint"], opts["include_filenames"]
                        )
                        res = decisions_call(blocks, questions)
                        _parse_pair_answers(res.answers, unseen_pairs, pair_scores)

                    # Provisional grouping inside this chunk to pick one anchor per group
                    chunk_uf = _UnionFind(chunk)
                    for a, b in itertools.combinations(chunk, 2):
                        if _can_link(a, b, pair_scores, meta, opts):
                            chunk_uf.union(a, b)
                    anchors = [_pick_anchor(member, meta) for member in chunk_uf.groups()]
                    chunk_anchors.append(anchors)

                # Cross-chunk anchor comparisons (up to 10 images and 40 pairs per batch)
                if len(chunk_anchors) > 1:
                    anchor_pairs = []
                    seen_anchor_pairs = set()
                    for ci in range(len(chunk_anchors)):
                        for cj in range(ci + 1, len(chunk_anchors)):
                            for a in chunk_anchors[ci]:
                                for b in chunk_anchors[cj]:
                                    if a == b:
                                        continue
                                    key = (min(a, b), max(a, b))
                                    if key in pair_scores or key in seen_anchor_pairs:
                                        continue
                                    seen_anchor_pairs.add(key)
                                    anchor_pairs.append(key)

                    for batch_imgs, batch_pairs in _pack_anchor_batches(anchor_pairs):
                        blocks = _build_image_input_blocks(batch_imgs, encoded_images, labels, resolution)
                        questions = _build_pair_questions(
                            batch_pairs, opts["policy"], opts["match_hint"], opts["include_filenames"]
                        )
                        res = decisions_call(blocks, questions)
                        _parse_pair_answers(res.answers, batch_pairs, pair_scores)

        # Union-Find clustering on all stored pair scores
        uf = _UnionFind(all_indices)
        for (a, b) in pair_scores:
            if _can_link(a, b, pair_scores, meta, opts):
                uf.union(a, b)

        raw_groups = sorted(uf.groups(), key=lambda g: min(g))
        result = []
        categories = []
        for member in raw_groups:
            cat_counts = {}
            for idx in member:
                c = meta.get(idx, {}).get("primary_cat", "other")
                cat_counts[c] = cat_counts.get(c, 0) + 1
            dominant_cat = max(cat_counts, key=cat_counts.get)
            bot_cat = _map_to_bot_category(dominant_cat)
            ordered = _order_group_images(member, meta, bot_cat)
            if len(ordered) > MAX_ALBUM_SIZE:
                skipped = len(ordered) - MAX_ALBUM_SIZE
                log.warning(
                    f"Group has {len(ordered)} images, exceeding limit ({MAX_ALBUM_SIZE}); "
                    f"skipping {skipped} excess image(s)."
                )
            result.append([image_paths[idx] for idx in ordered[:MAX_ALBUM_SIZE]])
            categories.append(bot_cat)

        log.info(f"Decision 2 sorted {n} images into {len(result)} product group(s) ({len(pair_scores)} pairs scored).")
        return result, categories, None

    except Exception as e:
        log.exception(f"Decision 2 sorting failed ({type(e).__name__}: {e}).")
        return [[p] for p in image_paths], [None] * n, f"AI Grouping Failed: {e}"

def detect_product_category(image_paths: list) -> str:
    try:
        sample = image_paths[:2]
        encoded = [
            base64.b64encode(load_image_bytes(path, max_size=(512, 512))).decode("utf-8")
            for path in sample
        ]
        blocks = _build_image_input_blocks(
            list(range(len(sample))), encoded, [Path(p).name for p in sample], "low"
        )
        questions = {
            "category": {
                "type": "choice",
                "instructions": "Which product category best matches these images?",
                "criteria": {
                    "jersey": "Shirts, kits, tracksuits, jackets, or sportswear apparel.",
                    "boots":  "Football boots, cleats, sneakers, or footwear.",
                    "other":  "Accessories, bags, gloves, or anything else.",
                },
            }
        }
        res = decisions_call(blocks, questions)
        choice = getattr(res.answers.get("category"), "choice", "jersey")
        if choice in ("jersey", "boots", "other"):
            return choice
    except Exception as e:
        log.warning(f"Category detection failed: {e}")
    return "jersey"

CATEGORY_PROFILES = {
    "jersey": {
        "sizes_key": "sizes",
        "default_sizes": "S, M, L, XL, 2XL",
        "title_rule": "First line MUST be 'Футбольная форма [Название команды]:' on a single line. CRITICAL LANGUAGE RULE: Write Club names in ENGLISH (e.g., 'Футбольная форма Real Madrid:'). Write National Team/Country names in RUSSIAN (e.g., 'Футбольная форма Сборной Португалии:'). DO NOT put the team name on a separate line.",
        "example": (
            "Футбольная форма Сборной Португалии:\n"
            "⚽Многофункциональная: Идеально подходит для футбола и бега.\n"
            "📐Размеры: {sizes}.\n"
            "🧵Материал: Легкий и дышащий полиэстер\n"
            "👕Комфорт: Свободная и удобная посадка.\n"
            "🚚Доставка осуществляется в течении {delivery}\n"
            "💰{price}\n\n"
            "{uzum_line}{tg_line}{admin}"
        ),
    },
    "boots": {
        "sizes_key": "shoe_sizes",
        "default_sizes": "38, 39, 40, 41, 42, 43, 44, 45",
        "title_rule": "First line MUST be 'Футбольные бутсы [Название модели]:' on a single line. CRITICAL LANGUAGE RULE: Write the model name strictly in ENGLISH (e.g., 'Футбольные бутсы Phantom:', 'Футбольные бутсы Mercurial:'). IDENTIFY the specific model name ONLY. DO NOT include colors, seasons, years, or parent brand names.",
        "example": (
            "Футбольные бутсы Phantom:\n"
            "⚽Назначение: Для игры на натуральном и искусственном газоне.\n"
            "📐Размеры: {sizes}.\n"
            "👟Комфорт: Плотная посадка для уверенного контроля.\n"
            "🚚Доставка осуществляется в течении {delivery}\n"
            "💰{price}\n\n"
            "{uzum_line}{tg_line}{admin}"
        ),
    },
    "other": {
        "sizes_key": "sizes",
        "default_sizes": "Универсальный",
        "title_rule": "First line MUST be '[Название аксессуара]:' on a single line (e.g., 'Спортивный рюкзак:' or 'Вратарские перчатки:').",
        "example": (
            "Спортивный аксессуар:\n"
            "⚽Многофункциональный: Идеально подходит для тренировок.\n"
            "📐Размеры: {sizes}.\n"
            "🚚Доставка осуществляется в течении {delivery}\n"
            "💰{price}\n\n"
            "{uzum_line}{tg_line}{admin}"
        ),
    },
}

def build_caption_prompt(cfg: dict, category: str, tmpl_text: str = "") -> str:
    lang_map  = {"ru": "Russian", "uz": "Uzbek", "en": "English"}
    lang      = lang_map.get(cfg.get("language", "ru"), "Russian")
    uzum_line = f"Наш магазин на Узум:\n{cfg['uzum_link']}\n" if cfg.get("uzum_link") else ""
    tg_line   = f"Telegram: {cfg['telegram_link']}\n"          if cfg.get("telegram_link") else ""
    admin     = cfg.get("admin_tag", "")
    price     = cfg.get("price", "")
    delivery  = cfg.get("delivery", "")

    profile = CATEGORY_PROFILES.get(category, CATEGORY_PROFILES["jersey"])
    sizes   = cfg.get(profile["sizes_key"]) or cfg.get("sizes") or profile["default_sizes"]
    title_rule = profile.get("title_rule", "First line: Identify the product clearly on a single line.")

    if tmpl_text:
        return (
            f"You are a product copywriter for a sportswear shop.\n"
            f"Look at the product image(s) and write a Telegram post in {lang}.\n\n"
            f"Here is the CUSTOM TEMPLATE you must follow strictly:\n"
            f"---------------------\n"
            f"{tmpl_text}\n"
            f"---------------------\n\n"
            f"CRITICAL RULES:\n"
            f"1. Use the EXACT structure, emojis, and text layout from the custom template.\n"
            f"2. TITLE STRUCTURE: {title_rule}\n"
            f"3. STRICT OMISSIONS: DO NOT include the color of the item. DO NOT include the season or year (e.g. '2024'). DO NOT use parent brand names (like 'Adidas', 'Nike').\n"
            f"4. Ensure shop details are injected (Sizes: {sizes}, Price: {price}, Delivery: {delivery}).\n"
            f"5. Always append the shop links at the very bottom:\n{uzum_line}{tg_line}{admin}\n"
            f"6. Output ONLY ONE final completed template."
        )
    else:
        example = profile["example"].format(
            sizes=sizes, delivery=delivery, price=price,
            uzum_line=uzum_line, tg_line=tg_line, admin=admin
        )
        return (
            f"You are a product copywriter for a sportswear shop.\n"
            f"Look at the product image(s) and write a Telegram post in {lang} "
            f"EXACTLY following this style:\n\n{example}\n\nRules:\n"
            f"- TITLE STRUCTURE: {title_rule}\n"
            f"- STRICT OMISSIONS: DO NOT include colors, seasons, years, or parent brand names.\n"
            f"- Emoji bullets for each feature\n"
            f"- Output ONLY the post text, no markdown, no backticks"
        )

def generate_description(image_paths: list, cfg: dict, tmpl_text: str = "", category: str = None) -> str:
    if category not in ("jersey", "boots", "other"):
        category = detect_product_category(image_paths)
    log.info(f"  Product category: {category}")
    parts = []
    for path in image_paths[:4]:
        parts.append(types.Part.from_bytes(data=load_image_bytes(path), mime_type="image/jpeg"))
        
    parts.append(types.Part.from_text(text=build_caption_prompt(cfg, category, tmpl_text)))
    return gemini_call(parts)

# ── Telegram posting ───────────────────────────────────────────────────────────
async def post_album_to_channel(bot, image_paths: list, caption: str):
    import aiohttp as _aio
    import html as _html
    base = f"https://api.telegram.org/bot{BOT_TOKEN}"
    mime_map = {".png": "image/png", ".webp": "image/webp"}

    if not image_paths:
        return False, "Cannot post an empty image group."
    if len(image_paths) > MAX_ALBUM_SIZE:
        skipped = len(image_paths) - MAX_ALBUM_SIZE
        log.warning(
            f"Album has {len(image_paths)} images, exceeding Telegram's {MAX_ALBUM_SIZE}-image limit; "
            f"skipping {skipped} excess image(s)."
        )
        image_paths = image_paths[:MAX_ALBUM_SIZE]

    safe_caption = ""
    if caption:
        raw_cap = caption
        safe_caption = _html.escape(raw_cap, quote=False)
        if len(safe_caption) > 1024:
            log.warning(f"Caption length ({len(safe_caption)}) exceeds Telegram's 1024-char limit; truncating.")
            while len(_html.escape(raw_cap, quote=False)) > 1021 and raw_cap:
                raw_cap = raw_cap[:-1]
            safe_caption = _html.escape(raw_cap, quote=False) + "…"

    if len(image_paths) == 1:
        path = image_paths[0]
        ctype = mime_map.get(Path(path).suffix.lower(), "image/jpeg")
        try:
            with open(path, "rb") as f:
                async with _aio.ClientSession() as session:
                    form = _aio.FormData()
                    form.add_field("chat_id", str(CHANNEL_ID))
                    if safe_caption:
                        form.add_field("caption", safe_caption)
                        form.add_field("parse_mode", "HTML")
                    form.add_field("photo", f, filename=Path(path).name, content_type=ctype)
                    async with session.post(f"{base}/sendPhoto", data=form) as resp:
                        result = await resp.json()
                        if result.get("ok"): return True, ""
                        err = result.get("description", "Telegram API error")
                        log.error(f"sendPhoto failed: {err}")
                        return False, err
        except Exception as e:
            log.exception(f"sendPhoto exception: {e}")
            return False, f"{type(e).__name__}: {e}"

    media = []
    files = {}

    try:
        for i, path in enumerate(image_paths):
            field = f"photo{i}"
            files[field] = open(path, "rb")
            entry = {"type": "photo", "media": f"attach://{field}"}
            if i == 0 and safe_caption:
                entry["caption"]    = safe_caption
                entry["parse_mode"] = "HTML"
            media.append(entry)

        async with _aio.ClientSession() as session:
            form = _aio.FormData()
            form.add_field("chat_id", str(CHANNEL_ID))
            form.add_field("media",   json.dumps(media))
            for field, fobj in files.items():
                ctype = mime_map.get(Path(fobj.name).suffix.lower(), "image/jpeg")
                form.add_field(field, fobj, filename=Path(fobj.name).name, content_type=ctype)
            async with session.post(f"{base}/sendMediaGroup", data=form) as resp:
                result = await resp.json()
                if result.get("ok"): return True, ""
                err = result.get("description", "Telegram API error")
                log.error(f"sendMediaGroup failed: {err}")
                return False, err
    except Exception as e:
        log.exception(f"sendMediaGroup exception: {e}")
        return False, f"{type(e).__name__}: {e}"
    finally:
        for fobj in files.values():
            fobj.close()

def extract_all_images(zip_path: str, dest_dir: str, return_rel_paths: bool = False):
    items = []
    with zipfile.ZipFile(zip_path) as zf:
        for i, name in enumerate(sorted(zf.namelist())):
            if "__MACOSX" in name or name.startswith(".") or "/." in name: continue
            p = Path(name)
            if p.suffix.lower() not in SUPPORTED_EXT: continue
            out = os.path.join(dest_dir, f"{i:04d}_{p.name}")
            with zf.open(name) as src, open(out, "wb") as dst:
                dst.write(src.read())
            items.append((out, name))
    items.sort(key=lambda x: x[0])
    paths = [x[0] for x in items]
    if return_rel_paths:
        return paths, [x[1] for x in items]
    return paths

def is_allowed(user_id: int) -> bool:
    if not ALLOWED_USERS or ALLOWED_USERS == {''}: return True
    return str(user_id) in ALLOWED_USERS

# ── Bot handlers ───────────────────────────────────────────────────────────────
async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_allowed(update.effective_user.id): return
    cfg = load_shop_config()
    shop = cfg.get("shop_name", "your shop") if cfg else "not configured yet"
    await update.message.reply_text(
        f"👋 *Smart Product Poster*\n\n🏪 Shop: {shop}\n"
        f"Send me a *ZIP file* with product photos. I'll auto-group them, "
        f"write descriptions, and post them as albums.\n\n"
        f"/newtemplate Name | text — save a reusable text block\n"
        f"/templates — list saved templates", parse_mode=ParseMode.MARKDOWN)

async def cmd_quota(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_allowed(update.effective_user.id): return
    await update.message.reply_text(f"📊 Gemini quota: *{rate_limiter.remaining_today}/{GEMINI_RPD}*", parse_mode=ParseMode.MARKDOWN)

async def cmd_shop(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_allowed(update.effective_user.id): return
    cfg = load_shop_config()
    text = "\n".join(f"*{k}:* {v}" for k, v in cfg.items()) if cfg else "⚠️ No config"
    await update.message.reply_text(f"🏪 *Shop config:*\n\n{text}", parse_mode=ParseMode.MARKDOWN)

async def cmd_newtemplate(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_allowed(update.effective_user.id): return
    raw = update.message.text.partition(" ")[2].strip()
    if "|" not in raw:
        await update.message.reply_text("📝 *Usage:*\n`/newtemplate Name | text`", parse_mode=ParseMode.MARKDOWN)
        return
    name, _, body = raw.partition("|")
    name, body = name.strip(), body.strip()
    templates = load_templates()
    templates[name] = body
    save_templates(templates)
    await update.message.reply_text(f"✅ Template saved as *{escape_md(name)}*", parse_mode=ParseMode.MARKDOWN)

async def cmd_templates(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_allowed(update.effective_user.id): return
    templates = load_templates()
    lines = [f"• *{escape_md(name)}*\n  {escape_md(body[:80])}…" for name, body in templates.items()]
    await update.message.reply_text("📋 *Saved templates:*\n\n" + "\n\n".join(lines) if lines else "📭 None saved.", parse_mode=ParseMode.MARKDOWN)

async def cmd_deltemplate(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_allowed(update.effective_user.id): return
    name = update.message.text.partition(" ")[2].strip()
    templates = load_templates()
    if name in templates:
        del templates[name]
        save_templates(templates)
        await update.message.reply_text(f"🗑 Deleted *{escape_md(name)}*", parse_mode=ParseMode.MARKDOWN)

async def handle_zip(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not is_allowed(update.effective_user.id): return
    doc = update.message.document
    if not doc or not doc.file_name.lower().endswith(".zip"): return

    cfg = load_shop_config()
    status_msg = await update.message.reply_text(f"📦 Downloading via MTProto…", parse_mode=ParseMode.MARKDOWN)

    tmpdir = f"/tmp/poster_{update.message.message_id}"
    os.makedirs(tmpdir, exist_ok=True)
    zip_path = os.path.join(tmpdir, doc.file_name)
    handed_off = False

    try:
        await telethon_client.start(bot_token=BOT_TOKEN)
        telethon_msg = await telethon_client.get_messages(update.effective_chat.id, ids=update.message.message_id)
        await telethon_client.download_media(telethon_msg.media, file=zip_path)

        await status_msg.edit_text(f"🤖 Analyzing photos and grouping...", parse_mode=ParseMode.MARKDOWN)

        all_images, rel_paths = extract_all_images(zip_path, tmpdir, return_rel_paths=True)
        loop = asyncio.get_running_loop()
        groups, categories, ai_error = await loop.run_in_executor(None, ai_group_images, all_images, rel_paths, cfg)

        if ai_error:
            await update.message.reply_text(f"⚠️ **AI Grouping Notice:**\n`{ai_error}`", parse_mode=ParseMode.MARKDOWN)

        total = len(groups)
        templates = load_templates()

        batch_key = f"{update.effective_chat.id}_{update.message.message_id}"
        template_names = list(templates.keys())
        buttons = [[InlineKeyboardButton("🚫 No template — post as is", callback_data=f"batchtmpl::__none__::{batch_key}")]]
        for idx, name in enumerate(template_names):
            buttons.append([InlineKeyboardButton(f"📋 {name}", callback_data=f"batchtmpl::{idx}::{batch_key}")])
        keyboard = InlineKeyboardMarkup(buttons)

        ctx.bot_data.setdefault("pending_batches", {})[batch_key] = {
            "tmpdir": tmpdir,
            "groups": groups,
            "categories": categories,
            "cfg": cfg,
            "templates": templates,
            "template_names": template_names,
            "status_msg": status_msg,
            "reply_chat_id": update.effective_chat.id,
            "reply_message_id": update.message.message_id,
        }

        await status_msg.edit_text(
            f"📦 *{escape_md(doc.file_name)}*\n🖼 Found *{total} product(s)*\n\nChoose a template style:",
            parse_mode=ParseMode.MARKDOWN, reply_markup=keyboard)
        handed_off = True
        log.info(f"Batch {batch_key} ready ({total} product(s)), waiting for template click.")

    except Exception as e:
        import html as _html
        log.exception(f"Batch preparation failed: {e}")
        await status_msg.edit_text(f"❌ Error:\n<code>{_html.escape(str(e))}</code>", parse_mode=ParseMode.HTML)
    finally:
        if not handed_off:
            shutil.rmtree(tmpdir, ignore_errors=True)

async def handle_template_choice(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    user_id = query.from_user.id
    log.info(f"Template callback received: data={query.data!r} user={user_id}")

    if not is_allowed(user_id):
        log.warning(f"Unauthorized template callback from user {user_id}")
        await query.answer("⛔ You are not allowed to use this bot.", show_alert=True)
        return

    try:
        _, tmpl_token, batch_key = query.data.split("::", 2)
    except ValueError:
        await query.answer("Invalid button data.", show_alert=True)
        return

    pending = ctx.bot_data.get("pending_batches", {}).pop(batch_key, None)
    if not pending:
        log.warning(f"Template choice received for missing/expired batch: {batch_key}")
        await query.answer("Batch expired", show_alert=True)
        try:
            await query.edit_message_text("⚠️ This batch expired (the bot may have restarted). Please resend the ZIP file.")
        except Exception:
            pass
        return

    await query.answer("Starting…")

    templates = pending["templates"]
    if tmpl_token == "__none__":
        tmpl_name = "__none__"
        tmpl_label = "No template"
        tmpl_text = ""
    else:
        template_names = pending.get("template_names", [])
        idx = safe_int(tmpl_token)
        if idx is None or not (0 <= idx < len(template_names)):
            log.warning(f"Invalid template index '{tmpl_token}' for batch {batch_key}")
            tmpl_name = "__none__"
            tmpl_label = "No template"
            tmpl_text = ""
        else:
            tmpl_name = template_names[idx]
            tmpl_label = tmpl_name
            tmpl_text = templates.get(tmpl_name, "")

    tmpdir = pending["tmpdir"]
    groups = pending["groups"]
    categories = pending["categories"]
    cfg = pending["cfg"]
    reply_chat_id = pending["reply_chat_id"]
    reply_message_id = pending["reply_message_id"]
    total = len(groups)

    log.info(f"Processing batch {batch_key}: {total} product(s), template={tmpl_label!r}")
    try:
        await query.edit_message_text(
            f"⏳ Selected: *{escape_md(tmpl_label)}*\nStarting *{total} product(s)*…",
            parse_mode=ParseMode.MARKDOWN,
        )
    except Exception as edit_err:
        log.warning(f"Failed to acknowledge template choice in message: {edit_err}")

    loop = asyncio.get_running_loop()
    posted, failed, error_details = 0, 0, []

    try:
        for i, (images, category) in enumerate(zip(groups, categories), 1):
            try:
                try:
                    await query.edit_message_text(f"⏳ Processing product *{i}/{total}*…", parse_mode=ParseMode.MARKDOWN)
                except Exception as edit_err:
                    log.warning(f"Failed to update status message for product {i}: {edit_err}")

                caption = await loop.run_in_executor(None, generate_description, images, cfg, tmpl_text, category)

                ok, err_msg = await post_album_to_channel(ctx.bot, images, caption)
                await asyncio.sleep(2)
                if ok:
                    posted += 1
                else:
                    failed += 1
                    error_details.append(f"Product {i}: {err_msg}")

                if i < total: await asyncio.sleep(12)
            except Exception as e:
                failed += 1
                err_text = f"{type(e).__name__}: {e}"
                error_details.append(f"Product {i}: {err_text}")
                log.exception(f"Unexpected error on product {i}: {err_text}")

        report = f"✅ *Done!*\n\n📮 Posted: *{posted}*\n❌ Failed: *{failed}*"
        await query.edit_message_text(report, parse_mode=ParseMode.MARKDOWN)
        if error_details:
            err_body = "🔍 Errors:\n" + "\n".join(error_details)
            await ctx.bot.send_message(
                chat_id=reply_chat_id,
                reply_to_message_id=reply_message_id,
                text=err_body[:4000],
            )
    except Exception as e:
        import html as _html
        log.exception(f"Batch posting failed for {batch_key}: {e}")
        try:
            await query.edit_message_text(f"❌ Error:\n<code>{_html.escape(str(e))}</code>", parse_mode=ParseMode.HTML)
        except Exception:
            pass
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

async def error_handler(update: object, ctx: ContextTypes.DEFAULT_TYPE):
    log.exception(f"Unhandled error while processing update {update}: {ctx.error}", exc_info=ctx.error)

# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    app = Application.builder().token(BOT_TOKEN).concurrent_updates(True).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("quota", cmd_quota))
    app.add_handler(CommandHandler("shop",  cmd_shop))
    app.add_handler(CommandHandler("newtemplate", cmd_newtemplate))
    app.add_handler(CommandHandler("templates",   cmd_templates))
    app.add_handler(CommandHandler("deltemplate", cmd_deltemplate))
    app.add_handler(CallbackQueryHandler(handle_template_choice, pattern=r"^batchtmpl::"))
    app.add_handler(MessageHandler(filters.Document.ALL, handle_zip))
    app.add_error_handler(error_handler)
    log.info("Bot is running. Send a ZIP file to start.")
    app.run_polling(drop_pending_updates=True, allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    main()
