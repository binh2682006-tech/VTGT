"""Chain-of-Thought prompts (paper Fig. 4 & Appendix A) and resilient response parser."""
from __future__ import annotations

import json
import re
from vtgt.schemas import SceneGraphRecord

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_LINE_ITEM_RE = re.compile(r"^\s*[-*]?\s*\[?(\d+)\]?\s*[:.\-]\s*(.+)$", re.MULTILINE)
_REFUSAL_MARKERS = (
    "i cannot fulfill",
    "i can't fulfill",
    "cannot assist",
    "content safety",
    "safety policy",
    "violates policy",
    "as an ai",
    "i am unable to",
)


def fallback_triplet_text(subject: str, relation: str, obj: str) -> str:
    return f"In the image, {subject} {relation} {obj}."


def _box_hint(sg: SceneGraphRecord, idx: int) -> str:
    x1, y1, x2, y2 = sg.objects[idx].bbox.to_normalized(sg.width, sg.height)
    return f"{int(round(x1 * 100))},{int(round(y1 * 100))},{int(round(x2 * 100))},{int(round(y2 * 100))}"


def build_cot_triplet_prompt(sg: SceneGraphRecord) -> str:
    """Build one batched CoT prompt per image (Fig. 4) indexed by triplet position."""
    lines = []
    for idx, t in enumerate(sg.triplets):
        subj = sg.objects[t.subject_idx].label
        obj = sg.objects[t.object_idx].label
        s_box = _box_hint(sg, t.subject_idx)
        o_box = _box_hint(sg, t.object_idx)
        lines.append(f"[{idx}] {subj} (box:{s_box}) -> {t.relation} -> {obj} (box:{o_box})")
    triplet_list = "\n".join(lines)
    return (
        "I will provide visual triplets in the 'subject -> relation -> object' form with normalized "
        "[0..100] box coordinates within an image. Instead of focusing on the entire image, describe "
        "additional information on attributes related to each given triplet in 2-3 sentences "
        "(such as color, texture, clothing, shape, position, and action).\n\n"
        "For example, if the triplet in the image is 'man has racket', you should describe details "
        "such as what color/texture clothes the man is wearing, what action he is performing, and "
        "what kind of racket it is in 2-3 sentences.\n\n"
        "Example:\n"
        "Q: Explain about '[0] man -> has -> racket' in the image.\n"
        "A: {\"contexts\": {\"0\": \"He is wearing a red shirt, white shorts, and white shoes. "
        "He is holding a tennis racket in his right hand and is about to hit the ball with it.\"}}\n\n"
        f"Image ID: {sg.image_id}\n"
        "Triplets:\n"
        f"{triplet_list}\n\n"
        "Return ONLY valid JSON of the form {\"contexts\": {\"0\": \"...\", \"1\": \"...\"}} "
        "with an entry for every triplet index."
    )


def _extract_json_dict(raw_text: str) -> dict | None:
    text = raw_text.strip()
    candidates = [text]
    m = _JSON_BLOCK_RE.search(text)
    if m:
        candidates.insert(0, m.group(1).strip())
    first, last = text.find("{"), text.rfind("}")
    if first != -1 and last > first:
        candidates.append(text[first : last + 1])
    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _is_refusal(text: str) -> bool:
    low = text.strip().lower()
    return any(marker in low for marker in _REFUSAL_MARKERS)


def parse_triplet_contexts(raw_text: str, sg: SceneGraphRecord) -> tuple[list[str], bool]:
    """Parse VLM output into a list aligned with sg.triplets; fill missing/refused slots safely."""
    n = len(sg.triplets)
    mapped: dict[int, str] = {}

    if raw_text and not _is_refusal(raw_text):
        parsed = _extract_json_dict(raw_text)
        if parsed is not None:
            src = parsed.get("contexts", parsed)
            if isinstance(src, dict):
                for k, v in src.items():
                    try:
                        idx = int(str(k).strip().strip("[]"))
                    except ValueError:
                        continue
                    if 0 <= idx < n and isinstance(v, str) and v.strip() and not _is_refusal(v):
                        mapped[idx] = v.strip()
        if not mapped:
            for m in _LINE_ITEM_RE.finditer(raw_text):
                idx = int(m.group(1))
                val = m.group(2).strip()
                if 0 <= idx < n and val and not _is_refusal(val):
                    mapped[idx] = val

    out: list[str] = []
    had_fallback = False
    for idx, t in enumerate(sg.triplets):
        if idx in mapped:
            out.append(mapped[idx])
        else:
            had_fallback = True
            out.append(fallback_triplet_text(sg.objects[t.subject_idx].label, t.relation, sg.objects[t.object_idx].label))
    return out, had_fallback
