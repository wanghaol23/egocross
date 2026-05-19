#!/usr/bin/env python3
"""Shared utilities for EgoCross template-aware candidate ranking."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


CHOICES = ("A", "B", "C", "D")
WORKSPACE_ROOT = Path(__file__).resolve().parent
QUESTION_TYPES = {
    "animal_identity",
    "interaction_object",
    "temporal_first_interaction",
    "counting",
    "spatial_region",
    "next_interaction_prediction",
    "not_visible",
    "hand_tool_interaction",
    "timestamp_localization",
    "movement_direction",
    "sports_action",
    "sport_identity",
    "action_identity",
    "object_identity",
    "tool_identity",
    "visibility",
    "generic",
}
TEMPORAL_TYPES = {"temporal_first_interaction", "timestamp_localization"}
DETAIL_TYPES = {"interaction_object", "hand_tool_interaction", "spatial_region"}
GLOBAL_TYPES = {"animal_identity", "object_identity", "counting", "not_visible"}


def option_body(option: str) -> str:
    return re.sub(r"^\s*[ABCD][\.:]\s*", "", str(option), flags=re.IGNORECASE).strip()


def normalize_options(options: list[str]) -> dict[str, str]:
    by_label: dict[str, str] = {}
    unlabeled: list[str] = []
    for option in options:
        text = str(option).strip()
        match = re.match(r"^([ABCD])[\.:]\s*(.*)$", text, flags=re.IGNORECASE)
        if match:
            by_label[match.group(1).upper()] = match.group(2).strip()
        else:
            unlabeled.append(text)

    for idx, letter in enumerate(CHOICES):
        if letter not in by_label:
            by_label[letter] = unlabeled[idx] if idx < len(unlabeled) else ""
    return by_label


def classify_question(question: str) -> str:
    ql = " ".join(question.lower().split())

    if ql.startswith("what type of animal is featured"):
        return "animal_identity"
    if ql.startswith("what object is the cat interacting with"):
        return "interaction_object"
    if ql.startswith("when does the cat first interact"):
        return "temporal_first_interaction"
    if ql.startswith("how many distinct types"):
        return "counting"
    if ql.startswith("approximately in which region"):
        return "spatial_region"
    if ql.startswith("based on the activity observed"):
        return "next_interaction_prediction"
    if "not visible" in ql:
        return "not_visible"
    if "which tool was the operator" in ql and "predominantly interacting" in ql:
        return "hand_tool_interaction"
    if "at what approximate timestamp" in ql:
        return "timestamp_localization"
    if "next direction of movement" in ql:
        return "movement_direction"
    if "what action is being performed" in ql:
        return "sports_action"
    if "how many" in ql or "number of" in ql:
        return "counting"
    if any(token in ql for token in ("which region", "where", "located", "position")):
        return "spatial_region"
    if "next" in ql or "predicted" in ql or "likely" in ql:
        return "next_interaction_prediction"
    return "generic"


def normalize_question_type(value: Any) -> str:
    qtype = str(value or "").strip().lower()
    return qtype if qtype in QUESTION_TYPES else "generic"


def build_question_type_prompt(question: str) -> str:
    type_list = "\n".join(sorted(QUESTION_TYPES))
    return f"""
You are a question type classifier for egocentric video multiple-choice VQA.

Classify the question into exactly one question_type from this list:
{type_list}

Question:
{question}

Rules:
1. Only classify the question form and intent.
2. Do not answer the question.
3. Do not mention any option.
4. Do not infer from video content.
5. Return valid JSON only.

Return:
{{
  "question_type": "...",
  "confidence": 0.0,
  "matched_clues": []
}}
""".strip()


def load_question_type_cache(path: str) -> dict[str, Any]:
    if not path:
        return {}
    cache_path = Path(path).expanduser()
    if not cache_path.is_absolute():
        cache_path = WORKSPACE_ROOT / cache_path
    if not cache_path.is_file():
        print(f"[WARN] question type cache not found: {cache_path}")
        return {}
    with cache_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        return {str(item.get("id", idx + 1)): item for idx, item in enumerate(raw) if isinstance(item, dict)}
    if isinstance(raw, dict):
        return raw
    return {}


def _norm_text(value: Any) -> str:
    return " ".join(str(value or "").lower().split())


def _entry_matches_sample(entry: Any, sample: dict[str, Any]) -> bool:
    if not isinstance(entry, dict):
        return True
    entry_domain = str(entry.get("domain", "") or entry.get("dataset", "")).strip()
    sample_domain = str(sample.get("dataset", "")).strip()
    if entry_domain and sample_domain and entry_domain != sample_domain:
        return False
    entry_question = _norm_text(entry.get("question", ""))
    sample_question = _norm_text(sample.get("question", ""))
    if entry_question and sample_question and entry_question != sample_question:
        return False
    return True


def _find_cache_entry(cache: dict[str, Any], sample: dict[str, Any]) -> Any | None:
    keys = [
        f"{sample.get('dataset', '')}:{sample.get('id', '')}",
        str(sample.get("question_id", "")),
        str(sample.get("id", "")),
    ]
    for key in keys:
        if key and key in cache and _entry_matches_sample(cache[key], sample):
            return cache[key]

    sample_domain = str(sample.get("dataset", "")).strip()
    sample_question = _norm_text(sample.get("question", ""))
    if not sample_question:
        return None
    for entry in cache.values():
        if not isinstance(entry, dict):
            continue
        entry_domain = str(entry.get("domain", "") or entry.get("dataset", "")).strip()
        entry_question = _norm_text(entry.get("question", ""))
        if entry_question == sample_question and (not entry_domain or not sample_domain or entry_domain == sample_domain):
            return entry
    return None


def get_question_type_for_sample(cache: dict[str, Any], sample: dict[str, Any]) -> tuple[str | None, str]:
    if not cache:
        return None, "regex"
    entry = _find_cache_entry(cache, sample)
    if entry is None:
        return None, "regex"
    if isinstance(entry, dict):
        return normalize_question_type(entry.get("question_type")), str(entry.get("source", "cache"))
    return normalize_question_type(entry), "cache"


def _extract_cat_object(question: str) -> str:
    match = re.search(r"first interact with (.*?) in this video", question, flags=re.IGNORECASE)
    if match:
        return match.group(1).strip(" ?'\"")
    return "the object"


def _extract_spatial_object(question: str) -> str:
    patterns = [
        r"was the ['\"]?([^'\"]+?)['\"]?\s*(?:\(|located|when|around)",
        r"was the ([^?]+?) located",
        r"region of the view was the ([^?]+?) located",
    ]
    for pattern in patterns:
        match = re.search(pattern, question, flags=re.IGNORECASE)
        if match:
            value = match.group(1).strip(" ?'\"")
            if value:
                return value
    return "object"


def _extract_hand(question: str) -> str:
    match = re.search(r"operator's\s+(left|right)\s+hand", question, flags=re.IGNORECASE)
    return f"{match.group(1).lower()} hand" if match else "hand"


def verbalize_candidate(question: str, question_type: str, option_text: str) -> str:
    option = option_text.strip()
    option_l = option[:1].lower() + option[1:] if option else option
    article = "an" if option_l[:1] in {"a", "e", "i", "o", "u"} else "a"

    if question_type == "animal_identity":
        return f"The animal featured in the video is {article} {option_l}."
    if question_type == "interaction_object":
        return f"The cat is interacting with the {option_l}."
    if question_type == "temporal_first_interaction":
        target = _extract_cat_object(question)
        return f"The cat first interacts with {target} during {option}."
    if question_type == "counting":
        if "instrument" in question.lower():
            return f"There were {option} distinct types of surgical instruments visible in the segment."
        if "tool" in question.lower():
            return f"There were {option} distinct types of tools visible in the segment."
        return f"There were {option} distinct types of objects visible in the segment."
    if question_type == "spatial_region":
        obj = _extract_spatial_object(question)
        return f"The {obj} was located in the {option} region of the view."
    if question_type == "next_interaction_prediction":
        return f"The predicted next interaction is to {option_l}."
    if question_type == "not_visible":
        return f"The {option_l} was NOT visible in the video segment."
    if question_type == "hand_tool_interaction":
        hand = _extract_hand(question)
        return f"The operator's {hand} was predominantly interacting with the {option_l}."
    if question_type == "timestamp_localization":
        return f"The event occurred around {option}."
    if question_type == "movement_direction":
        return f"The next direction of movement is {option_l}."
    if question_type == "sports_action":
        return f"The action being performed is {option_l}."
    return f"The correct answer is {option}."


def verbalized_candidates(question: str, options: list[str], question_type: str | None = None) -> dict[str, str]:
    qtype = question_type or classify_question(question)
    normalized = normalize_options(options)
    return {letter: verbalize_candidate(question, qtype, normalized[letter]) for letter in CHOICES}


def candidate_responses(
    question: str,
    options: list[str],
    question_type: str | None = None,
    response_mode: str = "verbalized",
) -> dict[str, str]:
    """Build the four completion strings used for likelihood ranking.

    ``verbalized`` is best for a base VLM because it gives semantic candidates.
    ``letter`` is often safer for official SFT checkpoints trained to emit A/B/C/D.
    """
    mode = str(response_mode or "verbalized").strip().lower()
    normalized = normalize_options(options)
    if mode == "letter":
        return {letter: letter for letter in CHOICES}
    if mode == "option":
        return {letter: normalized[letter] for letter in CHOICES}
    if mode in {"letter_option", "letter-option"}:
        return {letter: f"{letter}. {normalized[letter]}" for letter in CHOICES}
    return verbalized_candidates(question, options, question_type)


def sample_uniform(paths: list[str], max_frames: int) -> list[str]:
    if max_frames <= 0 or len(paths) <= max_frames:
        return list(paths)
    if max_frames == 1:
        return [paths[len(paths) // 2]]
    step = (len(paths) - 1) / float(max_frames - 1)
    return [paths[round(i * step)] for i in range(max_frames)]


def sample_segment(paths: list[str], max_frames: int, start_frac: float, end_frac: float) -> list[str]:
    if not paths:
        return []
    n = len(paths)
    start = max(0, min(n - 1, int(round((n - 1) * start_frac))))
    end = max(start, min(n - 1, int(round((n - 1) * end_frac))))
    return sample_uniform(paths[start : end + 1], max_frames)


def unique_keep_order(paths: list[str]) -> list[str]:
    seen = set()
    output = []
    for path in paths:
        if path not in seen:
            seen.add(path)
            output.append(path)
    return output


def select_frames_by_question_type(
    paths: list[str],
    question_type: str,
    global_frames: int = 10,
    detail_frames: int = 16,
    temporal_frames: int = 24,
    prediction_frames: int = 24,
) -> list[str]:
    """Type-aware deterministic frame policy for training and inference."""
    if question_type in {"next_interaction_prediction"}:
        early = sample_segment(paths, max(2, prediction_frames // 4), 0.0, 0.25)
        late = sample_segment(paths, max(1, prediction_frames - len(early)), 0.50, 1.0)
        return unique_keep_order(early + late)
    if question_type in TEMPORAL_TYPES:
        return sample_uniform(paths, temporal_frames)
    if question_type in DETAIL_TYPES:
        return sample_uniform(paths, detail_frames)
    if question_type in GLOBAL_TYPES:
        return sample_uniform(paths, global_frames)
    return sample_uniform(paths, global_frames)


VISUAL_NOTE_FIELDS = (
    "visible_objects",
    "main_actions",
    "spatial_relations",
    "temporal_events",
    "counting_cues",
    "uncertainty",
)


def build_visual_note_prompt(question: str) -> str:
    return f"""
You are given chronologically ordered egocentric video frames and a question.

Question:
{question}

Describe only visual observations that may be relevant to the question.

Rules:
1. Do NOT answer the question.
2. Do NOT mention any answer option.
3. Do NOT infer the correct answer.
4. Do NOT provide chain-of-thought reasoning.
5. Only describe what is visually observable.
6. If uncertain, write "uncertain".

Return a concise JSON object with:
{{
  "visible_objects": [],
  "main_actions": [],
  "spatial_relations": [],
  "temporal_events": [],
  "counting_cues": [],
  "uncertainty": ""
}}
""".strip()


def default_visual_notes() -> dict[str, Any]:
    return {
        "visible_objects": [],
        "main_actions": [],
        "spatial_relations": [],
        "temporal_events": [],
        "counting_cues": [],
        "uncertainty": "",
    }


def extract_json_object(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    candidates = [raw]
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        candidates.append(raw[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except Exception:
            continue
        if isinstance(value, dict):
            return value
    return {"uncertainty": raw[:300] if raw else "uncertain"}


def normalize_visual_notes(notes: Any) -> dict[str, Any]:
    if isinstance(notes, str):
        notes = extract_json_object(notes)
    if not isinstance(notes, dict):
        return default_visual_notes()
    normalized = default_visual_notes()
    for field in VISUAL_NOTE_FIELDS:
        value = notes.get(field, normalized[field])
        if field == "uncertainty":
            normalized[field] = str(value or "")[:300]
        elif isinstance(value, list):
            normalized[field] = [str(item).strip()[:160] for item in value if str(item).strip()][:8]
        elif value:
            normalized[field] = [str(value).strip()[:160]]
    return normalized


def visual_notes_to_text(notes: Any) -> str:
    normalized = normalize_visual_notes(notes)
    lines = []
    for field in ("visible_objects", "main_actions", "spatial_relations", "temporal_events", "counting_cues"):
        values = normalized[field]
        if values:
            label = field.replace("_", " ")
            lines.append(f"- {label}: " + "; ".join(values))
    uncertainty = normalized.get("uncertainty", "")
    if uncertainty:
        lines.append(f"- uncertainty: {uncertainty}")
    return "\n".join(lines)


def load_visual_notes_cache(path: str) -> dict[str, Any]:
    if not path:
        return {}
    cache_path = Path(path).expanduser()
    if not cache_path.is_absolute():
        cache_path = WORKSPACE_ROOT / cache_path
    if not cache_path.is_file():
        print(f"[WARN] visual notes cache not found: {cache_path}")
        return {}
    with cache_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        return {str(item.get("id", idx + 1)): item for idx, item in enumerate(raw) if isinstance(item, dict)}
    if isinstance(raw, dict):
        return raw
    return {}


def get_visual_notes_for_sample(cache: dict[str, Any], sample: dict[str, Any]) -> dict[str, Any] | None:
    if not cache:
        return None
    entry = _find_cache_entry(cache, sample)
    if entry is None:
        return None
    if isinstance(entry, dict) and "visual_notes" in entry:
        return normalize_visual_notes(entry["visual_notes"])
    if isinstance(entry, dict):
        return normalize_visual_notes(entry)
    return None


INDUSTRY_OBJECT_SYNONYMS = {
    "board": ["board", "circuit board", "pcb"],
    "button": ["button", "buttons"],
    "socket": ["socket", "sockets", "connector", "connectors"],
    "oscilloscope": ["oscilloscope", "scope"],
    "oscilloscope component": ["oscilloscope component", "oscilloscope components", "oscilloscope controls", "knob", "knobs"],
    "battery": ["battery", "batteries"],
    "power supply": ["power supply", "bench power supply"],
    "power supply cables": ["power supply cables", "power cable", "power cables", "wire", "wires", "cable", "cables"],
    "electric screwdriver": ["electric screwdriver", "powered screwdriver"],
    "screwdriver": ["screwdriver", "manual screwdriver"],
    "pliers": ["pliers", "red-handled pliers", "blue-handled pliers"],
    "probe": ["probe", "probes"],
    "components": ["component", "components", "electronic components", "small components"],
}


def is_industry_sample(sample: dict[str, Any]) -> bool:
    dataset = str(sample.get("dataset", "") or sample.get("domain", "")).lower()
    return dataset in {"enigma", "industry"} or "enigma" in dataset


def extract_scene_id_from_paths(paths: list[str]) -> str:
    for path in paths:
        match = re.search(r"ENIGMA/(?:generated/)?([^/]+)/", str(path))
        if match:
            return f"ENIGMA/{match.group(1)}"
    return ""


def canonicalize_industry_object(text: str) -> str:
    norm = re.sub(r"[_\-]+", " ", str(text).lower())
    norm = " ".join(norm.split())
    for canonical, synonyms in INDUSTRY_OBJECT_SYNONYMS.items():
        for synonym in sorted(synonyms, key=len, reverse=True):
            if re.search(rf"\b{re.escape(synonym)}\b", norm):
                return canonical
    return norm.strip()


def extract_industry_objects_from_text(question: str, options: list[str] | dict[str, str]) -> list[str]:
    if isinstance(options, dict):
        option_text = " ".join(str(value) for value in options.values())
    else:
        option_text = " ".join(str(value) for value in options)
    text = f"{question} {option_text}"
    objects = []
    for canonical, synonyms in INDUSTRY_OBJECT_SYNONYMS.items():
        if any(re.search(rf"\b{re.escape(synonym)}\b", text, flags=re.IGNORECASE) for synonym in synonyms):
            objects.append(canonical)
    for match in re.finditer(r"\b(?:contact|decontact|release)\s+(?:the\s+)?([a-z][a-z0-9 _\-]+)", text, flags=re.IGNORECASE):
        candidate = re.split(r"\b(?:at|around|from|to|in|with|and|or)\b", match.group(1))[0].strip(" .,:;")
        canonical = canonicalize_industry_object(candidate)
        if canonical and canonical not in objects:
            objects.append(canonical)
    return objects


def build_industry_memory_prompt(question: str, question_type: str, ontology_objects: list[str] | None = None) -> str:
    ontology = ", ".join(ontology_objects or sorted(INDUSTRY_OBJECT_SYNONYMS))
    return f"""
You are given chronologically ordered egocentric frames from an industrial electronics task and a question.

Question type: {question_type}

Question:
{question}

Known object vocabulary, which may be incomplete:
{ontology}

Create structured visual/task evidence for this sample.

Rules:
1. Do NOT answer the multiple-choice question.
2. Do NOT mention answer option letters.
3. Do NOT provide chain-of-thought reasoning.
4. Describe observable objects, regions, hand contacts, temporal events, and uncertainty.
5. Use concise phrases. If uncertain, write "uncertain".

Return valid JSON only:
{{
  "visible_objects": [],
  "object_regions": [{{"name": "", "region": "", "confidence": ""}}],
  "counting_inventory": {{
    "clear_categories": [],
    "possible_categories": [],
    "merge_cues": []
  }},
  "hand_object_contacts": [
    {{"frame_range": "", "hand": "", "state": "", "object": "", "confidence": ""}}
  ],
  "temporal_contact_events": [
    {{"event": "", "hand": "", "object": "", "time_hint": "", "confidence": ""}}
  ],
  "late_frame_state": {{
    "hands": "",
    "objects_near_hands": [],
    "likely_next_transition": ""
  }},
  "uncertainty": ""
}}
""".strip()


def normalize_industry_memory(memory: Any) -> dict[str, Any]:
    if isinstance(memory, str):
        memory = extract_json_object(memory)
    if not isinstance(memory, dict):
        memory = {}
    output = {
        "visible_objects": [],
        "object_regions": [],
        "counting_inventory": {"clear_categories": [], "possible_categories": [], "merge_cues": []},
        "hand_object_contacts": [],
        "temporal_contact_events": [],
        "late_frame_state": {"hands": "", "objects_near_hands": [], "likely_next_transition": ""},
        "uncertainty": "",
    }
    for field in ("visible_objects",):
        values = memory.get(field, [])
        if isinstance(values, list):
            output[field] = [str(item).strip()[:120] for item in values if str(item).strip()][:12]
        elif values:
            output[field] = [str(values).strip()[:120]]
    for field in ("object_regions", "hand_object_contacts", "temporal_contact_events"):
        values = memory.get(field, [])
        if isinstance(values, list):
            output[field] = [item for item in values if isinstance(item, dict)][:16]
    inventory = memory.get("counting_inventory", {})
    if isinstance(inventory, dict):
        output["counting_inventory"] = {
            "clear_categories": [str(x).strip()[:80] for x in inventory.get("clear_categories", []) if str(x).strip()][:16]
            if isinstance(inventory.get("clear_categories", []), list)
            else [],
            "possible_categories": [str(x).strip()[:80] for x in inventory.get("possible_categories", []) if str(x).strip()][:12]
            if isinstance(inventory.get("possible_categories", []), list)
            else [],
            "merge_cues": [str(x).strip()[:120] for x in inventory.get("merge_cues", []) if str(x).strip()][:8]
            if isinstance(inventory.get("merge_cues", []), list)
            else [],
        }
    late = memory.get("late_frame_state", {})
    if isinstance(late, dict):
        output["late_frame_state"] = {
            "hands": str(late.get("hands", ""))[:160],
            "objects_near_hands": [str(x).strip()[:80] for x in late.get("objects_near_hands", []) if str(x).strip()][:8]
            if isinstance(late.get("objects_near_hands", []), list)
            else [],
            "likely_next_transition": str(late.get("likely_next_transition", ""))[:160],
        }
    output["uncertainty"] = str(memory.get("uncertainty", ""))[:300]
    return output


def load_industry_memory_cache(path: str) -> dict[str, Any]:
    if not path:
        return {}
    cache_path = Path(path).expanduser()
    if not cache_path.is_absolute():
        cache_path = WORKSPACE_ROOT / cache_path
    if not cache_path.is_file():
        print(f"[WARN] industry memory cache not found: {cache_path}")
        return {}
    with cache_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return raw if isinstance(raw, dict) else {}


def _find_industry_sample_memory(cache: dict[str, Any], sample: dict[str, Any]) -> dict[str, Any] | None:
    sample_memory = cache.get("sample_memory", cache)
    if not isinstance(sample_memory, dict):
        return None
    entry = _find_cache_entry(sample_memory, sample)
    return entry if isinstance(entry, dict) else None


def get_industry_memory_for_sample(cache: dict[str, Any], sample: dict[str, Any]) -> dict[str, Any] | None:
    if not cache or not is_industry_sample(sample):
        return None
    scene_id = extract_scene_id_from_paths(sample.get("image_paths", []))
    sample_memory = _find_industry_sample_memory(cache, sample) or {}
    scene_atlas = cache.get("scene_atlas", {})
    if isinstance(scene_atlas, dict):
        scene_atlas = scene_atlas.get(scene_id, {})
    else:
        scene_atlas = {}
    ontology = cache.get("object_ontology", {})
    counting_policy = cache.get("counting_policy", {})
    memory = {
        "scene_id": scene_id,
        "sample_memory": sample_memory,
        "scene_atlas": scene_atlas if isinstance(scene_atlas, dict) else {},
        "object_ontology": ontology if isinstance(ontology, dict) else {},
        "counting_policy": counting_policy if isinstance(counting_policy, dict) else {},
    }
    if any(memory[key] for key in ("sample_memory", "scene_atlas", "object_ontology", "counting_policy")):
        return memory
    return None


def industry_memory_to_text(memory: Any) -> str:
    if not isinstance(memory, dict):
        return ""
    lines = []
    scene_id = memory.get("scene_id", "")
    if scene_id:
        lines.append(f"- scene id: {scene_id}")
    scene_atlas = memory.get("scene_atlas", {})
    if isinstance(scene_atlas, dict):
        stable = scene_atlas.get("stable_objects", [])
        if stable:
            parts = []
            for item in stable[:10]:
                if isinstance(item, dict):
                    name = item.get("name", "")
                    region = item.get("typical_region", "")
                    parts.append(f"{name} {region}".strip())
                else:
                    parts.append(str(item))
            lines.append("- scene atlas: " + "; ".join(parts))
    sample_memory = memory.get("sample_memory", {})
    evidence = normalize_industry_memory(sample_memory.get("visual_evidence", sample_memory)) if sample_memory else {}
    if evidence.get("visible_objects"):
        lines.append("- visible objects: " + "; ".join(evidence["visible_objects"][:10]))
    regions = evidence.get("object_regions", [])
    if regions:
        parts = []
        for item in regions[:8]:
            parts.append(f"{item.get('name', '')} {item.get('region', '')} ({item.get('confidence', '')})".strip())
        lines.append("- object regions: " + "; ".join(parts))
    inventory = evidence.get("counting_inventory", {})
    clear = inventory.get("clear_categories", []) if isinstance(inventory, dict) else []
    possible = inventory.get("possible_categories", []) if isinstance(inventory, dict) else []
    merge = inventory.get("merge_cues", []) if isinstance(inventory, dict) else []
    if clear:
        lines.append("- clear count categories: " + "; ".join(clear[:12]))
    if possible:
        lines.append("- possible count categories: " + "; ".join(possible[:8]))
    if merge:
        lines.append("- merge cues: " + "; ".join(merge[:5]))
    contacts = evidence.get("hand_object_contacts", [])
    if contacts:
        parts = []
        for item in contacts[:8]:
            parts.append(
                f"{item.get('frame_range', '')} {item.get('hand', '')} {item.get('state', '')} {item.get('object', '')} ({item.get('confidence', '')})".strip()
            )
        lines.append("- hand contacts: " + "; ".join(parts))
    events = evidence.get("temporal_contact_events", [])
    if events:
        parts = []
        for item in events[:6]:
            parts.append(
                f"{item.get('event', '')} {item.get('hand', '')} {item.get('object', '')} {item.get('time_hint', '')} ({item.get('confidence', '')})".strip()
            )
        lines.append("- contact events: " + "; ".join(parts))
    late = evidence.get("late_frame_state", {})
    if isinstance(late, dict) and any(late.values()):
        lines.append(
            "- late frame state: "
            + "; ".join(
                str(value)
                for value in (
                    late.get("hands", ""),
                    ", ".join(late.get("objects_near_hands", [])) if isinstance(late.get("objects_near_hands", []), list) else "",
                    late.get("likely_next_transition", ""),
                )
                if value
            )
        )
    policy = memory.get("counting_policy", {})
    if isinstance(policy, dict) and policy.get("merge_rules"):
        lines.append("- counting policy: " + "; ".join(str(x) for x in policy["merge_rules"][:5]))
    uncertainty = evidence.get("uncertainty", "")
    if uncertainty:
        lines.append(f"- uncertainty: {uncertainty}")
    return "\n".join(lines)


def industry_expected_count(memory: Any) -> float | None:
    if not isinstance(memory, dict):
        return None
    sample_memory = memory.get("sample_memory", {})
    for key in ("estimated_count", "calibrated_count"):
        value = sample_memory.get(key) if isinstance(sample_memory, dict) else None
        try:
            if value is not None:
                return float(value)
        except (TypeError, ValueError):
            pass
    evidence = normalize_industry_memory(sample_memory.get("visual_evidence", sample_memory)) if isinstance(sample_memory, dict) else {}
    inventory = evidence.get("counting_inventory", {})
    if not isinstance(inventory, dict):
        return None
    clear = inventory.get("clear_categories", [])
    possible = inventory.get("possible_categories", [])
    if clear or possible:
        return float(len(clear)) + 0.5 * float(len(possible))
    return None


def formatted_options(options: list[str]) -> str:
    normalized = normalize_options(options)
    return "\n".join(f"{letter}. {normalized[letter]}" for letter in CHOICES)


def build_letter_prompt(
    question: str,
    options: list[str],
    question_type: str | None = None,
    visual_notes: Any | None = None,
    industry_memory: Any | None = None,
    variant: str = "notes",
) -> str:
    """Build an enhanced SFT/inference prompt whose answer is one letter."""
    mode = str(variant or "notes").strip().lower()
    qtype = question_type or classify_question(question)
    blocks = ["You are given chronologically ordered egocentric video frames."]
    if industry_memory:
        blocks[0] = "You are given chronologically ordered egocentric video frames from an industrial assembly scenario."
    if mode in {"type", "notes", "memory", "enhanced"}:
        blocks.append(f"Question type: {qtype}")
    if mode in {"notes", "enhanced"} and visual_notes:
        notes_text = visual_notes_to_text(visual_notes)
        if notes_text:
            blocks.append(
                "Auxiliary visual notes, which may be noisy:\n"
                f"{notes_text}\n\n"
                "Use the original video frames as the primary evidence. The notes are only auxiliary."
            )
    if mode in {"memory", "enhanced"} and industry_memory:
        memory_text = industry_memory_to_text(industry_memory)
        if memory_text:
            blocks.append(
                "Industry scene/task memory, which may be noisy:\n"
                f"{memory_text}\n\n"
                "Use the original video frames as the primary evidence. The memory is only auxiliary."
            )
    blocks.append(f"Question:\n{question}")
    blocks.append(f"Options:\n{formatted_options(options)}")
    blocks.append("Answer with only one letter: A, B, C, or D.")
    return "\n\n".join(blocks)


def build_candidate_prompt(
    question: str,
    options: list[str],
    question_type: str,
    visual_notes: Any | None = None,
    industry_memory: Any | None = None,
    response_mode: str = "verbalized",
) -> str:
    opts = "\n".join(f"{letter}: {normalize_options(options)[letter]}" for letter in CHOICES)
    extra = "Frames are ordered from early to late."
    if question_type in {"temporal_first_interaction", "timestamp_localization"}:
        extra += " Preserve the temporal order when judging the answer."
    elif question_type == "next_interaction_prediction":
        extra += " Use the later frames to infer the most likely next event."
    elif question_type in {"counting", "not_visible"}:
        extra += " Cover the whole segment and reason about visibility across all frames."

    notes_text = visual_notes_to_text(visual_notes) if visual_notes else ""
    notes_block = ""
    if notes_text:
        notes_block = (
            "Automatically generated visual notes, which may be noisy:\n"
            f"{notes_text}\n\n"
            "Use the original video frames as the primary evidence. "
            "The notes are auxiliary and may be incomplete or noisy.\n\n"
        )
    memory_text = industry_memory_to_text(industry_memory) if industry_memory else ""
    memory_block = ""
    if memory_text:
        memory_block = (
            "Industry scene/task memory, which may be noisy and support-derived:\n"
            f"{memory_text}\n\n"
            "Use this memory only as weak auxiliary evidence. "
            "Prefer the current video frames when there is a conflict.\n\n"
        )

    mode = str(response_mode or "verbalized").strip().lower()
    if mode == "letter":
        ending = "Select the best option letter according to the video.\nAnswer:\n"
    elif mode == "option":
        ending = "Write the best option text only according to the video.\nAnswer:\n"
    elif mode in {"letter_option", "letter-option"}:
        ending = "Write the best option letter and option text according to the video.\nAnswer:\n"
    else:
        ending = (
            "Score whether the following candidate answer correctly answers the question according to the video.\n"
            "Candidate answer:\n"
        )

    return (
        "You are given a first-person egocentric video represented by frames.\n"
        f"{extra}\n"
        f"{notes_block}"
        f"{memory_block}"
        f"Question type: {question_type}\n\n"
        f"Question:\n{question}\n\n"
        f"Options:\n{opts}\n\n"
        f"{ending}"
    )


def extract_gold_answer(raw: dict[str, Any]) -> str:
    messages = raw.get("messages", [])
    if len(messages) < 2:
        answer = str(raw.get("answer", "")).strip().upper()
    else:
        answer = str(messages[1].get("content", "")).strip().upper()
    match = re.search(r"\b([ABCD])\b", answer)
    if match:
        return match.group(1)
    return answer[:1] if answer[:1] in CHOICES else ""
