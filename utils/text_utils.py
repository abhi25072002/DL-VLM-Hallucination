"""
text_utils.py — Text processing utilities for VLM hallucination evaluation.

Provides noun extraction, object-mention detection with synonym support,
and caption corruption utilities.
"""

import re
import random
from typing import List, Set, Dict, Optional

import nltk
from nltk.tokenize import word_tokenize


# ---------------------------------------------------------------------------
# Synonym mapping for common COCO objects
# ---------------------------------------------------------------------------
SYNONYM_MAP: Dict[str, List[str]] = {
    "person": ["person", "man", "woman", "child", "boy", "girl", "people",
               "player", "rider", "pedestrian"],
    "bicycle": ["bicycle", "bike", "cycle"],
    "car": ["car", "automobile", "vehicle", "sedan"],
    "motorcycle": ["motorcycle", "motorbike"],
    "airplane": ["airplane", "plane", "aircraft", "jet"],
    "bus": ["bus", "coach"],
    "train": ["train", "locomotive"],
    "truck": ["truck", "lorry"],
    "boat": ["boat", "ship", "vessel"],
    "traffic light": ["traffic light", "stoplight", "signal"],
    "fire hydrant": ["fire hydrant", "hydrant"],
    "stop sign": ["stop sign"],
    "bench": ["bench", "seat"],
    "bird": ["bird"],
    "cat": ["cat", "kitten", "feline"],
    "dog": ["dog", "puppy", "canine"],
    "horse": ["horse", "pony", "stallion", "mare"],
    "sheep": ["sheep", "lamb"],
    "cow": ["cow", "cattle", "bull", "calf"],
    "elephant": ["elephant"],
    "bear": ["bear"],
    "zebra": ["zebra"],
    "giraffe": ["giraffe"],
    "backpack": ["backpack", "bag", "rucksack"],
    "umbrella": ["umbrella", "parasol"],
    "handbag": ["handbag", "purse"],
    "tie": ["tie", "necktie"],
    "suitcase": ["suitcase", "luggage"],
    "frisbee": ["frisbee", "disc"],
    "skis": ["skis", "ski"],
    "snowboard": ["snowboard"],
    "sports ball": ["sports ball", "ball", "baseball", "football",
                    "soccer ball", "tennis ball"],
    "kite": ["kite"],
    "baseball bat": ["baseball bat", "bat"],
    "baseball glove": ["baseball glove", "glove", "mitt"],
    "skateboard": ["skateboard"],
    "surfboard": ["surfboard"],
    "tennis racket": ["tennis racket", "racket"],
    "bottle": ["bottle"],
    "wine glass": ["wine glass", "glass", "goblet"],
    "cup": ["cup", "mug"],
    "fork": ["fork"],
    "knife": ["knife"],
    "spoon": ["spoon"],
    "bowl": ["bowl"],
    "banana": ["banana"],
    "apple": ["apple"],
    "sandwich": ["sandwich"],
    "orange": ["orange"],
    "broccoli": ["broccoli"],
    "carrot": ["carrot"],
    "hot dog": ["hot dog", "hotdog"],
    "pizza": ["pizza"],
    "donut": ["donut", "doughnut"],
    "cake": ["cake"],
    "chair": ["chair", "seat"],
    "couch": ["couch", "sofa", "loveseat"],
    "potted plant": ["potted plant", "plant", "houseplant"],
    "bed": ["bed"],
    "dining table": ["dining table", "table", "desk"],
    "toilet": ["toilet", "commode"],
    "tv": ["tv", "television", "monitor", "screen"],
    "laptop": ["laptop", "notebook", "computer"],
    "mouse": ["mouse"],
    "remote": ["remote", "remote control"],
    "keyboard": ["keyboard"],
    "cell phone": ["cell phone", "phone", "cellphone", "mobile"],
    "microwave": ["microwave"],
    "oven": ["oven", "stove"],
    "toaster": ["toaster"],
    "sink": ["sink", "basin"],
    "refrigerator": ["refrigerator", "fridge"],
    "book": ["book"],
    "clock": ["clock"],
    "vase": ["vase"],
    "scissors": ["scissors"],
    "teddy bear": ["teddy bear", "stuffed animal"],
    "hair drier": ["hair drier", "hair dryer", "dryer"],
    "toothbrush": ["toothbrush"],
}


def ensure_nltk_data() -> None:
    """Download required NLTK data if not already present."""
    for resource in ["punkt", "punkt_tab", "averaged_perceptron_tagger",
                     "averaged_perceptron_tagger_eng"]:
        try:
            nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource
                           else f"taggers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


def extract_nouns(text: str) -> List[str]:
    """Extract nouns from text using NLTK POS tagging.

    Args:
        text: Input text string.

    Returns:
        List of noun tokens (lowercased).
    """
    ensure_nltk_data()
    tokens = word_tokenize(text.lower())
    tagged = nltk.pos_tag(tokens)
    nouns = [word for word, pos in tagged if pos.startswith("NN")]
    return nouns


def check_object_mention(
    text: str,
    obj: str,
    synonym_map: Optional[Dict[str, List[str]]] = None,
) -> bool:
    """Check whether an object (or any of its synonyms) is mentioned in text.

    Uses regex word-boundary matching for precision.

    Args:
        text: Model-generated text to search.
        obj: Canonical object name (e.g., "dog").
        synonym_map: Optional mapping from canonical name to synonyms.

    Returns:
        True if the object or a synonym is found in the text.
    """
    if synonym_map is None:
        synonym_map = SYNONYM_MAP

    text_lower = text.lower()
    synonyms = synonym_map.get(obj.lower(), [obj.lower()])

    for synonym in synonyms:
        # Escape special regex characters in multi-word synonyms
        pattern = r"\b" + re.escape(synonym) + r"\b"
        if re.search(pattern, text_lower):
            return True
    return False


def extract_mentioned_objects(
    text: str,
    vocabulary: List[str],
    synonym_map: Optional[Dict[str, List[str]]] = None,
) -> Set[str]:
    """Extract which objects from a vocabulary are mentioned in the text.

    Args:
        text: Generated text.
        vocabulary: List of canonical object names.
        synonym_map: Optional synonym mapping.

    Returns:
        Set of canonical object names found in the text.
    """
    mentioned = set()
    for obj in vocabulary:
        if check_object_mention(text, obj, synonym_map):
            mentioned.add(obj)
    return mentioned


def corrupt_caption_shuffle(caption: str) -> str:
    """Create a negative caption by shuffling words.

    Args:
        caption: Original ground-truth caption.

    Returns:
        Shuffled caption.
    """
    words = caption.split()
    if len(words) <= 1:
        return caption
    shuffled = words[:]
    random.shuffle(shuffled)
    # Ensure it's actually different
    attempts = 0
    while shuffled == words and attempts < 10:
        random.shuffle(shuffled)
        attempts += 1
    return " ".join(shuffled)


def corrupt_caption_replace_objects(
    caption: str,
    gt_objects: Set[str],
    all_objects: List[str],
    synonym_map: Optional[Dict[str, List[str]]] = None,
) -> str:
    """Create a negative caption by replacing mentioned objects with random ones.

    Args:
        caption: Original ground-truth caption.
        gt_objects: Set of ground-truth objects in the image.
        all_objects: Full vocabulary of object names.
        synonym_map: Optional synonym mapping.

    Returns:
        Caption with objects replaced by random alternatives.
    """
    if synonym_map is None:
        synonym_map = SYNONYM_MAP

    result = caption.lower()
    for obj in gt_objects:
        synonyms = synonym_map.get(obj.lower(), [obj.lower()])
        # Pick a replacement that is NOT a ground-truth object
        candidates = [o for o in all_objects if o not in gt_objects]
        if not candidates:
            continue
        replacement = random.choice(candidates)
        for syn in synonyms:
            pattern = r"\b" + re.escape(syn) + r"\b"
            result = re.sub(pattern, replacement, result)
    return result
