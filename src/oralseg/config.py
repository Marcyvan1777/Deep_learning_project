"""Project-wide constants. Edit CLASS_MAP after inspecting the metadata (see scripts/prepare_data.py)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"            # alternative location for the Zenodo files
IMAGES_DIR = ROOT / "Images" / "Images"    # the 3,000 jpgs from Images.zip


def _find(*patterns: str) -> Path:
    """First file matching any pattern (relative to ROOT). Zenodo downloads may be renamed, e.g. 'Annotation(2).json'."""
    for pat in patterns:
        hits = sorted(ROOT.glob(pat))
        if hits:
            return hits[0]
    return ROOT / patterns[-1].replace("*", "")


ANNOTATION_JSON = _find("Images/Annotation/Annotation*.json", "data/raw/Annotation*.json")
IMAGEWISE_CSV = _find("Images/Tabular/Imagewise*.csv", "data/raw/Imagewise*.csv")
PATIENTWISE_CSV = _find("Images/Tabular/Patientwise*.csv", "data/raw/Patientwise*.csv")
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

# ---------------------------------------------------------------------------
# Class mapping: Sri Lankan dataset label  ->  project 4-class schema.
# Written down BEFORE any experiment, as the brief requires.
#   healthy  -> normal
#   benign   -> normal_variation   (caveat: "benign" is broader than "normal variation")
#   OPMD     -> opmd
#   OCA      -> cancer
# Keys are matched case-insensitively after stripping spaces/underscores/hyphens.
# ---------------------------------------------------------------------------
CLASS_MAP = {
    "healthy": "normal",
    "normal": "normal",
    "benign": "normal_variation",
    "benignlesion": "normal_variation",
    "opmd": "opmd",
    "oralpotentiallymalignantdisorder": "opmd",
    "oralpotentiallymalignantdisorders": "opmd",
    "oca": "cancer",
    "oralcancer": "cancer",
    "cancer": "cancer",
}
CLASSES = ["normal", "normal_variation", "opmd", "cancer"]

# COCO category names that are NOT lesions (the oral-cavity outline). Matched case-insensitively as substrings.
NON_LESION_CATEGORY_KEYWORDS = ["cavity", "mouth"]

# Working resolution: images and masks are resized so the longest side is this many pixels.
LONG_SIDE = 1024

# Hugging Face model ids (ViT-B for both, so the comparison is like-for-like).
MODEL_IDS = {
    "sam": "facebook/sam-vit-base",
    "medsam": "flaviagiammarino/medsam-vit-base",
    "medsam_pad": "flaviagiammarino/medsam-vit-base",  # ablation: same weights, aspect-preserving letterbox
    "sam_huge": "facebook/sam-vit-huge",  # optional, GPU only
}

ACCEPT_DICE = 0.8  # "acceptable mask" threshold from the brief


# Clinical diagnosis in Imagewise_Data.csv: ~140 free-text spellings with typos ("Leukplakia",
# "Erythroplkia", "Verucouss Ca") and combinations ("Leukoplakia + OSF"). `diagnosis` keeps the text
# (whitespace-normalised); `diagnosis_group` maps it to a clinical family with keyword rules. The first
# rule that matches wins, so a combination goes to its most severe component.
DIAGNOSIS_GROUPS = [
    ("normal", ["normal mucosa"]),             # first: "mucosa" would otherwise match "muco" (mucocele)
    ("oral cancer", ["cancer", "carcinoma", "verucouss ca"]),
    ("erythroplakia", ["erythropl", "erythroleuk"]),
    ("leukoplakia", ["leuk", "pvl"]),          # incl. proliferative verrucous leukoplakia; not leukoedema (below)
    ("OSF", ["osf", "submucous"]),
    ("OLP / lichenoid", ["olp", "olr", "lichen", "lichan", "lr", "dle"]),
    ("verrucous lesion", ["verruc", "veruco"]),
    ("candidiasis", ["candid", "candias"]),
    ("vesiculobullous / EM", ["vbd", "vesiculo", "pemphig", "erythema multi", "erythma multi"]),
    ("ulcer", ["ulcer", "rau", "aphth", "apthous", "trauma", "trumatic", "frictional", "bit"]),
    ("tongue condition", ["tongue", "toungue", "glossitis", "papill", "papilitis", "depapil", "depaill", "mrg"]),
    ("benign growth", ["polyp", "fep", "fibro", "epulis", "muco", "ranula", "cyst", "granuloma", "lipoma",
                       "angioma", "papiloma", "wart", "osteoma", "neuroma", "varix", "hyperplasia", "tumour"]),
]


def normalise_diagnosis(s) -> str:
    return " ".join(s.split()) if isinstance(s, str) else "unknown"


def diagnosis_group(s) -> str:
    t = normalise_diagnosis(s).lower()
    if "leukoedema" in t or "leukodema" in t:
        return "other"
    for group, keys in DIAGNOSIS_GROUPS:
        if any(k in t for k in keys):
            return group
    return "other"


def normalise_label(s: str) -> str:
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def map_class(raw_label: str) -> str:
    key = normalise_label(raw_label)
    if key not in CLASS_MAP:
        raise KeyError(
            f"Unknown diagnosis label {raw_label!r} (normalised {key!r}). "
            f"Add it to CLASS_MAP in src/oralseg/config.py."
        )
    return CLASS_MAP[key]


def patient_id_from_filename(fname: str) -> str:
    """'C-10-12-5.jpg' -> 'C-10', 'N-001-03.jpg' -> 'N-001'. Gives exactly 714 ids = 714 patients."""
    stem = Path(fname).stem
    parts = stem.split("-")
    return f"{parts[0]}-{parts[1]}"
