"""Documented tool and editing-application signature registry for Media Origin Intelligence.

Only documented, evidence-backed metadata, XMP, container, encoder, and C2PA patterns
are stored here. Absence of a signature must yield UNKNOWN rather than guessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

ATTRIBUTION_STATUS_VERIFIED = "VERIFIED"
ATTRIBUTION_STATUS_METADATA_MATCH = "METADATA MATCH"
ATTRIBUTION_STATUS_POSSIBLE_MATCH = "POSSIBLE MATCH"
ATTRIBUTION_STATUS_HEURISTIC = "HEURISTIC PREDICTION"
ATTRIBUTION_STATUS_UNKNOWN = "UNKNOWN"

ALLOWED_ATTRIBUTION_STATUSES: Tuple[str, ...] = (
    ATTRIBUTION_STATUS_VERIFIED,
    ATTRIBUTION_STATUS_METADATA_MATCH,
    ATTRIBUTION_STATUS_POSSIBLE_MATCH,
    ATTRIBUTION_STATUS_HEURISTIC,
    ATTRIBUTION_STATUS_UNKNOWN,
)

# IPTC DigitalSourceType URIs that indicate generative/algorithmic media
AI_DIGITAL_SOURCE_URIS: Tuple[str, ...] = (
    "trainedalgorithmicmedia",
    "algorithmicmedia",
    "compositewithtrainedalgorithmicmedia",
)


@dataclass(frozen=True)
class ToolSignatureSpec:
    """Signature specification for an AI generation platform or editing application."""

    canonical_name: str
    category: str  # "ai_generator" | "editor"
    media_types: Tuple[str, ...]  # ("image", "video", "audio")
    exact_patterns: Tuple[str, ...]
    c2pa_issuer_hints: Tuple[str, ...] = ()
    png_parameter_hints: Tuple[str, ...] = ()
    encoder_hints: Tuple[str, ...] = ()
    requires_context: bool = False
    description: str = ""


AI_GENERATION_TOOLS: Tuple[ToolSignatureSpec, ...] = (
    # Image generation platforms
    ToolSignatureSpec(
        canonical_name="ChatGPT / OpenAI",
        category="ai_generator",
        media_types=("image",),
        exact_patterns=(
            r"(?:\b|(?<=[a-z]))chatgpt\b",
            r"(?:\b|(?<=[a-z]))gpt-?4o\b",
            r"(?:\b|(?<=[a-z]))gpt-image-1(?:\.\d+)?\b",
            r"(?:\b|(?<=[a-z]))openai(?:\b|(?=[A-Z]))",
        ),
        c2pa_issuer_hints=("openai", "chatgpt", "dall-e"),
        description="OpenAI / ChatGPT image generation metadata or C2PA provenance.",
    ),
    ToolSignatureSpec(
        canonical_name="DALL-E",
        category="ai_generator",
        media_types=("image",),
        exact_patterns=(
            r"(?:\b|(?<=[a-z]))dall[\s·-]?e(?:\s*[23])?\b",
        ),
        c2pa_issuer_hints=("dall-e", "openai"),
        description="OpenAI DALL-E metadata or Content Credentials signature.",
    ),
    ToolSignatureSpec(
        canonical_name="Google Gemini",
        category="ai_generator",
        media_types=("image",),
        exact_patterns=(
            r"(?:\b|(?<=[a-z]))google\s+gemini\b",
            r"(?:\b|(?<=[a-z]))gemini(?:\b|(?=[A-Z]))",
            r"made\s+with\s+google\s+ai",
            r"(?:\b|(?<=[a-z]))imagen(?:\s*[234])?\b",
            r"(?:\b|(?<=[a-z]))synthid\b",
        ),
        c2pa_issuer_hints=("google", "gemini", "imagen"),
        description="Google Gemini / Imagen generative metadata or Content Credentials.",
    ),
    ToolSignatureSpec(
        canonical_name="Midjourney",
        category="ai_generator",
        media_types=("image",),
        exact_patterns=(
            r"(?:\b|(?<=[a-z]))midjourney\b",
            r"--v\s*\d+(?:\.\d+)?\b.*--(?:ar|stylize|chaos|iw|niji)\b",
            r"--niji\s*\d*\b",
        ),
        c2pa_issuer_hints=("midjourney",),
        png_parameter_hints=("--v ", "--niji", "--stylize", "--ar "),
        description="Midjourney prompt parameters or application metadata.",
    ),
    ToolSignatureSpec(
        canonical_name="Adobe Firefly",
        category="ai_generator",
        media_types=("image",),
        exact_patterns=(
            r"(?:\b|(?<=[a-z]))adobe\s+firefly\b",
            r"(?:\b|(?<=[a-z]))firefly\b",
        ),
        c2pa_issuer_hints=("adobe firefly", "firefly"),
        description="Adobe Firefly generative AI provenance or XMP signature.",
    ),
    ToolSignatureSpec(
        canonical_name="FLUX",
        category="ai_generator",
        media_types=("image",),
        exact_patterns=(
            r"\bflux(?:\.1|\s*1|\s*pro|\s*dev|\s*schnell)\b",
            r"\bblack\s*forest\s*labs\b",
            r"\bfluxguidance\b",
        ),
        png_parameter_hints=("flux", "fluxguidance", "black forest labs"),
        description="Black Forest Labs FLUX diffusion signature or ComfyUI FLUX graph.",
    ),
    ToolSignatureSpec(
        canonical_name="Stable Diffusion",
        category="ai_generator",
        media_types=("image",),
        exact_patterns=(
            r"\bstable\s*diffusion\b",
            r"\bautomatic1111\b",
            r"\binvokeai\b",
            r"\bcomfyui\b",
            r"\bsdxl\b",
        ),
        png_parameter_hints=("steps:", "sampler:", "cfg scale:", "model hash:"),
        description="Stable Diffusion / Automatic1111 / ComfyUI / InvokeAI generation metadata.",
    ),
    ToolSignatureSpec(
        canonical_name="Grok / xAI",
        category="ai_generator",
        media_types=("image",),
        exact_patterns=(r"(?:\b|(?<=[a-z]))grok\b", r"\bxai\b", r"\baurora\b.*xai"),
        c2pa_issuer_hints=("xai", "grok"),
        description="xAI Grok / Aurora image generation metadata or C2PA provenance.",
    ),
    ToolSignatureSpec(
        canonical_name="Ideogram",
        category="ai_generator",
        media_types=("image",),
        exact_patterns=(r"(?:\b|(?<=[a-z]))ideogram\b",),
        c2pa_issuer_hints=("ideogram",),
        description="Ideogram AI generation metadata.",
    ),
    ToolSignatureSpec(
        canonical_name="Microsoft Designer / Bing Image Creator",
        category="ai_generator",
        media_types=("image",),
        exact_patterns=(r"\bmicrosoft\s+designer\b", r"\bbing\s+image\s+creator\b"),
        c2pa_issuer_hints=("microsoft",),
        description="Microsoft Designer / Bing Image Creator C2PA or metadata signature.",
    ),
    ToolSignatureSpec(
        canonical_name="Meta AI",
        category="ai_generator",
        media_types=("image",),
        exact_patterns=(r"\bimagined\s+with\s+ai\b", r"\bmeta\s+ai\b"),
        c2pa_issuer_hints=("meta",),
        description="Meta AI generative metadata or IPTC signature.",
    ),
    # Video generation platforms
    ToolSignatureSpec(
        canonical_name="OpenAI Sora",
        category="ai_generator",
        media_types=("video",),
        exact_patterns=(r"\bopenai\s+sora\b", r"\bsora\b"),
        c2pa_issuer_hints=("openai", "sora"),
        requires_context=True,
        description="OpenAI Sora video provenance or metadata.",
    ),
    ToolSignatureSpec(
        canonical_name="Google Veo",
        category="ai_generator",
        media_types=("video",),
        exact_patterns=(r"\bgoogle\s+veo\b", r"\bveo\s*[23]?\b"),
        c2pa_issuer_hints=("google", "veo"),
        requires_context=True,
        description="Google Veo generative video provenance or metadata.",
    ),
    ToolSignatureSpec(
        canonical_name="Runway",
        category="ai_generator",
        media_types=("video",),
        exact_patterns=(r"\brunway(?:ml)?\b", r"\bgen-[234]\b"),
        c2pa_issuer_hints=("runway",),
        description="Runway Gen-series generative video metadata.",
    ),
    ToolSignatureSpec(
        canonical_name="Kling AI",
        category="ai_generator",
        media_types=("video",),
        exact_patterns=(r"\bkling(?:\s*ai)?\b", r"\bkuaishou\s*kling\b"),
        c2pa_issuer_hints=("kling",),
        description="Kling AI video generation metadata.",
    ),
    ToolSignatureSpec(
        canonical_name="Pika",
        category="ai_generator",
        media_types=("video",),
        exact_patterns=(r"\bpika(?:\s*labs|\s*art)?\b",),
        c2pa_issuer_hints=("pika",),
        requires_context=True,
        description="Pika generative video metadata.",
    ),
    ToolSignatureSpec(
        canonical_name="Luma AI",
        category="ai_generator",
        media_types=("video",),
        exact_patterns=(r"\bluma(?:\s*ai|\s*dream\s*machine)\b", r"\bdream\s*machine\b"),
        c2pa_issuer_hints=("luma",),
        description="Luma Dream Machine generative video metadata.",
    ),
    # Audio generation platforms
    ToolSignatureSpec(
        canonical_name="ElevenLabs",
        category="ai_generator",
        media_types=("audio",),
        exact_patterns=(r"\belevenlabs\b", r"\beleven\s*labs\b"),
        c2pa_issuer_hints=("elevenlabs",),
        description="ElevenLabs voice synthesis metadata.",
    ),
    ToolSignatureSpec(
        canonical_name="OpenAI Audio",
        category="ai_generator",
        media_types=("audio",),
        exact_patterns=(r"\bopenai\s*(?:tts|audio|voice)\b", r"\btts-1(?:-hd)?\b"),
        c2pa_issuer_hints=("openai",),
        description="OpenAI TTS / audio synthesis metadata.",
    ),
    ToolSignatureSpec(
        canonical_name="Google AI Audio",
        category="ai_generator",
        media_types=("audio",),
        exact_patterns=(r"\bgoogle\s*(?:cloud\s*)?tts\b", r"\bchirp\b", r"\blyria\b"),
        c2pa_issuer_hints=("google",),
        description="Google AI speech or music synthesis metadata.",
    ),
    ToolSignatureSpec(
        canonical_name="Suno",
        category="ai_generator",
        media_types=("audio",),
        exact_patterns=(r"\bsuno(?:\s*ai)?\b",),
        c2pa_issuer_hints=("suno",),
        description="Suno AI music generation metadata.",
    ),
    ToolSignatureSpec(
        canonical_name="Udio",
        category="ai_generator",
        media_types=("audio",),
        exact_patterns=(r"\budio(?:\s*ai)?\b",),
        c2pa_issuer_hints=("udio",),
        description="Udio AI audio generation metadata.",
    ),
)

EDITING_APPLICATIONS: Tuple[ToolSignatureSpec, ...] = (
    # Image editors
    ToolSignatureSpec(
        canonical_name="Adobe Photoshop",
        category="editor",
        media_types=("image",),
        exact_patterns=(r"\badobe\s+photoshop\b", r"\bphotoshop\b"),
        c2pa_issuer_hints=("adobe photoshop", "photoshop"),
        description="Adobe Photoshop EXIF Software, XMP CreatorTool/History, or C2PA signature.",
    ),
    ToolSignatureSpec(
        canonical_name="Adobe Lightroom",
        category="editor",
        media_types=("image",),
        exact_patterns=(r"\badobe\s+photoshop\s+lightroom\b", r"\blightroom\b"),
        c2pa_issuer_hints=("lightroom",),
        description="Adobe Lightroom catalog/export metadata signature.",
    ),
    ToolSignatureSpec(
        canonical_name="Picsart",
        category="editor",
        media_types=("image",),
        exact_patterns=(r"\bpicsart\b",),
        c2pa_issuer_hints=("picsart",),
        description="Picsart mobile/web editing metadata signature.",
    ),
    ToolSignatureSpec(
        canonical_name="Canva",
        category="editor",
        media_types=("image", "video"),
        exact_patterns=(r"\bcanva\b",),
        c2pa_issuer_hints=("canva",),
        description="Canva design export metadata signature.",
    ),
    ToolSignatureSpec(
        canonical_name="Snapseed",
        category="editor",
        media_types=("image",),
        exact_patterns=(r"\bsnapseed\b",),
        description="Snapseed photo editing EXIF/XMP signature.",
    ),
    ToolSignatureSpec(
        canonical_name="GIMP",
        category="editor",
        media_types=("image",),
        exact_patterns=(r"\bgimp\b", r"\bgnu\s+image\s+manipulation\s+program\b"),
        description="GIMP software or comment metadata signature.",
    ),
    ToolSignatureSpec(
        canonical_name="Affinity Photo",
        category="editor",
        media_types=("image",),
        exact_patterns=(r"\baffinity\s+photo\b", r"\bserif\s+affinity\b"),
        description="Affinity Photo application signature.",
    ),
    ToolSignatureSpec(
        canonical_name="Pixlr",
        category="editor",
        media_types=("image",),
        exact_patterns=(r"\bpixlr\b",),
        description="Pixlr web editor metadata signature.",
    ),
    # Video editors
    ToolSignatureSpec(
        canonical_name="Adobe Premiere Pro",
        category="editor",
        media_types=("video",),
        exact_patterns=(r"\badobe\s+premiere\b", r"\bpremiere\s+pro\b"),
        c2pa_issuer_hints=("premiere",),
        description="Adobe Premiere Pro encoding/XMP metadata.",
    ),
    ToolSignatureSpec(
        canonical_name="Adobe After Effects",
        category="editor",
        media_types=("video",),
        exact_patterns=(r"\bafter\s+effects\b",),
        c2pa_issuer_hints=("after effects",),
        description="Adobe After Effects render metadata.",
    ),
    ToolSignatureSpec(
        canonical_name="CapCut",
        category="editor",
        media_types=("video",),
        exact_patterns=(r"\bcapcut\b", r"\bbytedance.*capcut\b"),
        description="CapCut mobile/desktop export metadata.",
    ),
    ToolSignatureSpec(
        canonical_name="DaVinci Resolve",
        category="editor",
        media_types=("video",),
        exact_patterns=(r"\bdavinci\s+resolve\b", r"\bblackmagic\s+design\b"),
        encoder_hints=("blackmagic", "davinci"),
        description="Blackmagic DaVinci Resolve export metadata.",
    ),
    ToolSignatureSpec(
        canonical_name="Final Cut Pro",
        category="editor",
        media_types=("video",),
        exact_patterns=(r"\bfinal\s+cut\s+pro\b", r"\bcompressor\b.*apple"),
        description="Apple Final Cut Pro metadata.",
    ),
    # Audio editors
    ToolSignatureSpec(
        canonical_name="Audacity",
        category="editor",
        media_types=("audio",),
        exact_patterns=(r"\baudacity\b",),
        encoder_hints=("audacity",),
        description="Audacity ID3/RIFF/Vorbis software tag.",
    ),
    ToolSignatureSpec(
        canonical_name="Adobe Audition",
        category="editor",
        media_types=("audio",),
        exact_patterns=(r"\badobe\s+audition\b", r"\baudition\b"),
        description="Adobe Audition XMP/BWF/ID3 tag.",
    ),
    ToolSignatureSpec(
        canonical_name="FL Studio",
        category="editor",
        media_types=("audio",),
        exact_patterns=(r"\bfl\s*studio\b", r"\bimage-line\b"),
        description="FL Studio export metadata tag.",
    ),
    ToolSignatureSpec(
        canonical_name="GarageBand",
        category="editor",
        media_types=("audio",),
        exact_patterns=(r"\bgarageband\b",),
        description="Apple GarageBand encoding metadata.",
    ),
    ToolSignatureSpec(
        canonical_name="Ableton Live",
        category="editor",
        media_types=("audio",),
        exact_patterns=(r"\bableton(?:\s+live)?\b",),
        description="Ableton Live audio export metadata.",
    ),
)


@dataclass(frozen=True)
class SignatureMatch:
    """Represents a concrete evidence-backed match against metadata/provenance fields."""

    tool_name: str
    category: str
    match_strength: str  # "METADATA MATCH" or "POSSIBLE MATCH"
    matched_fields: Tuple[str, ...]
    matched_values: Tuple[str, ...]
    reason: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "tool_name": self.tool_name,
            "category": self.category,
            "match_strength": self.match_strength,
            "matched_fields": list(self.matched_fields),
            "matched_values": list(self.matched_values),
            "reason": self.reason,
        }


def match_tool_signatures(
    media_type: str,
    field_map: Dict[str, str],
    specs: Tuple[ToolSignatureSpec, ...],
) -> List[SignatureMatch]:
    """Match documented tool signatures strictly against extracted metadata field values.

    Never matches on absent fields or generic filenames alone unless explicitly tagged in
    metadata fields such as EXIF Software, XMP CreatorTool, PNG parameters, or container tags.
    """
    normalized_type = media_type.strip().lower()
    matches: List[SignatureMatch] = []

    for spec in specs:
        if normalized_type not in spec.media_types:
            continue

        hit_fields: List[str] = []
        hit_values: List[str] = []

        for field_name, raw_val in field_map.items():
            if not raw_val:
                continue
            val = str(raw_val).strip()
            if not val:
                continue

            matched_regex = any(
                re.search(pat, val, flags=re.IGNORECASE) for pat in spec.exact_patterns
            )
            matched_png_param = False
            if spec.png_parameter_hints and "png" in field_name.lower():
                lowered = val.lower()
                hint_hits = sum(1 for h in spec.png_parameter_hints if h in lowered)
                # Require at least 2 generation parameters (e.g. Steps: + Sampler:) to avoid coincidences
                if spec.canonical_name == "Stable Diffusion" and hint_hits >= 2:
                    matched_png_param = True
                elif spec.canonical_name != "Stable Diffusion" and hint_hits >= 1:
                    matched_png_param = True

            if matched_regex or matched_png_param:
                # Skip ambiguous short terms like "sora" / "pika" / "veo" if matched only in filename
                if spec.requires_context and field_name == "filename":
                    continue
                hit_fields.append(field_name)
                hit_values.append(val[:180])

        if hit_fields:
            only_weak_fields = all(
                f in {"filename", "comment_heuristic"} for f in hit_fields
            )
            strength = (
                ATTRIBUTION_STATUS_POSSIBLE_MATCH
                if only_weak_fields
                else ATTRIBUTION_STATUS_METADATA_MATCH
            )
            matches.append(
                SignatureMatch(
                    tool_name=spec.canonical_name,
                    category=spec.category,
                    match_strength=strength,
                    matched_fields=tuple(hit_fields),
                    matched_values=tuple(hit_values),
                    reason=(
                        f"Matched {spec.canonical_name} signature in "
                        f"{', '.join(hit_fields[:3])}."
                    ),
                )
            )

    return matches


def detect_digital_source_type_ai(field_map: Dict[str, str]) -> Optional[str]:
    """Detect standardized IPTC/XMP/C2PA DigitalSourceType URI indicating AI generation."""
    for key, val in field_map.items():
        lk = key.lower()
        if (
            "digitalsourcetype" not in lk
            and "xmp" not in lk
            and "c2pa" not in lk
        ):
            continue
        lowered = str(val).lower()
        for uri_token in AI_DIGITAL_SOURCE_URIS:
            if uri_token in lowered:
                return str(val).strip()[:200]
    return None


def match_filename_hints(filename: Optional[str], media_type: str) -> List[SignatureMatch]:
    """Match recognizable platform export filename conventions as weak POSSIBLE MATCH signals."""
    if not filename:
        return []
    name = filename.strip()
    lower = name.lower()
    kind = media_type.strip().lower()
    matches: List[SignatureMatch] = []

    ai_rules: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
        ("image", (r"^chatgpt[\s_-]?image", r"^file-[a-z0-9]{12,}\.webp$", r"openai"), "ChatGPT / OpenAI"),
        ("image", (r"^gemini_generated_image", r"gemini", r"^imagen[_-]"), "Google Gemini"),
        ("image", (r"dall[\s._-]?e",), "DALL-E"),
        ("image", (r"midjourney", r"^mj_"), "Midjourney"),
        ("image", (r"firefly",), "Adobe Firefly"),
        ("image", (r"flux",), "FLUX"),
        ("image", (r"stable[\s_-]?diffusion", r"comfyui"), "Stable Diffusion"),
        ("image", (r"grok",), "Grok / xAI"),
        ("image", (r"ideogram",), "Ideogram"),
        ("video", (r"sora",), "OpenAI Sora"),
        ("video", (r"veo",), "Google Veo"),
        ("video", (r"runway", r"gen-[234]"), "Runway"),
        ("video", (r"kling",), "Kling AI"),
        ("video", (r"pika",), "Pika"),
        ("video", (r"luma|dream[\s_-]?machine",), "Luma AI"),
        ("audio", (r"elevenlabs",), "ElevenLabs"),
        ("audio", (r"suno",), "Suno"),
        ("audio", (r"udio",), "Udio"),
    )
    ed_rules: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
        ("image", (r"photoshop",), "Adobe Photoshop"),
        ("image", (r"lightroom",), "Adobe Lightroom"),
        ("image", (r"canva",), "Canva"),
        ("image", (r"picsart",), "Picsart"),
        ("image", (r"snapseed",), "Snapseed"),
        ("image", (r"gimp",), "GIMP"),
        ("video", (r"premiere",), "Adobe Premiere Pro"),
        ("video", (r"after[\s_-]?effects",), "Adobe After Effects"),
        ("video", (r"capcut",), "CapCut"),
        ("video", (r"davinci",), "DaVinci Resolve"),
        ("audio", (r"audacity",), "Audacity"),
        ("audio", (r"audition",), "Adobe Audition"),
    )

    for rule_type, pats, label in ai_rules:
        if rule_type != kind:
            continue
        if any(re.search(p, lower) for p in pats):
            matches.append(
                SignatureMatch(
                    tool_name=label,
                    category="ai_generator",
                    match_strength=ATTRIBUTION_STATUS_POSSIBLE_MATCH,
                    matched_fields=("filename_pattern",),
                    matched_values=(name[:120],),
                    reason=f"Export filename convention matches {label} pattern.",
                )
            )

    for rule_type, pats, label in ed_rules:
        if rule_type != kind:
            continue
        if any(re.search(p, lower) for p in pats):
            matches.append(
                SignatureMatch(
                    tool_name=label,
                    category="editor",
                    match_strength=ATTRIBUTION_STATUS_POSSIBLE_MATCH,
                    matched_fields=("filename_pattern",),
                    matched_values=(name[:120],),
                    reason=f"Filename convention references {label}.",
                )
            )

    return matches
