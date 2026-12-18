"""Phase 3: Provenance Analyzer combining C2PA credentials with EXIF/XMP/container metadata."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def analyze_provenance(
    metadata: Dict[str, Any],
    c2pa_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Synthesize provenance status, verified claims, metadata-only claims, and caveats."""
    c2pa_status = str(c2pa_result.get("status") or "NOT_FOUND")
    c2pa_verified = bool(c2pa_result.get("verified"))
    c2pa_present = bool(c2pa_result.get("c2pa_present"))
    c2pa_invalid = c2pa_status == "INVALID"

    has_exif = bool(metadata.get("exif_present"))
    has_xmp = bool(metadata.get("xmp_present"))
    has_png_text = bool(metadata.get("png_text_present"))
    has_container_tags = bool(metadata.get("container_tags_present"))
    any_metadata = has_exif or has_xmp or has_png_text or has_container_tags

    if c2pa_verified:
        provenance_status = "VERIFIED"
    elif c2pa_invalid:
        provenance_status = "INVALID"
    elif c2pa_present or any_metadata:
        provenance_status = "METADATA_ONLY"
    else:
        provenance_status = "NONE"

    findings: List[str] = []
    caveats: List[str] = []

    if c2pa_verified:
        findings.append(c2pa_result.get("summary") or "C2PA Content Credentials cryptographically verified.")
        if c2pa_result.get("actions"):
            findings.append(f"Declared C2PA actions: {', '.join(c2pa_result['actions'])}.")
    elif c2pa_invalid:
        findings.append(
            c2pa_result.get("summary")
            or "C2PA Content Credentials failed validation and cannot be trusted."
        )
        caveats.append(
            "Invalid or mismatched C2PA credentials indicate the file or its manifest was modified after signing."
        )
    elif c2pa_present:
        findings.append(
            c2pa_result.get("summary")
            or "Embedded C2PA/JUMBF box detected without cryptographic verification."
        )
        caveats.append(
            "Unverified C2PA container markers cannot establish Verified provenance."
        )
    else:
        findings.append("No C2PA Content Credentials found.")

    if has_xmp:
        xmp = metadata.get("xmp_summary") or {}
        if xmp.get("creator_tools"):
            findings.append(f"XMP CreatorTool: {', '.join(xmp['creator_tools'][:3])}.")
        if xmp.get("software_agents"):
            findings.append(f"XMP history softwareAgent: {', '.join(xmp['software_agents'][:3])}.")
        if xmp.get("digital_source_types"):
            findings.append(f"XMP DigitalSourceType: {', '.join(xmp['digital_source_types'][:2])}.")

    if not c2pa_verified:
        caveats.append(
            "Standard EXIF, XMP, PNG, and container metadata fields are self-declared and can be stripped or altered."
        )

    digital_source_type: Optional[str] = c2pa_result.get("digital_source_type")
    if not digital_source_type:
        dst_list = (metadata.get("xmp_summary") or {}).get("digital_source_types") or []
        if dst_list:
            digital_source_type = str(dst_list[0])

    return {
        "provenance_status": provenance_status,
        "c2pa_present": c2pa_present,
        "c2pa_verified": c2pa_verified,
        "c2pa_tampered_or_invalid": c2pa_invalid,
        "claim_generator": c2pa_result.get("claim_generator"),
        "signing_issuer": c2pa_result.get("signing_issuer"),
        "actions_detected": c2pa_result.get("actions") or [],
        "digital_source_type": digital_source_type,
        "ai_generator_from_provenance": c2pa_result.get("ai_generator") if c2pa_verified else None,
        "editing_app_from_provenance": c2pa_result.get("editing_application") if c2pa_verified else None,
        "provenance_findings": findings,
        "caveats": caveats,
    }
