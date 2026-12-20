"""Structured Meta-Prompt generator combining exact human anatomy canon,
architectural ratios, PBR material ranges, and lighting specs.
"""

from __future__ import annotations

from ice.anatomy_canon import AnatomyStyle, compute_human_proportions


def build_meta_prompt(
    subject_prompt: str,
    *,
    style: AnatomyStyle = "heroic",
    height_m: float = 1.75,
) -> str:
    """Return a strict, measurable meta-prompt for 3D AI generators."""
    p = compute_human_proportions(height_m=height_m, style=style)
    return f"""\
[ICE 3D META-PROMPT — MEASURED ANATOMY, ARCHITECTURE, PBR & LIGHTING]
SUBJECT: {subject_prompt.strip()}

1. HUMAN ANATOMY CANON ({p.style.upper()} — {p.head_count} HEADS, TOTAL HEIGHT {p.height_m:.2f}m):
   - Vertical stack (feet -> crown):
     foot={p.foot_height:.3f}m, shin={p.shin_length:.3f}m, thigh={p.thigh_length:.3f}m,
     pelvis={p.pelvis_height:.3f}m, torso={p.torso_height:.3f}m, neck={p.neck_height:.3f}m, head={p.head_height:.3f}m
   - Widths & arms:
     shoulder_width={p.shoulder_width:.3f}m, hip_width={p.hip_width:.3f}m,
     upper_arm={p.upper_arm_length:.3f}m, forearm={p.forearm_length:.3f}m, hand={p.hand_length:.3f}m
   - Joint pivots (Y-up meters):
     pelvis={p.joints['pelvis']}, spine={p.joints['spine']}, chest={p.joints['chest']},
     neck={p.joints['neck']}, head={p.joints['head']}, head_top={p.joints['head_top']}
     shoulder_L={p.joints['shoulder_l']}, elbow_L={p.joints['elbow_l']}, wrist_L={p.joints['wrist_l']}
     hip_L={p.joints['hip_l']}, knee_L={p.joints['knee_l']}, ankle_L={p.joints['ankle_l']}
   - Silhouette: tapered ribcage->waist->pelvis, distinct shoulders, elbows, knees, draped tunic/cloak, swept layered wings (if angel/statue).

2. ARCHITECTURAL RATIOS:
   - Standard door height: 2.1m | 1-story wall: 3.2m | Half-timbered Tudor beams + 0.6m stone plinth
   - Pitched roof slope: 38°-45° with overhanging eaves & masonry chimney
   - Plaza paving: ashlar cobblestone grid aligned radially around central monument

3. PBR MATERIAL TARGETS:
   - Plaster wall: roughness 0.80-0.88, metallic 0.0, subtle grain bump
   - Terracotta/slate roof: roughness 0.55-0.68, metallic 0.0-0.15, tiled bump
   - Stone masonry: roughness 0.72-0.82, metallic 0.0, block mortar bump
   - Gilded bronze/gold statue: roughness 0.20-0.30, metallic 0.88-0.95
   - Water: roughness 0.06-0.14, metallic 0.5-0.7, animated ripple bump
   - Warm window glow: emissive amber (#ffa62b), strength 1.8-2.4

4. LIGHTING & SHADING:
   - Gradient sunset sky dome (horizon #ffa66b -> zenith #162447) + PMREM sky IBL reflections
   - Warm directional key sun (2.6-2.8 intensity) with soft shadows + cool cyan rim light (0.65)
   - ACES Filmic tone mapping (exposure ~1.12)
"""
