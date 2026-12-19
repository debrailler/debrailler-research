"""Read the same Phase 4 settings bundled by the Swift package and Cargo build."""

import json
import math
from dataclasses import asdict, dataclass, fields
from importlib.resources import files
from typing import Annotated

# Midpoint of 84–112 dot intervals across a full 210–280 mm sheet at 2.5 mm spacing.
SHEET_WIDTH_DOT_INTERVALS = 98


@dataclass(frozen=True)
class OutlineSettings:
    min_aspect: float
    max_angle_cosine: float
    min_auto_area: float


@dataclass(frozen=True)
class LightingSettings:
    desktop_long_edge_px: int
    min_blur_px: float
    blur_pitch_fraction: float
    min_energy_blur_px: float
    flip_score: float


@dataclass(frozen=True)
class PitchSettings:
    long_edge_px: int
    patch_px: int
    background_sigma_px: float
    contrast_sigma_px: float
    min_contrast_variance: float
    min_spacing_px: float
    pitch_step_px: float
    max_tilt_deg: float
    tilt_step_deg: float
    patches_per_axis: int
    flank_fraction: float
    second_repeat_weight: float
    min_cell_period: float
    max_cell_period: float
    cell_period_samples: int
    column_weight: float
    cell_weight: float


@dataclass(frozen=True)
class LineSettings:
    skew_reach_widths: float
    skew_offset_heights: float
    min_local_angles: int
    max_gap_widths: float
    offset_heights: float
    across_penalty: float
    gap_percentile: float
    short_gap_ratio: float


Fraction = Annotated[float, "fraction in (0, 1]"]


def _section(record, values):
    settings = record(**values)
    for field in fields(settings):
        value = getattr(settings, field.name)
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"{field.name} must be a finite number")
        if field.type is int and (type(value) is not int or value < 1):
            raise ValueError(f"{field.name} must be a positive integer")
        if field.type is Fraction and not 0 < value <= 1:
            raise ValueError(f"{field.name} must be in (0, 1]")
    return settings


_defaults = json.loads(files(__package__).joinpath("reader-settings.json").read_text())
RECTO_PATTERN_COUNTS = tuple(_defaults["printed_model"]["recto_pattern_counts"])
if len(RECTO_PATTERN_COUNTS) != 64 or any(type(n) is not int or n < 0 for n in RECTO_PATTERN_COUNTS):
    raise ValueError("Expected a training count for each six-dot pattern")
OUTLINE = _section(OutlineSettings, _defaults["outline"])
LIGHTING = _section(LightingSettings, _defaults["lighting"])
PITCH = _section(PitchSettings, _defaults["pitch"])
LINES = _section(LineSettings, _defaults["lines"])

if not all(0 <= value <= 1 for value in asdict(OUTLINE).values()):
    raise ValueError("Outline fractions must be in [0, 1]")
if min(LIGHTING.min_blur_px, LIGHTING.min_energy_blur_px) <= 0:
    raise ValueError("Lighting blur floors must be positive")
if (
    min(
        PITCH.min_spacing_px,
        PITCH.pitch_step_px,
        PITCH.tilt_step_deg,
        PITCH.background_sigma_px,
        PITCH.contrast_sigma_px,
        PITCH.min_contrast_variance,
    )
    <= 0
):
    raise ValueError("Pitch scales and search steps must be positive")
if not (
    0 < PITCH.flank_fraction < 1
    and 0 < PITCH.min_cell_period <= PITCH.max_cell_period
    and PITCH.max_tilt_deg >= 0
    and PITCH.cell_period_samples >= 2
):
    raise ValueError("Invalid pitch search interval")

LINE_SETTINGS_JSON = json.dumps(asdict(LINES))


@dataclass(frozen=True)
class NaturalSceneModelsSettings:
    stage1_package: str
    stage1_checkpoint_sha256: str
    factorized_package: str
    factorized_checkpoint_sha256: str
    hybrid_package: str
    hybrid_checkpoint_sha256: str


@dataclass(frozen=True)
class NaturalSceneStage1Settings:
    imgsz_px: int
    conf_thr: float
    iou_thr: float
    fallback_imgsz_px: int
    fallback_conf_thr: float
    fallback_small_height_frac: float
    fallback_min_boxes: int
    fallback_cover_thr: float
    merge_v_overlap_thr: float
    merge_gap_heights: float
    max_height_ratio: float
    pad_y_frac: float
    pad_x_frac: float
    pad_x_min_heights: float
    paragraph_min_rows: int
    paragraph_min_aspect: float
    paragraph_row_sep_heights: float
    paragraph_max_row_step_heights: float
    paragraph_col_quantile: float
    paragraph_min_col_width_heights: float
    paragraph_min_wide_overlap: float
    paragraph_min_wide_frac: float


@dataclass(frozen=True)
class NaturalSceneStage2Settings:
    factorized_cand_thr: float
    factorized_tile_aspect_thr: float
    factorized_tile_window_aspect: float
    hybrid_cand_thr: float
    hybrid_tile_aspect_thr: float
    hybrid_tile_window_aspect: float
    tile_overlap: float
    tta_view_conf_margin: float
    tta_min_view_conf: float
    nms_iou_thr: float
    cell_match_dist_factor: float
    cell_match_iou_thr: float
    border_margin_px: float
    ensemble_w_fact: float
    ensemble_matched_thr: float
    ensemble_fact_solo_thr: float
    ensemble_hyb_solo_thr: float
    ensemble_match_dist_factor: float
    ensemble_match_iou_thr: float


@dataclass(frozen=True)
class NaturalSceneDecodeSettings:
    space_gap_factor: float
    singleton_thr: float
    row_y_tol_heights: float
    band_y_tol_heights: float
    region_overlap_area_thr: float
    region_adj_v_overlap_thr: float
    region_adj_h_gap_heights: float
    tilt_min_slope: float
    tilt_max_slope: float
    twin_lr_max_dx_widths: float
    twin_lr_phase_margin: float
    column_shift_thr: float
    lattice_max_anchor_err: float
    lattice_anchor_min_score: float
    lattice_anchor_reach_pitch: float
    lattice_word_gap_pitch: float


@dataclass(frozen=True)
class NaturalSceneSettings:
    models: NaturalSceneModelsSettings
    stage1: NaturalSceneStage1Settings
    stage2: NaturalSceneStage2Settings
    decode: NaturalSceneDecodeSettings


_ns_raw = _defaults["natural_scene"]
_ns_models = NaturalSceneModelsSettings(**_ns_raw["models"])
for _f in fields(_ns_models):
    _val = getattr(_ns_models, _f.name)
    if not isinstance(_val, str) or not _val:
        raise ValueError(f"natural_scene.models.{_f.name} must be a non-empty string")
    if _f.name.endswith("_sha256") and len(_val) != 64:
        raise ValueError(f"natural_scene.models.{_f.name} must be a 64-char hex SHA-256")

NATURAL_SCENE = NaturalSceneSettings(
    models=_ns_models,
    stage1=_section(NaturalSceneStage1Settings, _ns_raw["stage1"]),
    stage2=_section(NaturalSceneStage2Settings, _ns_raw["stage2"]),
    decode=_section(NaturalSceneDecodeSettings, _ns_raw["decode"]),
)

if not (0 < NATURAL_SCENE.stage1.conf_thr <= 1 and 0 < NATURAL_SCENE.stage1.iou_thr <= 1):
    raise ValueError("natural_scene.stage1 thresholds must be in (0, 1]")
if not (0 < NATURAL_SCENE.stage2.ensemble_w_fact <= 1 and 0 < NATURAL_SCENE.stage2.tile_overlap < 1):
    raise ValueError("natural_scene.stage2 weights/overlap out of range")
if not (0 <= NATURAL_SCENE.decode.tilt_min_slope < NATURAL_SCENE.decode.tilt_max_slope):
    raise ValueError("natural_scene.decode tilt slope bounds invalid")


@dataclass(frozen=True)
class DocumentGeometrySettings:
    nominal_cell_period: float
    min_cell_period: float
    max_cell_period: float
    nominal_row_period: float
    min_row_period: float
    max_row_period: float
    max_local_deformation: Fraction
    adjacent_period: float
    max_pair_dy: float


@dataclass(frozen=True)
class DocumentReaderSettings:
    max_edge_px: int
    tile_overlap_px: int
    dot_floor: Fraction
    center_floor: Fraction
    sparse_retry_floor: Fraction
    sparse_max_cells: int
    short_line_score: Fraction
    short_line_cells: int
    spaced_min_gaps: int
    spaced_fraction: Fraction


@dataclass(frozen=True)
class DocumentProbeSettings:
    max_edge_px: int
    blur_px: float
    blur_pitch: float
    contrast_clip: float
    energy_pitch: float
    region_rows: int
    region_columns: int
    dot_floor: Fraction
    min_distance: float
    max_distance: float
    center_floor: Fraction
    patch_sites: int
    patch_centers: int
    min_score: Fraction
    min_gain: Fraction
    flip_centers: int
    single_ratio: float
    unknown_ratio: float
    flip_quality: Fraction
    page_centers: int
    page_sites: int
    page_quality: Fraction
    page_gain: Fraction
    sparse_centers: int
    texture_stride_px: int
    texture_levels: int


@dataclass(frozen=True)
class DocumentBindingSettings:
    strips: int
    min_pairs: int
    min_populated_strips: int
    max_expansion: float


@dataclass(frozen=True)
class DocumentFusionSettings:
    small_scale: float
    medium_scale: float
    large_scale: float
    heat_power: int
    bit_power: int
    center_floor: Fraction
    match_distance: float
    max_bit_errors: int
    support_quality: Fraction
    mass_floor: Fraction
    unsupported_penalty: float
    min_score: float
    gain_ratio: float


@dataclass(frozen=True)
class DocumentReliefSettings:
    dot_floor: Fraction
    min_sites: int
    min_vectors: int
    blur_pitch: float
    offset_pitch: float
    contrast_floor: float
    contrast_quantile: Fraction
    derivative_blur: float
    peak_radius: float
    derivative_floor: float
    background_blur: float
    rotation_radius: float
    feather: float
    center_floor: Fraction
    mixed_minority: Fraction
    oblique_max_y: Fraction
    mixed_coherence: Fraction
    oblique_sites: int
    min_patterns: int
    handedness_gain: float
    reflect_coherence: Fraction
    adaptive_sites: int
    single_minority: Fraction
    single_coherence: Fraction
    dense_sites: int
    dense_bias: Fraction
    registration_min_x: Fraction
    registration_sites: int
    reflect_centers: int
    below_minority: Fraction
    below_coherence: Fraction
    below_coverage: Fraction
    below_quality: Fraction
    match_radius: float
    match_fraction: Fraction
    reflect_coverage: Fraction
    reflect_gain: Fraction


@dataclass(frozen=True)
class DocumentRadialSettings:
    min_vectors: int
    max_resultant: Fraction
    min_alignment: Fraction
    min_gain: Fraction
    blend_band: Fraction


@dataclass(frozen=True)
class DocumentVerificationSettings:
    center_floor: Fraction
    min_centers: int
    dot_floor: Fraction
    min_sites: int
    match_distance: float
    separation: float
    sample_offset: float
    noise_floor: float
    median_fraction: Fraction
    veto_fraction: Fraction
    center_decay: Fraction
    negative_ceiling: Fraction
    positive_floor: Fraction
    negative_decay: Fraction
    positive_decay: Fraction


@dataclass(frozen=True)
class DocumentRegistrationSettings:
    min_cells: int
    max_cells: int
    min_pitch_px: float
    max_pitch_px: float
    dot_floor: Fraction
    strong_floor: Fraction
    min_face_sites: int
    polarity_floor: float
    margin_slots: int
    max_slots: int
    min_fit_slots: int
    support_radius: float
    front_support: Fraction
    back_support: Fraction
    back_gain: Fraction
    back_search_sites: int
    back_radius: float
    front_radius: float
    example_floor: Fraction
    min_examples: int
    max_examples: int
    profile_radius: float
    detail_blur: float
    peak_radius: float
    peak_penalty: float
    center_radius: float
    center_penalty: float
    overlap_sigma: float
    optical_floor: Fraction
    overlap_cost: Fraction
    optical_range: float
    vote_sigma: float
    vote_strength: Fraction
    separation_offset: float
    separation_range: float
    sign_bias: Fraction
    sign_range: float
    separation_weight: Fraction
    polarity_weight: Fraction
    geometry_gain: float
    geometry_weight: Fraction
    known_radius: float
    bits_radius: float
    old_weight: Fraction


@dataclass(frozen=True)
class DocumentAcceptanceSettings:
    anchor_support: Fraction
    anchor_peak: Fraction
    anchor_center: Fraction
    long_row_anchors: int
    short_row_peak: Fraction
    known_support: Fraction
    fused_center: Fraction
    neighbor_peak: Fraction
    fused_support: Fraction
    known_confidence: Fraction
    neighbor_slots: int
    raw_slots: int
    raw_center: Fraction
    min_retained: Fraction
    lost_distance: float
    confirmed_distance: float
    confirmed_polarity: float
    confirmed_fraction: Fraction
    confirmed_score: Fraction
    max_slot_error: Fraction


@dataclass(frozen=True)
class DocumentLatticeSettings:
    anchor: Fraction
    high: Fraction
    off_grid: Fraction
    min_anchors: int
    period_samples: int
    period_sigma: float
    coherence_weight: float
    min_gap_ratio: Fraction
    pair_radius: float
    min_dx: float
    skew_heights: float
    box_width: float
    box_height: float
    inlier_radius: float
    duplicate_radius: float
    snap_radius: float
    bit_floor: Fraction
    dot_floor: Fraction
    weak_center: Fraction


@dataclass(frozen=True)
class DocumentSparseSettings:
    min_step: float
    max_step: float
    max_dy: float
    min_steps: int
    fit_samples: int
    inlier_radius: float
    min_fraction: Fraction
    recto_ratio: float
    dot_floor: Fraction
    min_dots: int
    owner_radius: float
    min_scale: float
    max_scale: float
    vacancy_radius: float
    match_radius: float
    peak_floor: Fraction
    bit_floor: Fraction
    max_duplicate_cells: int
    duplicate_radius: float
    score_margin: Fraction
    space_ratio: Fraction


@dataclass(frozen=True)
class DocumentDedupSettings:
    min_pitch_px: float
    max_pitch_px: float
    recto_ratio: float
    dot_floor: Fraction
    min_dots: int
    pair_distance: float
    subset_distance: float
    dot_distance: float
    max_dy: float
    phase_margin: Fraction


@dataclass(frozen=True)
class DocumentPhaseSettings:
    min_gap: float
    max_gap: float
    max_dy: float
    min_gaps: int
    page_anchors: int
    row_anchors: int
    page_coherence: Fraction
    row_coherence: Fraction
    grid_coherence: Fraction
    anomaly_coherence: Fraction
    short_gap: Fraction
    gap_error: Fraction
    phase_error: Fraction
    flip_penalty: float
    grid_weight: float
    overlap_gap: Fraction
    overlap_penalty: float
    overlap_weight: float
    full_weight_slots: int
    wide_weight: Fraction
    transition_weight: float
    min_gain: float


@dataclass(frozen=True)
class DocumentSettings:
    geometry: DocumentGeometrySettings
    reader: DocumentReaderSettings
    probe: DocumentProbeSettings
    binding: DocumentBindingSettings
    fusion: DocumentFusionSettings
    relief: DocumentReliefSettings
    radial: DocumentRadialSettings
    verification: DocumentVerificationSettings
    registration: DocumentRegistrationSettings
    acceptance: DocumentAcceptanceSettings
    lattice: DocumentLatticeSettings
    sparse: DocumentSparseSettings
    dedup: DocumentDedupSettings
    phase: DocumentPhaseSettings


def load_document_settings(values: dict) -> DocumentSettings:
    sections = {}
    if not isinstance(values, dict) or set(values) != {f.name for f in fields(DocumentSettings)}:
        raise ValueError("Missing or unexpected document settings section")
    for section in fields(DocumentSettings):
        raw = values[section.name]
        if not isinstance(raw, dict) or set(raw) != {f.name for f in fields(section.type)}:
            raise ValueError(f"Missing or unexpected setting in document.{section.name}")
        settings = _section(section.type, raw)
        if min(raw.values()) <= 0:
            raise ValueError(f"document.{section.name} settings must be positive")
        sections[section.name] = settings
    doc = DocumentSettings(**sections)
    g, b, r = doc.geometry, doc.binding, doc.reader
    if not (
        g.min_cell_period <= g.nominal_cell_period <= g.max_cell_period
        and g.min_row_period <= g.nominal_row_period <= g.max_row_period
        and g.max_local_deformation < 1
    ):
        raise ValueError("Invalid document grid bounds")
    if not (2 <= b.min_populated_strips <= b.strips and b.max_expansion >= 1):
        raise ValueError("Invalid document binding coverage or expansion")
    if (
        r.tile_overlap_px >= 1024
        or r.tile_overlap_px % 4
        or not 9 <= r.max_edge_px < 32767
        or r.sparse_retry_floor < r.center_floor
    ):
        raise ValueError("Invalid reader tile, view size or sparse retry")
    p, f, l = doc.probe, doc.fusion, doc.relief
    if not (
        p.min_distance < p.max_distance
        and 1 <= p.single_ratio <= p.unknown_ratio
        and f.small_scale < f.medium_scale < 1 < f.large_scale
        and f.max_bit_errors <= 6
        and f.gain_ratio >= 1
        and l.feather <= l.rotation_radius
        and l.offset_pitch <= 1
        and max(l.mixed_minority, l.single_minority, l.below_minority, l.dense_bias) < 0.5
    ):
        raise ValueError("Invalid probe, fusion or relief bounds")
    v, reg = doc.verification, doc.registration
    if not (
        v.positive_floor < v.negative_ceiling
        and reg.min_cells <= reg.max_cells
        and reg.min_pitch_px < reg.max_pitch_px
        and reg.min_examples <= reg.max_examples
        and reg.dot_floor <= reg.strong_floor <= reg.example_floor
        and reg.min_pitch_px * reg.profile_radius > 0.5
        and reg.known_radius <= reg.bits_radius
        and reg.max_cells <= reg.max_slots
    ):
        raise ValueError("Invalid interpoint evidence bounds")
    a, s, d, phase = doc.lattice, doc.sparse, doc.dedup, doc.phase
    if not (
        0.12 <= a.weak_center <= 0.18
        and a.weak_center < a.high <= a.anchor <= a.off_grid
        and a.period_samples >= 2
        and s.min_step < s.max_step
        and s.min_scale <= 1 <= s.max_scale
        and s.bit_floor <= s.peak_floor
        and d.min_pitch_px < d.max_pitch_px
        and d.subset_distance <= d.pair_distance
        and phase.min_gap < phase.max_gap
        and phase.overlap_gap <= phase.short_gap
        and phase.page_coherence <= phase.grid_coherence
    ):
        raise ValueError("Invalid lattice, spacing or phase bounds")
    return doc


DOCUMENT = load_document_settings(_defaults["document"])
