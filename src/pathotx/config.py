"""
Configuration dataclasses and bundled preset loaders for PathoTx-Bench.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import yaml


def _read_preset_yaml(filename: str) -> Dict[str, Any]:
    """Read a YAML preset bundled inside ``pathotx/presets/``."""
    text = resources.files("pathotx").joinpath("presets", filename).read_text(encoding="utf-8")
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in preset {filename}, got {type(data).__name__}")
    return data


@dataclass
class QCConfig:
    """Whole-slide image quality control and tissue segmentation settings."""

    preset: str = "standard_he"
    description: str = ""
    tissue_threshold: float = 0.15
    blur_laplacian_min: float = 60.0
    min_object_size: int = 500
    closing_radius: int = 5
    opening_radius: int = 3
    fill_holes: bool = False
    adaptive_thumbnail: bool = False
    thumbnail_max_dim: int = 1024
    min_patches: int = 4
    stain_norm: bool = False
    use_optical_density: bool = False
    od_threshold: float = 0.12
    dark_nuclei_check: bool = False
    dark_nuclei_max_gray: int = 155
    dark_nuclei_min_fraction: float = 0.005
    preserve_pigment: bool = False
    ink_filter: bool = True
    ink_saturation_min: int = 170
    ink_value_max: int = 180
    ink_hue_ranges: List[List[int]] = field(default_factory=lambda: [[85, 145]])

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], preset_name: Optional[str] = None) -> QCConfig:
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        if preset_name is not None and "preset" not in filtered:
            filtered["preset"] = preset_name
        return cls(**filtered)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PanelConfig:
    """Pan-cancer biological domains, organ modules, and Hallmark marker subsets."""

    core_domains: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    organ_modules: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    hallmark_subsets: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    selected_organs: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], selected_organs: Optional[Sequence[str]] = None) -> PanelConfig:
        organs = [str(o).strip().lower() for o in (selected_organs or data.get("selected_organs") or []) if str(o).strip()]
        return cls(
            core_domains=dict(data.get("core_domains") or {}),
            organ_modules=dict(data.get("organ_modules") or {}),
            hallmark_subsets=dict(data.get("hallmark_subsets") or {}),
            selected_organs=organs,
        )

    def get_curated_genes(self, organs: Optional[Sequence[str]] = None) -> List[str]:
        """Return deduplicated list of pan-cancer core, hallmark, and selected organ module genes."""
        seen: set[str] = set()
        ordered: List[str] = []

        def _add_many(genes: Sequence[str]) -> None:
            for g in genes:
                sym = str(g).strip()
                if sym and sym not in seen:
                    seen.add(sym)
                    ordered.append(sym)

        for spec in self.core_domains.values():
            _add_many(spec.get("genes") or [])
        for spec in self.hallmark_subsets.values():
            _add_many(spec.get("genes") or [])

        target_organs = list(organs) if organs is not None else self.selected_organs
        for organ in target_organs:
            key = str(organ).strip().lower()
            if key not in self.organ_modules:
                raise ValueError(f"Unknown organ module '{organ}'. Available: {sorted(self.organ_modules)}")
            _add_many(self.organ_modules[key].get("genes") or [])
        return ordered


@dataclass
class TrainConfig:
    """Training hyperparameters for linear baselines and deep MIL/spatial models."""

    n_genes: int = 1000
    max_patches: int = 512
    epochs: int = 45
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-3
    patience: int = 15
    cosine_t_max: int = 100
    lambda_mse: float = 0.25
    lambda_corr: float = 0.75
    seed: int = 42
    device: str = "auto"
    linear_models: List[str] = field(
        default_factory=lambda: ["ridge_cv_tuned", "elastic_net_regression", "mean_predictor"]
    )
    deep_models: List[str] = field(
        default_factory=lambda: [
            "gated_attention_mil",
            "foundation_lora_adapter",
            "patch_gcn_network",
            "edge_aware_transformer",
        ]
    )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainConfig:
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


@dataclass
class BenchmarkConfig:
    """Top-level configuration driving all PathoTx-Bench subcommands."""

    project_name: str = "PathoTx-Bench"
    seed: int = 42
    # Split settings
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    stratify_cols: List[str] = field(default_factory=lambda: ["site_id", "tissue_type"])
    # Expression settings
    expr_matrix: Optional[str] = None
    expr_transform: str = "log2_p1"
    count_col: str = "tpm_unstranded"
    allowed_biotypes: Optional[List[str]] = field(default_factory=lambda: ["protein_coding"])
    force_include_genes: List[str] = field(default_factory=lambda: ["IGKC"])
    # Extraction / WSI settings
    backbone: str = "resnet50"
    tile_size: int = 512
    step_size: int = 512
    tile_um: float = 256.0
    target_mpp: Optional[float] = 0.5
    fallback_mpp: float = 0.5
    max_patches_per_slide: int = 1024
    extract_batch_size: int = 64
    num_workers: int = 4
    use_amp: bool = True
    # Sub-configs
    qc: QCConfig = field(default_factory=QCConfig)
    panels: PanelConfig = field(default_factory=lambda: load_panel_presets())
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], base_dir: Optional[Path] = None) -> BenchmarkConfig:
        """Build BenchmarkConfig from either PathoTx-Bench YAML or legacy config.yaml structure."""
        raw = dict(data)
        seed = int(raw.get("seed", raw.get("train", {}).get("seed", 42) if isinstance(raw.get("train"), dict) else 42))

        split_sec = raw.get("split") if isinstance(raw.get("split"), dict) else {}
        expr_sec = raw.get("expression") if isinstance(raw.get("expression"), dict) else {}
        ext_sec = raw.get("extract") if isinstance(raw.get("extract"), dict) else {}
        data_sec = raw.get("data") if isinstance(raw.get("data"), dict) else {}
        feat_sec = raw.get("features") if isinstance(raw.get("features"), dict) else {}
        train_sec = raw.get("train") if isinstance(raw.get("train"), dict) else {}
        legacy_train = raw.get("training") if isinstance(raw.get("training"), dict) else {}

        # QC resolution (preset string or mapping with optional `preset` base)
        qc_raw = raw.get("qc", raw.get("qc_preset", ext_sec.get("qc_preset", "standard_he")))
        qc_cfg = resolve_qc_config(qc_raw)

        # Panel resolution
        panel_raw = raw.get("panels", raw.get("panel"))
        if isinstance(panel_raw, str):
            panels_cfg = load_panel_presets(selected_organs=[panel_raw])
        elif isinstance(panel_raw, list):
            panels_cfg = load_panel_presets(selected_organs=panel_raw)
        elif isinstance(panel_raw, dict):
            base_panels = load_panel_presets(selected_organs=panel_raw.get("selected_organs"))
            if "core_domains" in panel_raw:
                base_panels.core_domains.update(panel_raw["core_domains"])
            if "organ_modules" in panel_raw:
                base_panels.organ_modules.update(panel_raw["organ_modules"])
            if "hallmark_subsets" in panel_raw:
                base_panels.hallmark_subsets.update(panel_raw["hallmark_subsets"])
            panels_cfg = base_panels
        else:
            organ = raw.get("organ")
            panels_cfg = load_panel_presets(selected_organs=[organ] if organ else None)

        # Train config
        train_merged: Dict[str, Any] = {"seed": seed}
        if legacy_train:
            opt = legacy_train.get("optimization", {})
            mdl = legacy_train.get("model", {})
            if "out_dim" in mdl:
                train_merged["n_genes"] = int(mdl["out_dim"])
            if "epochs" in opt:
                train_merged["epochs"] = int(opt["epochs"])
            if "lr" in opt:
                train_merged["lr"] = float(opt["lr"])
            if "weight_decay" in opt:
                train_merged["weight_decay"] = float(opt["weight_decay"])
        if "filter_top_genes" in expr_sec and "n_genes" not in train_sec:
            train_merged["n_genes"] = int(expr_sec["filter_top_genes"])
        if "n_top_genes" in expr_sec and "n_genes" not in train_sec:
            train_merged["n_genes"] = int(expr_sec["n_top_genes"])
        train_merged.update(train_sec)
        train_cfg = TrainConfig.from_dict(train_merged)

        # Expression transform normalization
        raw_tf = str(expr_sec.get("transform", raw.get("expr_transform", "log2_p1")))
        tf_alias = {
            "log2_tpm_plus1": "log2_p1",
            "log2_p1": "log2_p1",
            "cpm_log2_p1": "cpm_log2_p1",
            "identity": "identity",
            "none": "identity",
        }
        expr_transform = tf_alias.get(raw_tf, raw_tf)

        expr_matrix_val = expr_sec.get("expr_matrix", raw.get("expr_matrix"))
        if expr_matrix_val is not None and base_dir is not None:
            em_path = Path(str(expr_matrix_val))
            if not em_path.is_absolute() and (base_dir / em_path).exists():
                expr_matrix_val = str(base_dir / em_path)

        allowed_biotypes = expr_sec.get("allowed_biotypes", raw.get("allowed_biotypes", ["protein_coding"]))
        if allowed_biotypes is not None:
            allowed_biotypes = [str(b) for b in allowed_biotypes]

        tile_size = int(ext_sec.get("tile_size", data_sec.get("tile_size", raw.get("tile_size", 512))))
        step_size = int(ext_sec.get("step_size", data_sec.get("step", raw.get("step_size", tile_size))))
        target_mpp_raw = ext_sec.get("target_mpp", raw.get("target_mpp", 0.5))
        target_mpp = float(target_mpp_raw) if target_mpp_raw is not None else None
        fallback_mpp = float(ext_sec.get("fallback_mpp", raw.get("fallback_mpp", 0.5)))
        default_tile_um = float(tile_size) * (target_mpp if target_mpp is not None else fallback_mpp)
        tile_um = float(ext_sec.get("tile_um", raw.get("tile_um", default_tile_um)))

        proj_name = raw.get("project_name")
        if proj_name is None and isinstance(raw.get("project"), dict):
            proj_name = raw["project"].get("name", "PathoTx-Bench")

        return cls(
            project_name=str(proj_name or "PathoTx-Bench"),
            seed=seed,
            train_frac=float(split_sec.get("train_frac", 0.70)),
            val_frac=float(split_sec.get("val_frac", 0.15)),
            test_frac=float(split_sec.get("test_frac", 0.15)),
            stratify_cols=list(split_sec.get("stratify_cols", ["site_id", "tissue_type"])),
            expr_matrix=str(expr_matrix_val) if expr_matrix_val is not None else None,
            expr_transform=expr_transform,
            count_col=str(expr_sec.get("count_col", "tpm_unstranded")),
            allowed_biotypes=allowed_biotypes,
            force_include_genes=list(expr_sec.get("force_include_genes", ["IGKC"])),
            backbone=str(ext_sec.get("backbone", feat_sec.get("backbone", raw.get("backbone", "resnet50")))),
            tile_size=tile_size,
            step_size=step_size,
            tile_um=tile_um,
            target_mpp=target_mpp,
            fallback_mpp=fallback_mpp,
            max_patches_per_slide=int(ext_sec.get("max_patches_per_slide", raw.get("max_patches_per_slide", 1024))),
            extract_batch_size=int(ext_sec.get("batch_size", feat_sec.get("batch_size", 64))),
            num_workers=int(ext_sec.get("num_workers", 4)),
            use_amp=bool(ext_sec.get("use_amp", True)),
            qc=qc_cfg,
            panels=panels_cfg,
            train=train_cfg,
        )

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> BenchmarkConfig:
        cfg_path = Path(path)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config YAML not found: {cfg_path}")
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Config YAML must be a mapping, got {type(raw).__name__}")
        return cls.from_dict(raw, base_dir=cfg_path.parent)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "project_name": self.project_name,
            "seed": self.seed,
            "split": {
                "train_frac": self.train_frac,
                "val_frac": self.val_frac,
                "test_frac": self.test_frac,
                "stratify_cols": list(self.stratify_cols),
            },
            "expression": {
                "expr_matrix": self.expr_matrix,
                "transform": self.expr_transform,
                "count_col": self.count_col,
                "allowed_biotypes": self.allowed_biotypes,
                "force_include_genes": list(self.force_include_genes),
            },
            "extract": {
                "backbone": self.backbone,
                "tile_size": self.tile_size,
                "step_size": self.step_size,
                "tile_um": self.tile_um,
                "target_mpp": self.target_mpp,
                "fallback_mpp": self.fallback_mpp,
                "max_patches_per_slide": self.max_patches_per_slide,
                "batch_size": self.extract_batch_size,
                "num_workers": self.num_workers,
                "use_amp": self.use_amp,
                "qc_preset": self.qc.preset,
            },
            "qc": self.qc.to_dict(),
            "panels": {
                "selected_organs": list(self.panels.selected_organs),
            },
            "train": asdict(self.train),
        }

    def save_yaml(self, path: Union[str, Path]) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")
        return out_path


def load_qc_presets() -> Dict[str, QCConfig]:
    """Load all bundled tissue-agnostic QC presets from ``presets/qc.yaml``."""
    raw = _read_preset_yaml("qc.yaml")
    presets_raw = raw.get("presets") or {}
    return {
        str(name): QCConfig.from_dict(spec, preset_name=str(name))
        for name, spec in presets_raw.items()
    }


def resolve_qc_config(spec: Union[str, Mapping[str, Any], QCConfig, None]) -> QCConfig:
    """Resolve a QC preset name, override mapping, or QCConfig instance."""
    if isinstance(spec, QCConfig):
        return spec
    presets = load_qc_presets()
    if spec is None:
        return presets["standard_he"]
    if isinstance(spec, str):
        key = spec.strip()
        if key not in presets:
            raise ValueError(f"Unknown QC preset '{key}'. Available: {sorted(presets)}")
        return presets[key]
    if isinstance(spec, Mapping):
        preset_name = str(spec.get("preset", "standard_he")).strip()
        base = presets[preset_name].to_dict() if preset_name in presets else QCConfig(preset=preset_name).to_dict()
        merged = {**base, **dict(spec)}
        return QCConfig.from_dict(merged, preset_name=preset_name)
    raise TypeError(f"Unsupported QC specification type: {type(spec).__name__}")


def load_panel_presets(selected_organs: Optional[Sequence[str]] = None) -> PanelConfig:
    """Load pan-cancer biological domains and organ modules from ``presets/panels.yaml``."""
    raw = _read_preset_yaml("panels.yaml")
    return PanelConfig.from_dict(raw, selected_organs=selected_organs)


def load_benchmark_config(path: Optional[Union[str, Path]] = None) -> BenchmarkConfig:
    """Load a BenchmarkConfig from YAML, or return defaults if path is None."""
    if path is None:
        return BenchmarkConfig()
    return BenchmarkConfig.from_yaml(path)
