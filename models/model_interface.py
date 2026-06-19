from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModeSpec:
    value: str
    label: str
    description: str


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    family: str
    default_quality: str
    modes: tuple[ModeSpec, ...]
    media: str
    description: str
    install_hint: str
    placeholder: bool = False


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="opencv_smart",
        label="智能填充",
        family="opencv",
        default_quality="smart",
        modes=(
            ModeSpec(
                value="smart",
                label="智能填充",
                description="根据周围像素颜色和纹理进行修复。",
            ),
        ),
        media="image_video",
        description="内置 OpenCV 修复，无需额外模型，适合日常处理和兜底。",
        install_hint="无需安装。",
    ),
    ModelSpec(
        id="lama",
        label="LaMA / iopaint",
        family="lama",
        default_quality="refine_pro",
        modes=(
            ModeSpec(
                value="refine",
                label="精修",
                description="整帧 LaMA 修复，适合单图或小区域。",
            ),
            ModeSpec(
                value="refine_pro",
                label="精修Pro",
                description="局部裁剪 LaMA 修复，加 mask 优化、羽化融合和轻度时间稳定。",
            ),
        ),
        media="image_video",
        description="LaMA 深度修复模型，质量更好但需要 iopaint、torch 和模型文件。",
        install_hint="运行 bat\\install_lama_refine.bat 和 bat\\download_lama_model.bat。",
    ),
    ModelSpec(
        id="propainter",
        label="ProPainter 视频修复",
        family="propainter",
        default_quality="propainter_video",
        modes=(
            ModeSpec(
                value="propainter_video",
                label="视频精修",
                description="ProPainter 视频时序修复，适合动态视频水印和移动背景。",
            ),
        ),
        media="video",
        description="面向视频的时序修复模型，用于降低闪烁和逐帧不一致。",
        install_hint="运行 bat\\install_propainter.bat。",
        placeholder=False,
    ),
    ModelSpec(
        id="sd_inpaint",
        label="SD Inpaint 图像重绘",
        family="diffusion",
        default_quality="sd_inpaint",
        modes=(
            ModeSpec(
                value="sd_inpaint",
                label="扩散重绘",
                description="扩散模型图像重绘预留接口，后续接 SD/SDXL Inpaint。",
            ),
        ),
        media="image",
        description="面向图片的生成式重绘模型，适合复杂背景但更慢、更吃显存。",
        install_hint="预留：后续运行 bat\\install_sd_inpaint.bat。",
        placeholder=True,
    ),
)


def model_specs_payload() -> list[dict]:
    return [
        {
            **asdict(spec),
            "modes": [asdict(mode) for mode in spec.modes],
        }
        for spec in MODEL_SPECS
    ]


def get_model_spec(model_id: str | None) -> ModelSpec | None:
    if not model_id:
        return None
    return next((spec for spec in MODEL_SPECS if spec.id == model_id), None)


def model_for_quality(quality: str | None) -> ModelSpec:
    for spec in MODEL_SPECS:
        if quality in {mode.value for mode in spec.modes}:
            return spec
    return MODEL_SPECS[0]


def quality_values() -> set[str]:
    return {mode.value for spec in MODEL_SPECS for mode in spec.modes}
