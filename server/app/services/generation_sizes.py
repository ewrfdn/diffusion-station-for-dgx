"""Resolve sampling dimensions without changing any text-encoder input."""

from ..utils.errors import ServiceError

DEFAULT_RATIO = "4:3"
SHORT_EDGES = {"720p": 720, "1080p": 1088, "4k": 2160}


def _size(ratio: str, short: int, multiple: int) -> tuple[int, int]:
    # Round each axis independently from the nominal short edge. For exact ties use
    # the smaller aligned value, e.g. 720 -> 704, 2160 -> 2144 at a stride of 32.
    x, y = map(int, ratio.split(":"))
    divisor = min(x, y) * multiple

    def aligned(side):
        return ((2 * short * side + divisor - 1) // (2 * divisor)) * multiple

    return aligned(x), aligned(y)


def task_size(tier, profile) -> tuple[int, int]:
    if not isinstance(tier, str) or tier not in SHORT_EDGES:
        raise ServiceError(422, "分辨率仅支持 720p、1080p 或 4K")
    return _size(DEFAULT_RATIO, SHORT_EDGES[tier], profile.capabilities.resolution_multiple)


def snapshot_ratio(prompt):
    # Only pre-upgrade text manifests omit the field. Read them as wide without
    # modifying the bytes already pinned by training and evaluation jobs.
    return prompt.get("aspect_ratio", "auto" if prompt.get("image_sha256s") else "16:9")


def resolve_sizes(prompts, width, height, tier, multiple, *, limit, explicit_size=False):
    """Keep the compact single-size protocol whenever all prompts agree.

    New requests default to 4:3. An explicit width/height pair from an older
    client also specifies a shape. Image-conditioned prompts keep the cached size.
    """
    short = SHORT_EDGES[tier] if tier else min(width, height)
    if not tier and not explicit_size and prompts and not prompts[0].get("image_sha256s"):
        width, height = _size(DEFAULT_RATIO, short, multiple)
    sizes = {}
    for prompt in prompts or ():
        if explicit_size and not tier and "aspect_ratio" not in prompt:
            continue
        ratio = snapshot_ratio(prompt)
        if ratio == "auto":
            continue
        size = _size(ratio, short, multiple)
        if not all(256 <= axis <= limit for axis in size):
            raise ServiceError(422, f"第 {prompt['index'] + 1} 条提示词按比例换算后尺寸超出范围")
        if size != (width, height):
            sizes[str(prompt["index"])] = size
    if sizes and len(sizes) == len(prompts):
        # No prompt uses the fallback shape. Keep the run-level dimensions meaningful.
        width, height = next(iter(sizes.values()))
        sizes = {key: size for key, size in sizes.items() if size != (width, height)}
    return width, height, sizes


def require_mixed_sizes(agent):
    status = agent.get_cluster_status()
    if not isinstance(status, dict) or status.get("supports_prompt_sizes") is not True:
        raise ServiceError(409, "训练端尚不支持同一批次使用多种画面比例，请更新 Train Agent")
