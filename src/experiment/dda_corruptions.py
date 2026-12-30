"""Project-defined corruption levels and deterministic ordered views."""

from io import BytesIO

import numpy as np
from PIL import Image

LEVELS = {
    1: (0.02, 80, 3, 28),
    2: (0.04, 60, 5, 20),
    3: (0.08, 40, 7, 12),
}
OPERATIONS = ("noise", "jpeg", "blur", "pixelation")
CHAINS = (
    ("noise", "jpeg"), ("jpeg", "noise"),
    ("blur", "pixelation"), ("pixelation", "blur"),
)
SINGLE_CONDITIONS = {
    f"{op}_l{level}": ((op,), level) for op in OPERATIONS for level in LEVELS
}
COMPOSITE_CONDITIONS = {
    f"{first}_then_{second}_l{level}": ((first, second), level)
    for first, second in CHAINS for level in LEVELS
}
CONDITIONS = {**SINGLE_CONDITIONS, **COMPOSITE_CONDITIONS}
VALIDATION_CONDITIONS = ("clean", *SINGLE_CONDITIONS)


def _uint8(image):
    return np.rint(np.clip(image, 0, 255)).astype(np.uint8)


def _motion_blur(image, length, angle):
    # Deposit length equally spaced line samples using bilinear rasterization.
    # Apply that normalized kernel with reflection at the image boundaries.
    radius = length // 2
    offsets = np.arange(-radius, radius + 1)
    y = offsets * np.sin(angle) + radius
    x = offsets * np.cos(angle) + radius
    kernel = np.zeros((length, length), dtype=np.float32)
    for row, col in zip(y, x):
        iy, ix = int(row), int(col)
        dy, dx = row - iy, col - ix
        for ky, wy in ((iy, 1 - dy), (iy + 1, dy)):
            for kx, wx in ((ix, 1 - dx), (ix + 1, dx)):
                if wy and wx:
                    kernel[ky, kx] += wy * wx / length

    height, width = image.shape[:2]
    padded = np.pad(image.astype(np.float32),
                    ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
    result = np.zeros(image.shape, dtype=np.float32)
    for row, col in zip(*np.nonzero(kernel)):
        result += kernel[row, col] * padded[row:row + height, col:col + width]
    return _uint8(result)


def render_view(image, condition, *, seed, image_id, sample_key=()):
    """Return uint8 RGB. Reversal reuses the primitive's draw for the image."""
    if condition == "clean":
        return image
    operations, level = CONDITIONS[condition]
    noise_std, quality, length, side = LEVELS[level]

    for op in operations:
        if op == "noise":
            rng = np.random.default_rng([seed, image_id, level, 1, *sample_key])
            noise = rng.standard_normal(image.shape, dtype=np.float32)
            image = _uint8(image + (255 * noise_std) * noise)
        elif op == "blur":
            rng = np.random.default_rng([seed, image_id, level, 2, *sample_key])
            image = _motion_blur(image, length, rng.uniform(0, np.pi))
        elif op == "pixelation":
            small = Image.fromarray(image).resize((side, side), Image.Resampling.NEAREST)
            image = np.array(small.resize((32, 32), Image.Resampling.NEAREST))
        else:
            with BytesIO() as buffer:
                Image.fromarray(image).save(buffer, "JPEG", quality=quality,
                                            subsampling=2, optimize=False)
                buffer.seek(0)
                with Image.open(buffer) as decoded:
                    image = np.array(decoded.convert("RGB"))
    return image
