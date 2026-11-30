"""Подготовка и безопасное сжатие скриншотов перед отправкой в Vision LLM.

Решает три практические задачи:
1. Экономит сетевой трафик через прокси и токены vision-моделей на 4K-скриншотах.
2. Спасает фото чеков с телефонов (9–20 МБ), которые раньше молча отбрасывались лимитом 8 МБ,
   и поворачивает их по EXIF (`exif_transpose`), чтобы текст не лежал набок.
3. Конвертирует капризный WebP/BMP в совместимые JPEG/PNG и мягко деградирует без падения,
   если контейнер временно запущен на старом Docker-образе без установленного Pillow.
"""

from __future__ import annotations

import io

from bot.logging_setup import logger

_WARNED_NO_PILLOW = False
_SKIP_RECOMPRESS_BYTES = 250 * 1024
_DEFAULT_MAX_SIDE = 1600
_TALL_SCREENSHOT_MAX_SIDE = 1920
_MAX_PIXELS = 36_000_000  # Защита от decompression bomb


def is_pillow_available() -> bool:
    try:
        import PIL  # noqa: F401
        return True
    except ImportError:
        return False


def optimize_image_bytes(
    raw_bytes: bytes,
    content_type: str = "image/png",
    max_bytes_limit: int = 8 * 1024 * 1024,
    max_side: int = _DEFAULT_MAX_SIDE,
) -> tuple[bytes, str] | None:
    """Ужимает и нормализует изображение в JPEG/PNG.

    Возвращает `(bytes, mime_type)` либо `None`, если файл битый или даже после обработки
    превышает `max_bytes_limit`.
    """
    global _WARNED_NO_PILLOW

    if not raw_bytes:
        return None

    mime = (content_type or "image/png").split(";")[0].strip().lower()
    if not mime.startswith("image/"):
        mime = "image/png"

    try:
        from PIL import Image, ImageOps
    except ImportError:
        if not _WARNED_NO_PILLOW:
            _WARNED_NO_PILLOW = True
            logger.warning(
                "Пакет Pillow не установлен в окружении — сжатие скриншотов пропущено (fallback)."
            )
        if len(raw_bytes) > max_bytes_limit:
            return None
        return raw_bytes, mime

    try:
        Image.MAX_IMAGE_PIXELS = _MAX_PIXELS
        with Image.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
            if width <= 0 or height <= 0 or (width * height) > _MAX_PIXELS:
                logger.warning("Скриншот отклонён: некорректный размер %sx%s", width, height)
                return None

            exif = img.getexif()
            orientation = exif.get(274, 1) if exif else 1

            # Маленькие PNG/JPEG без поворота EXIF не пережимаем — сохраняем побитово чёткий шрифт
            if (
                len(raw_bytes) <= _SKIP_RECOMPRESS_BYTES
                and mime in ("image/png", "image/jpeg", "image/jpg")
                and orientation == 1
                and max(width, height) <= max_side
            ):
                norm_mime = "image/jpeg" if mime == "image/jpg" else mime
                return raw_bytes, norm_mime

            img = ImageOps.exif_transpose(img)
            width, height = img.size

            # Для длинных консольных скринов (tracert, длинные чеки) оставляем чуть больше пикселей
            aspect = max(width, height) / max(min(width, height), 1)
            effective_max = _TALL_SCREENSHOT_MAX_SIDE if aspect >= 2.2 else max_side

            if max(width, height) > effective_max:
                scale = effective_max / float(max(width, height))
                new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
                resample = getattr(Image, "Resampling", Image).LANCZOS
                img = img.resize(new_size, resample=resample)

            has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
            out = io.BytesIO()

            if has_alpha:
                # Пробуем компактный PNG; если всё равно тяжёлый — укладываем на белый фон в JPEG
                img.save(out, format="PNG", optimize=True)
                result_bytes = out.getvalue()
                result_mime = "image/png"
                if len(result_bytes) > 1_200_000:
                    bg = Image.new("RGB", img.size, (255, 255, 255))
                    rgba = img.convert("RGBA")
                    bg.paste(rgba, mask=rgba.split()[3])
                    out = io.BytesIO()
                    bg.save(out, format="JPEG", quality=86, optimize=True)
                    result_bytes = out.getvalue()
                    result_mime = "image/jpeg"
            else:
                rgb = img.convert("RGB")
                rgb.save(out, format="JPEG", quality=86, optimize=True)
                result_bytes = out.getvalue()
                result_mime = "image/jpeg"

            if len(result_bytes) > max_bytes_limit:
                logger.warning(
                    "Скриншот после сжатия (%s байт) всё ещё больше лимита %s",
                    len(result_bytes),
                    max_bytes_limit,
                )
                return None

            return result_bytes, result_mime
    except Exception as exc:
        logger.warning("Не удалось обработать изображение через Pillow (%s), проверяю оригинал", exc)
        if len(raw_bytes) <= max_bytes_limit and mime in ("image/png", "image/jpeg", "image/gif"):
            return raw_bytes, mime
        return None
