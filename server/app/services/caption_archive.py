"""Import a ZIP of caption inputs without exposing partially extracted images."""

import re
import shutil
import stat
import unicodedata
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO, NamedTuple, TypeVar
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

from PIL import Image

from ..utils.errors import ServiceError
from ..utils.paths import IMAGE_EXTENSIONS, is_link
from .directories import STAGING_PREFIX, is_staging_directory

MAX_ARCHIVE_BYTES = 2 * 1024**3
MAX_INDEX_BYTES = 8 * 1024**2
MAX_ENTRIES = 20_000
MAX_IMAGE_BYTES = 64 * 1024**2
MAX_EXTRACTED_BYTES = 8 * 1024**3
_DEVICE_NAME = re.compile(r"^(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³]) *(?:\.|$)", re.IGNORECASE)
T = TypeVar("T")


class CaptionEntry(NamedTuple):
    info: ZipInfo
    path: Path


def archive_filename(filename: str) -> str:
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    if not name.lower().endswith(".zip") or len(name) > 255 or any(ord(char) < 32 for char in name):
        raise ServiceError(400, "请选择一个 ZIP 压缩包")
    return name


def archive_key(name: str) -> str:
    return unicodedata.normalize("NFC", name).casefold()


class ZipReader:
    """Limit the central directory read before ZipFile builds its list of entries."""

    def __init__(self, stream: BinaryIO):
        self._stream = stream
        self.seek = stream.seek
        self.tell = stream.tell
        self.seekable = stream.seekable

    def read(self, size: int = -1) -> bytes:
        if size > MAX_INDEX_BYTES:
            raise ServiceError(413, "ZIP 文件索引过大，请分成多个压缩包")
        return self._stream.read(size)


def _entry_name(entry: ZipInfo) -> str:
    # Prefer an explicit Unicode path. Older Windows tools sometimes write GBK without a UTF-8 flag.
    name = entry.filename
    if not entry.flag_bits & 0x800 and not name.isascii() and name in (
        entry.orig_filename, entry.orig_filename.replace("\\", "/"),
    ):
        raw = entry.orig_filename.encode("cp437")
        for encoding in ("utf-8", "gbk"):
            try:
                name = raw.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
    return name.replace("\\", "/")


def checked_entry_name(entry: ZipInfo) -> str:
    if entry.flag_bits & 1:
        raise ServiceError(400, "请上传未加密的 ZIP 压缩包")
    if stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG, stat.S_IFDIR):
        raise ServiceError(400, "ZIP 中不能包含链接或特殊文件")

    name = _entry_name(entry)
    parts = [part for part in name.removesuffix("/").split("/") if part != "."]
    if "\x00" in entry.orig_filename or len(parts) > 32 or any(
        part in ("", "..") or len(part.encode("utf-8")) > 255
        or part.endswith((" ", ".")) or _DEVICE_NAME.match(part)
        or re.search(r'[\x00-\x1f<>:"|?*]', part) or is_staging_directory(part)
        for part in parts
    ):
        raise ServiceError(400, "ZIP 中含有不安全或不受支持的路径")
    return name


def _entry_path(entry: ZipInfo, include_json: bool) -> Path | None:
    name = checked_entry_name(entry)
    parts = [part for part in name.removesuffix("/").split("/") if part != "."]
    if not parts or name.endswith("/") or "__MACOSX" in parts or parts[-1].startswith("._"):
        return None
    relative = Path(*parts)
    suffix = relative.suffix.lower()
    if suffix not in IMAGE_EXTENSIONS and not (include_json and suffix == ".json"):
        return None
    if entry.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
        raise ServiceError(400, "请使用存储或 Deflate 方式创建 ZIP 压缩包")
    return relative


def caption_entries(archive: ZipFile, *, include_json: bool = False) -> list[CaptionEntry]:
    if len(archive.infolist()) > MAX_ENTRIES:
        raise ServiceError(413, "ZIP 中的文件和目录总数不能超过 20000")
    entries = []
    seen = set()
    total = 0
    for entry in archive.infolist():
        relative = _entry_path(entry, include_json)
        if relative is None:
            continue
        key = archive_key(relative.as_posix())
        if key in seen:
            if relative.suffix.lower() == ".json":
                raise ServiceError(400, f"ZIP 中有重复的标注路径「{relative.as_posix()}」")
            raise ServiceError(400, "ZIP 中有重复或冲突的图片路径")
        seen.add(key)
        if relative.suffix.lower() in IMAGE_EXTENSIONS:
            total += entry.file_size
            if entry.file_size > MAX_IMAGE_BYTES or total > MAX_EXTRACTED_BYTES:
                raise ServiceError(413, "解压后单张图片不能超过 64 MB，图片总大小不能超过 8 GB")
        entries.append(CaptionEntry(entry, relative))
    if not any(path.suffix.lower() in IMAGE_EXTENSIONS for _, path in entries):
        raise ServiceError(400, "ZIP 中未找到 JPG、JPEG、PNG 或 WebP 图片")
    return entries


def extract_image(archive: ZipFile, entry: ZipInfo, target: Path) -> None:
    with archive.open(entry) as source, target.open("xb") as output:
        shutil.copyfileobj(source, output, length=1024 * 1024)
        if output.tell() != entry.file_size:
            raise BadZipFile("Incomplete image")


def _extract_images(archive: ZipFile, staging: Path) -> None:
    for entry, relative in caption_entries(archive):
        target = staging / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        extract_image(archive, entry, target)
        try:
            with Image.open(target, formats=("JPEG", "PNG", "WEBP")) as image:
                image.verify()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
            raise ServiceError(400, f"ZIP 中的图片「{relative.as_posix()}」损坏或格式不受支持") from error


@contextmanager
def stage_caption_archive(
    root: Path, upload_id: str, stream: BinaryIO, prepare: Callable[[ZipFile, Path], T],
) -> Iterator[tuple[Path, T]]:
    """Publish verified originals together and remove them if the owner transaction fails."""
    uploads = root / "caption-uploads"
    target = uploads / upload_id
    try:
        if is_link(uploads) or uploads.resolve() != uploads or (uploads.exists() and not uploads.is_dir()):
            raise ServiceError(409, "标注上传目录不可用，请检查服务器输出目录")
        uploads.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=STAGING_PREFIX, dir=uploads) as directory:
            staging = Path(directory)
            with ZipFile(ZipReader(stream)) as archive:
                result = prepare(archive, staging)
            staging.rename(target)
    except (BadZipFile, EOFError, NotImplementedError, ValueError, zlib.error) as error:
        raise ServiceError(400, "ZIP 压缩包无效或已损坏，请重新打包") from error
    except (FileExistsError, NotADirectoryError, IsADirectoryError) as error:
        raise ServiceError(400, "ZIP 中有重复或冲突的图片路径") from error
    except (OSError, RuntimeError) as error:
        raise ServiceError(500, "无法保存图片，请检查服务器磁盘空间和输出目录权限") from error

    try:
        yield target, result
    except BaseException:
        if not is_link(target) and target.resolve() == target:
            shutil.rmtree(target)
        raise


@contextmanager
def import_caption_archive(root: Path, task_id: str, stream: BinaryIO) -> Iterator[Path]:
    with stage_caption_archive(root, task_id, stream, _extract_images) as (target, _):
        yield target
