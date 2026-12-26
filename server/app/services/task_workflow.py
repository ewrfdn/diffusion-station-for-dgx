import builtins
import shutil
import sqlite3
from collections.abc import Iterable, Sequence
from itertools import chain, islice
from pathlib import Path
from stat import S_ISDIR
from threading import Lock
from typing import BinaryIO, Literal
from uuid import UUID, uuid4

from ..llm.prompts.captioning import snapshot_prompt
from ..llm.references import (
    delete_reference_snapshot,
    resolve_reference_file,
    snapshot_references,
)
from ..schemas.captions import (
    CaptionItem,
    CaptionTaskCounts,
    LlmCallRecord,
    ProcessingStatus,
)
from ..schemas.gallery import DuplicateSelection, ImageRecord
from ..schemas.image_cache import ImageSource
from ..schemas.tasks import (
    CaptionParams,
    CaptionParamsInput,
    ExtractionParams,
    Task,
    TaskAction,
)
from ..utils.errors import ServiceError, TaskActionConflict, TaskDeleteConflict
from ..utils.hashing import file_hash
from ..utils.paths import IMAGE_EXTENSIONS, is_link
from . import gallery
from .caption_archive import import_caption_archive
from .caption_items import CaptionItemService
from .directories import STAGING_PREFIX, DirectoryService
from .image_deletion import process_image_deletion
from .llm_providers import LlmProviderService
from .prompt_templates import PromptTemplateService
from .tasks import TaskDataService


class TaskService:
    def __init__(
        self,
        data: TaskDataService,
        directories: DirectoryService,
        *,
        prompts: PromptTemplateService | None = None,
        llm: LlmProviderService | None = None,
        captions: CaptionItemService | None = None,
        references_dir: Path | None = None,
    ):
        self.data = data
        self.directories = directories
        self.prompts = prompts
        self.llm = llm
        self.captions = captions
        self.references_dir = references_dir
        self._delete_lock = Lock()
        self._deleting: set[str] = set()

    def create(self, input_dir: str, output_dir: str, params: ExtractionParams) -> Task:
        source = self.directories.resolve("input", input_dir)
        target = self.directories.resolve("output", output_dir)
        return self.data.create(source, target, params, task_type="video_extract")

    def create_caption(
        self, input_dir: str, params: CaptionParamsInput, *, collection_id: str, source_task_id: str | None = None
    ) -> Task:
        if source_task_id is None:
            source = self.directories.resolve("input", input_dir)
        else:
            source = self.result_dir(source_task_id)
            if source != Path(input_dir):
                raise ServiceError(409, "标注目录与抽帧结果目录不一致，请重新选择任务")
        return self._create_caption(str(uuid4()), source, params, collection_id, source_task_id=source_task_id)

    def create_caption_archive(
        self, stream: BinaryIO, filename: str, params: CaptionParamsInput, *, collection_id: str
    ) -> Task:
        name = filename.replace("\\", "/").rsplit("/", 1)[-1]
        if not name.lower().endswith(".zip") or len(name) > 255 or any(ord(char) < 32 for char in name):
            raise ServiceError(400, "请选择一个 ZIP 压缩包")
        task_id = str(uuid4())
        with import_caption_archive(self.directories.output_roots[0], task_id, stream) as source:
            return self._create_caption(task_id, source, params, collection_id, archive_name=name)

    def _create_caption(
        self, task_id: str, source: Path, params: CaptionParamsInput, collection_id: str, *,
        source_task_id: str | None = None, archive_name: str | None = None,
    ) -> Task:
        if self.prompts is None or self.llm is None or self.references_dir is None:
            raise ServiceError(503, "标注任务服务尚未初始化")
        template = self.prompts.get(params.template_id)
        snapshot = snapshot_prompt(template)
        resolved_model = self.llm.resolve(params.model_id)
        snapshot.references = snapshot_references(self.references_dir, task_id, params.references)
        stored_params = CaptionParams(
            remark=params.remark,
            archive_name=archive_name,
            tags=params.tags,
            template_id=template.id,
            model_id=resolved_model.id,
            concurrency=params.concurrency,
            overwrite=params.overwrite,
            max_output_tokens=params.max_output_tokens,
            references=params.references,
            snapshot=snapshot,
        )
        try:
            return self.data.create(
                source,
                source,
                stored_params,
                task_type="image_caption",
                task_id=task_id,
                collection_id=collection_id,
                source_task_id=source_task_id,
                references_dir=self.references_dir,
            )
        except TaskActionConflict as error:
            delete_reference_snapshot(self.references_dir, task_id)
            raise ServiceError(409, str(error)) from error
        except Exception:
            delete_reference_snapshot(self.references_dir, task_id)
            raise

    def list(self) -> list[Task]:
        return self.data.list()

    def get(self, task_id: str) -> Task:
        task = self.data.get(task_id)
        if task is None:
            raise ServiceError.not_found("任务")
        return task

    def control(
        self,
        task_id: str,
        action: TaskAction,
        concurrency: int | None = None,
        *,
        model_id: int | None = None,
        template_id: int | None = None,
        overwrite: bool = False,
    ) -> Task:
        if model_id is not None:
            if self.get(task_id).task_type != "image_caption" or action not in ("resume", "retry", "relabel"):
                raise ServiceError(409, "仅在继续、重试或重新标注图片任务时可更换模型")
            if self.llm is None:
                raise ServiceError(503, "标注任务服务尚未初始化")
            self.llm.resolve(model_id)
        try:
            task = self.data.control(
                task_id, action, concurrency, model_id=model_id, template_id=template_id, overwrite=overwrite
            )
        except TaskActionConflict as error:
            raise ServiceError(409, str(error)) from error
        if task is None:
            raise ServiceError.not_found("任务")
        return task

    def delete(self, task_id: str) -> None:
        with self._delete_lock:
            if task_id in self._deleting:
                raise ServiceError(409, "该任务正在删除")
            self._deleting.add(task_id)
        try:
            try:
                task = self.data.begin_delete(task_id)
            except TaskDeleteConflict as error:
                raise ServiceError(409, str(error) or "任务正在处理，请在处理结束后删除") from error
            if task is None:
                raise ServiceError.not_found("任务")
            if task.task_type == "video_extract":
                # begin_delete has committed. Even if cleanup fails, this task
                # is no longer a valid source for gallery thumbnails.
                if self.captions is not None:
                    self.captions.frame_sources.forget_owner(task.id)
                self._delete_extraction_output(task)
            elif task.task_type == "image_caption" and self.references_dir is not None:
                delete_reference_snapshot(self.references_dir, task.id)
            self.data.finish_delete(task_id)
        finally:
            with self._delete_lock:
                self._deleting.remove(task_id)

    def _delete_extraction_output(self, task: Task) -> None:
        target = Path(task.output_dir)
        result = target / task.id
        unsafe_path = "任务的输出路径已变化或不安全，无法删除目录"
        try:
            if str(UUID(task.id)) != task.id or (task.result_dir is not None and Path(task.result_dir) != result):
                raise ServiceError(409, unsafe_path)
            try:
                resolved = self.directories.resolve("output", task.output_dir)
            except ServiceError as error:
                if error.status_code == 404:
                    try:
                        target.lstat()
                    except FileNotFoundError:
                        return  # The entire output location was already removed.
                    raise ServiceError(409, unsafe_path) from error
                raise
            if resolved != target:
                raise ServiceError(409, unsafe_path)

            staging_prefix = f"{STAGING_PREFIX}{task.id}-"
            folders = []
            for candidate in (result, *target.glob(f"{staging_prefix}*")):
                try:
                    mode = candidate.lstat().st_mode
                except FileNotFoundError:
                    continue
                if not S_ISDIR(mode) or is_link(candidate) or candidate.resolve(strict=True) != candidate:
                    raise ServiceError(409, unsafe_path)
                folders.append(candidate)
            for folder in folders:
                shutil.rmtree(folder)
        except ValueError as error:
            raise ServiceError(409, unsafe_path) from error
        except (OSError, RuntimeError) as error:
            raise ServiceError(409, "清理任务输出失败，请检查目录权限或文件占用后重试删除") from error

    def result_dir(self, task_id: str) -> Path:
        task = self.get(task_id)
        if task.deletion_pending:
            raise ServiceError(409, "该任务待完成删除，无法查看图片")
        if task.task_type != "video_extract" or task.status != "succeeded" or task.result_dir is None:
            raise ServiceError(409, "任务完成后才能查看图片")

        target = self.directories.resolve("output", task.output_dir)
        result = target / task.id
        try:
            if Path(task.result_dir) == result and result.resolve() == result and result.is_dir():
                return result
        except (OSError, RuntimeError):
            pass
        raise ServiceError(404, "任务的输出目录已无法访问")

    def frame_image_id(self, task_id: str, image_path: str) -> int:
        # Resolve pre-ID gallery links within their original task.
        gallery.resolve_image(self.result_dir(task_id), image_path)
        return self.data.frame_image_id(task_id, image_path)

    @property
    def _frame_generation(self) -> int:
        # Capture before reading task and page state. A concurrent deletion
        # must not let an older page repopulate the cache after invalidation.
        return self.captions.frame_sources.generation if self.captions is not None else 0

    def _warm_frames(self, generation: int, root: Path, items: Iterable[ImageRecord]) -> None:
        if self.captions is None:
            return
        sources = self.captions.frame_sources
        # A deduplication report can contain thousands of frames. Warm the
        # beginning in display order, without displacing it with the tail.
        for item in islice(items, sources.capacity):
            source = ImageSource(
                root / item["path"], item["file_sha256"], root.name, size=item["file_size"], frame_root=root
            )
            sources.remember(item["id"], source, generation)

    def list_images(self, task_id: str, offset: int, limit: int) -> dict:
        generation = self._frame_generation
        root = self.result_dir(task_id)
        page = gallery.list_images(self.data, root, task_id, offset, limit)
        self._warm_frames(generation, root, page["items"])
        return page

    def find_duplicates(self, task_id: str, threshold: int) -> dict:
        generation = self._frame_generation
        root = self.result_dir(task_id)
        report = gallery.find_duplicates(self.data, root, task_id, threshold)
        items = (
            item
            for group in report["groups"]
            for item in chain((group["representative"],), group["duplicates"])
        )
        self._warm_frames(generation, root, items)
        return report

    def _process_image_deletion(
        self, task_id: str, selection: Sequence[str] | DuplicateSelection, token: str | None = None,
    ) -> dict:
        return process_image_deletion(
            self.data, task_id, self.result_dir(task_id), selection, token=token,
            on_deleted=self.captions.frame_sources.forget_paths if self.captions is not None else None,
        )

    def preview_image_deletion(self, task_id: str, paths: Sequence[str]) -> dict:
        return self._process_image_deletion(task_id, paths)

    def delete_images(self, task_id: str, paths: Sequence[str], token: str) -> dict:
        return self._process_image_deletion(task_id, paths, token)

    def process_duplicates(
        self, task_id: str, threshold: int, report_token: str, *, token: str | None = None
    ) -> dict:
        selection = DuplicateSelection(threshold, report_token)
        return self._process_image_deletion(task_id, selection, token)

    def _require_caption_task(self, task_id: str) -> Task:
        task = self.get(task_id)
        if task.deletion_pending:
            raise ServiceError(409, "该任务待完成删除")
        if task.task_type != "image_caption":
            raise ServiceError(400, "该任务不是图片标注任务")
        return task

    def _caption_scope(self, scope_id: str) -> CaptionItemService:
        if self.captions is None:
            raise ServiceError(503, "标注任务服务尚未初始化")
        self.captions.check_scope(scope_id)
        return self.captions

    def list_caption_items(
        self,
        task_id: str,
        *,
        status: ProcessingStatus | None = None,
        deleted: Literal["active", "deleted", "all"] = "active",
        query: str | None = None,
        min_caption_chars: int | None = None,
        max_caption_chars: int | None = None,
        min_total_score: int | None = None,
        max_total_score: int | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[builtins.list[CaptionItem], int, CaptionTaskCounts]:
        if (
            min_caption_chars is not None
            and max_caption_chars is not None
            and min_caption_chars > max_caption_chars
        ):
            raise ServiceError(422, "标注文本的最少字符数不能大于最多字符数")
        if min_total_score is not None and max_total_score is not None and min_total_score > max_total_score:
            raise ServiceError(422, "最低分不能高于最高分")
        generation = self.captions.caption_sources.generation if self.captions is not None else 0
        caption_items = self._caption_scope(task_id)
        items, total = caption_items.list_items(
            task_id,
            status=status,
            deleted=deleted,
            query=query,
            min_caption_chars=min_caption_chars,
            max_caption_chars=max_caption_chars,
            min_total_score=min_total_score,
            max_total_score=max_total_score,
            offset=offset,
            limit=limit,
        )
        sources = caption_items.caption_sources
        for item in islice(items, sources.capacity):
            source = ImageSource(Path(item.path), item.file_sha256, item.collection_id)
            sources.remember(item.id, source, generation)
        counts = caption_items.count_items(task_id)
        return items, total, counts

    def get_caption_item_detail(self, task_id: str, item_id: int) -> CaptionItem:
        item = self._caption_scope(task_id).get_item(task_id, item_id)
        if item is None:
            raise ServiceError.not_found("标注项")
        return item

    def edit_caption_item(
        self,
        task_id: str,
        item_id: int,
        caption: str | None,
        expected_caption: str | None,
        *,
        expected_revision=None,
        tags=None,
        attribute=None,
    ) -> CaptionItem:
        if caption and not caption.strip():
            raise ServiceError(422, "请填写标注或使用空字符串清除")
        try:
            return self._caption_scope(task_id).edit_caption(
                task_id,
                item_id,
                caption,
                expected_caption,
                expected_revision=expected_revision,
                tags=tags,
                attribute=attribute,
            )
        except sqlite3.Error as error:
            raise ServiceError(500, "标注保存失败，请重试") from error

    def soft_delete_caption_item(self, task_id: str, item_id: int) -> CaptionItem:
        updated = self._caption_scope(task_id).soft_delete_item(task_id, item_id)
        if updated is None:
            raise ServiceError.not_found("标注项")
        return updated

    def restore_caption_item(self, task_id: str, item_id: int) -> CaptionItem:
        updated = self._caption_scope(task_id).restore_item(task_id, item_id)
        if updated is None:
            raise ServiceError.not_found("标注项")
        return updated

    def batch_soft_delete_caption_items(
        self, task_id: str, item_ids: Sequence[int]
    ) -> tuple[int, CaptionTaskCounts]:
        captions = self._caption_scope(task_id)
        return captions.soft_delete_items(task_id, item_ids), captions.count_items(task_id)

    def batch_restore_caption_items(self, task_id: str, item_ids: Sequence[int]) -> tuple[int, CaptionTaskCounts]:
        captions = self._caption_scope(task_id)
        return captions.restore_items(task_id, item_ids), captions.count_items(task_id)

    def resolve_caption_item_image(self, task_id: str, item_id: int) -> Path:
        item = self.get_caption_item_detail(task_id, item_id)
        image = Path(item.path)
        try:
            if (
                not image.is_absolute()
                or not image.is_file()
                or is_link(image)
                or image.resolve(strict=True) != image
                or image.suffix.lower() not in IMAGE_EXTENSIONS
                or file_hash(image) != item.file_sha256
            ):
                raise ServiceError(404, "图片不存在或内容已变更")
            return image
        except (OSError, RuntimeError):
            raise ServiceError(404, "图片不存在或不可访问") from None

    def resolve_reference(self, task_id: str, index: int) -> tuple[Path, str]:
        task = self._require_caption_task(task_id)
        if self.references_dir is None or not isinstance(task.params, CaptionParams):
            raise ServiceError(404, "参考图不可用")
        return resolve_reference_file(self.references_dir, task.id, index, task.params)

    def list_llm_calls(
        self,
        task_id: str,
        *,
        item_id: int | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[builtins.list[LlmCallRecord], int]:
        task = self.get(task_id)
        if task.deletion_pending:
            raise ServiceError(409, "该任务待完成删除")
        if task.task_type not in ("image_caption", "model_review"):
            raise ServiceError(400, "该任务没有模型调用记录")
        if self.captions is None:
            raise ServiceError(503, "标注任务服务尚未初始化")
        return self.captions.list_calls(task_id, item_id=item_id, offset=offset, limit=limit)
