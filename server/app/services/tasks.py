import builtins
import shutil
import sqlite3
from collections.abc import Iterable, Sequence
from itertools import chain, islice
from pathlib import Path
from stat import S_ISDIR
from threading import Lock
from typing import Literal
from uuid import UUID, uuid4

from ..models.caption_schema import file_hash
from ..models.captions import (
    CaptionItem,
    CaptionRepository,
    CaptionTaskCounts,
    LlmCallRecord,
    ProcessingStatus,
    ThumbnailSource,
    ThumbnailSources,
)
from ..models.llm import LlmRepository
from ..models.prompts import PromptTemplateRepository
from ..models.tasks import (
    CaptionParams,
    CaptionParamsInput,
    CaptionSnapshot,
    ExtractionParams,
    Task,
    TaskAction,
    TaskActionConflict,
    TaskDeleteConflict,
    TaskRepository,
)
from . import gallery
from .captioning import IMAGE_EXTENSIONS
from .directories import STAGING_PREFIX, DirectoryService
from .errors import ServiceError
from .image_deletion import DuplicateSelection, process_image_deletion
from .references import (
    delete_reference_snapshot,
    resolve_reference_file,
    snapshot_references,
)
from .result_files import is_link


class TaskService:
    def __init__(
        self,
        repository: TaskRepository,
        directories: DirectoryService,
        *,
        prompts: PromptTemplateRepository | None = None,
        llm: LlmRepository | None = None,
        captions: CaptionRepository | None = None,
        references_dir: Path | None = None,
    ):
        self.repository = repository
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
        return self.repository.create(source, target, params, task_type="video_extract")

    def create_caption(
        self, input_dir: str, params: CaptionParamsInput, *, collection_id: str, source_task_id: str | None = None
    ) -> Task:
        if self.prompts is None or self.llm is None or self.references_dir is None:
            raise ServiceError(503, "标注任务服务尚未初始化")
        if source_task_id is None:
            source = self.directories.resolve("input", input_dir)
        else:
            source = self.result_dir(source_task_id)
            if source != Path(input_dir):
                raise ServiceError(409, "标注目录与抽帧结果目录不一致，请重新选择任务")
        template = self.prompts.get(params.template_id)
        resolved_model = self.llm.resolve(params.model_id)

        task_id = str(uuid4())
        ref_snapshots = snapshot_references(self.references_dir, task_id, params.references)
        stored_params = CaptionParams(
            remark=params.remark,
            tags=params.tags,
            template_id=template.id,
            model_id=resolved_model.id,
            concurrency=params.concurrency,
            overwrite=params.overwrite,
            max_output_tokens=params.max_output_tokens,
            references=params.references,
            snapshot=CaptionSnapshot(
                template_name=template.name,
                prompt_role=template.role,
                system_prompt=template.content,
                references=ref_snapshots,
            ),
        )
        try:
            return self.repository.create(
                source,
                source,
                stored_params,
                task_type="image_caption",
                task_id=task_id,
                collection_id=collection_id,
                source_task_id=source_task_id,
            )
        except TaskActionConflict as error:
            delete_reference_snapshot(self.references_dir, task_id)
            raise ServiceError(409, str(error)) from error
        except Exception:
            delete_reference_snapshot(self.references_dir, task_id)
            raise

    def list(self) -> list[Task]:
        return self.repository.list()

    def get(self, task_id: str) -> Task:
        task = self.repository.get(task_id)
        if task is None:
            raise ServiceError(404, "任务不存在")
        return task

    def control(
        self,
        task_id: str,
        action: TaskAction,
        concurrency: int | None = None,
        *,
        model_id: int | None = None,
        overwrite: bool = False,
    ) -> Task:
        if model_id is not None:
            if self.get(task_id).task_type != "image_caption" or action not in ("resume", "retry"):
                raise ServiceError(409, "仅继续或重试图片标注任务时可更换模型")
            if self.llm is None:
                raise ServiceError(503, "标注任务服务尚未初始化")
            self.llm.resolve(model_id)
        try:
            task = self.repository.control(task_id, action, concurrency, model_id=model_id, overwrite=overwrite)
        except TaskActionConflict as error:
            raise ServiceError(409, str(error)) from error
        if task is None:
            raise ServiceError(404, "任务不存在")
        return task

    def delete(self, task_id: str) -> None:
        with self._delete_lock:
            if task_id in self._deleting:
                raise ServiceError(409, "该任务正在删除")
            self._deleting.add(task_id)
        try:
            try:
                task = self.repository.begin_delete(task_id)
            except TaskDeleteConflict as error:
                raise ServiceError(409, str(error) or "任务正在处理，请在处理结束后删除") from error
            if task is None:
                raise ServiceError(404, "任务不存在")
            if task.task_type == "video_extract":
                # begin_delete has committed. Even if cleanup fails, this task
                # is no longer a valid source for gallery thumbnails.
                if self.captions is not None:
                    self.captions.invalidate_thumbnails()
                self._delete_extraction_output(task)
            elif task.task_type == "image_caption" and self.references_dir is not None:
                delete_reference_snapshot(self.references_dir, task.id)
            self.repository.finish_delete(task_id)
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

    @property
    def _thumbnail_sources(self) -> ThumbnailSources | None:
        return self.captions.thumbnail_sources if self.captions is not None else None

    @staticmethod
    def _warm_frames(sources: ThumbnailSources | None, root: Path, items: Iterable[gallery.ImageRecord]) -> None:
        if sources is None:
            return
        # A deduplication report can contain thousands of frames. Warm the
        # beginning in display order, without displacing it with the tail.
        for item in islice(items, sources.capacity):
            digest = item["file_sha256"]
            if digest:
                sources.remember(digest, ThumbnailSource(root / item["path"], frame_root=root))

    def list_images(self, task_id: str, offset: int, limit: int) -> dict:
        sources = self._thumbnail_sources
        root = self.result_dir(task_id)
        page = gallery.list_images(self.repository, root, task_id, offset, limit)
        self._warm_frames(sources, root, page["items"])
        return page

    def find_duplicates(self, task_id: str, threshold: int) -> dict:
        sources = self._thumbnail_sources
        root = self.result_dir(task_id)
        report = gallery.find_duplicates(self.repository, root, task_id, threshold)
        items = (
            item
            for group in report["groups"]
            for item in chain((group["representative"],), group["duplicates"])
        )
        self._warm_frames(sources, root, items)
        return report

    def _process_image_deletion(
        self, task_id: str, selection: Sequence[str] | DuplicateSelection, token: str | None = None,
    ) -> dict:
        result = process_image_deletion(self.repository, task_id, self.result_dir(task_id), selection, token=token)
        if token is not None and self.captions is not None:
            self.captions.invalidate_thumbnails()
        return result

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

    def _caption_scope(self, scope_id: str) -> CaptionRepository:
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
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[builtins.list[CaptionItem], int, CaptionTaskCounts]:
        if (
            min_caption_chars is not None
            and max_caption_chars is not None
            and min_caption_chars > max_caption_chars
        ):
            raise ServiceError(422, "标注文本的最少字符数不能大于最多字符数")
        sources = self._thumbnail_sources
        repo = self._caption_scope(task_id)
        items, total = repo.list_items(
            task_id,
            status=status,
            deleted=deleted,
            query=query,
            min_caption_chars=min_caption_chars,
            max_caption_chars=max_caption_chars,
            offset=offset,
            limit=limit,
        )
        if sources is not None:
            for item in items:
                sources.remember(item.file_sha256, ThumbnailSource(Path(item.path)))
        counts = self.captions.count_items(task_id)
        return items, total, counts

    def get_caption_item_detail(self, task_id: str, item_id: int) -> CaptionItem:
        item = self._caption_scope(task_id).get_item(task_id, item_id)
        if item is None:
            raise ServiceError(404, "标注项不存在")
        return item

    def edit_caption_item(
        self,
        task_id: str,
        item_id: int,
        caption: str,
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
            raise ServiceError(404, "标注项不存在")
        return updated

    def restore_caption_item(self, task_id: str, item_id: int) -> CaptionItem:
        updated = self._caption_scope(task_id).restore_item(task_id, item_id)
        if updated is None:
            raise ServiceError(404, "标注项不存在")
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
        self._require_caption_task(task_id)
        if self.captions is None:
            raise ServiceError(503, "标注任务服务尚未初始化")
        return self.captions.list_calls(task_id, item_id=item_id, offset=offset, limit=limit)
