import builtins
import json
import os
import shutil
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from stat import S_ISDIR
from threading import Lock
from typing import Any, Literal
from uuid import UUID, uuid4

from ..models.captions import (
    CaptionEditConflict,
    CaptionItem,
    CaptionItemStatus,
    CaptionRepository,
    CaptionTaskCounts,
    LlmCallRecord,
)
from ..models.llm import LlmRepository
from ..models.prompts import PromptTemplateRepository
from ..models.tasks import (
    CaptionParams,
    CaptionParamsInput,
    CaptionSnapshot,
    ExtractionParams,
    Task,
    TaskDeleteConflict,
    TaskRepository,
    TaskRetryConflict,
)
from .captioning import IMAGE_EXTENSIONS, _write_caption_sidecar
from .directories import STAGING_PREFIX, DirectoryService
from .errors import ServiceError
from .image_deletion import DuplicateSelection, process_image_deletion
from .references import delete_reference_snapshot, resolve_reference_file, snapshot_references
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

    def create_caption(self, input_dir: str, params: CaptionParamsInput) -> Task:
        if self.prompts is None or self.llm is None or self.references_dir is None:
            raise ServiceError(503, "标注任务服务尚未初始化")
        source = self.directories.resolve("input", input_dir)
        template = self.prompts.get(params.template_id)
        resolved_model = self.llm.resolve(params.model_id)

        task_id = str(uuid4())
        ref_snapshots = snapshot_references(self.references_dir, task_id, params.references)
        stored_params = CaptionParams(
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
                source, source, stored_params, task_type="image_caption", task_id=task_id
            )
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

    def retry(self, task_id: str) -> Task:
        try:
            task = self.repository.retry(task_id)
        except TaskRetryConflict as error:
            raise ServiceError(409, "只有失败且未等待删除的任务可以重试") from error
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
                raise ServiceError(409, "任务正在处理，请在处理结束后删除") from error
            if task is None:
                raise ServiceError(404, "任务不存在")
            if task.task_type == "video_extract":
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

    def preview_image_deletion(self, task_id: str, paths: Sequence[str]) -> dict:
        return process_image_deletion(self.repository, task_id, self.result_dir(task_id), paths)

    def delete_images(self, task_id: str, paths: Sequence[str], token: str) -> dict:
        return process_image_deletion(self.repository, task_id, self.result_dir(task_id), paths, token=token)

    def process_duplicates(
        self, task_id: str, threshold: int, report_token: str, *, token: str | None = None
    ) -> dict:
        selection = DuplicateSelection(threshold, report_token)
        return process_image_deletion(self.repository, task_id, self.result_dir(task_id), selection, token=token)

    def _require_caption_task(self, task_id: str) -> Task:
        task = self.get(task_id)
        if task.deletion_pending:
            raise ServiceError(409, "该任务待完成删除")
        if task.task_type != "image_caption":
            raise ServiceError(400, "该任务不是图片标注任务")
        return task

    def list_caption_items(
        self,
        task_id: str,
        *,
        status: CaptionItemStatus | None = None,
        deleted: Literal["active", "deleted", "all"] = "active",
        query: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[builtins.list[CaptionItem], int, CaptionTaskCounts]:
        self._require_caption_task(task_id)
        if self.captions is None:
            raise ServiceError(503, "标注任务服务尚未初始化")
        items, total = self.captions.list_items(
            task_id,
            status=status,
            deleted=deleted,
            query=query,
            offset=offset,
            limit=limit,
        )
        counts = self.captions.count_items(task_id)
        return items, total, counts

    def get_caption_item_detail(
        self, task_id: str, item_id: int
    ) -> tuple[CaptionItem, bool, dict[str, Any] | None, str | None]:
        task = self._require_caption_task(task_id)
        if self.captions is None:
            raise ServiceError(503, "标注任务服务尚未初始化")
        item = self.captions.get_item(task_id, item_id)
        if item is None:
            raise ServiceError(404, "标注项不存在")

        sidecar_exists = False
        sidecar_json: dict[str, Any] | None = None
        sidecar_error: str | None = None
        root = Path(task.input_dir)
        sidecar = Path(item.sidecar_path)
        try:
            resolved_root = root.resolve(strict=True)
            if os.path.lexists(sidecar):
                if is_link(sidecar):
                    sidecar_error = "同名 json 是符号链接，已拒绝读取"
                else:
                    resolved_sidecar = sidecar.resolve(strict=True)
                    if not resolved_sidecar.is_relative_to(resolved_root) or not resolved_sidecar.is_file():
                        sidecar_error = "同名 json 路径不在任务目录内"
                    else:
                        sidecar_exists = True
                        parsed = json.loads(resolved_sidecar.read_text(encoding="utf-8"))
                        if isinstance(parsed, dict):
                            sidecar_json = parsed
                            if parsed.get("caption") is not None and not isinstance(parsed["caption"], str):
                                sidecar_error = "同名 JSON 的 caption 字段必须是字符串"
                        else:
                            sidecar_error = "同名 json 根节点不是对象"
        except (OSError, RuntimeError, ValueError) as exc:
            sidecar_error = f"读取同名 json 失败：{exc}"

        return item, sidecar_exists, sidecar_json, sidecar_error

    def edit_caption_item(
        self, task_id: str, item_id: int, caption: str, expected_caption: str | None
    ) -> tuple[CaptionItem, dict[str, Any]]:
        task = self._require_caption_task(task_id)
        if self.captions is None:
            raise ServiceError(503, "标注任务服务尚未初始化")
        if not caption.strip():
            raise ServiceError(422, "标注内容不能为空")

        saved = None
        try:
            # SQLite serializes competing edits and task state transitions while
            # the original text is compared against the file, never the DB cache.
            with self.captions.edit_caption(task_id, item_id, caption) as item:
                if item is None:
                    raise ServiceError(404, "标注项不存在")
                root = Path(task.input_dir)
                image = Path(item.path)
                sidecar = Path(item.sidecar_path)
                if (
                    root.resolve(strict=True) != root
                    or not image.is_relative_to(root)
                    or image != root / item.rel_path
                    or image.suffix.lower() not in IMAGE_EXTENSIONS
                    or is_link(image)
                    or image.resolve(strict=True) != image
                    or not image.is_file()
                    or sidecar != image.with_suffix(".json")
                    or is_link(sidecar)
                    or (sidecar.exists() and sidecar.stat().st_nlink > 1)
                ):
                    raise ServiceError(409, "图片或同名 JSON 路径不安全，无法编辑")
                saved = _write_caption_sidecar(sidecar, caption, expected_caption=expected_caption)
            return item, saved.data
        except (CaptionEditConflict, ValueError) as error:
            raise ServiceError(409, str(error)) from error
        except (OSError, RuntimeError) as error:
            raise ServiceError(409, "无法写入同名 JSON，请检查文件和目录权限") from error
        except sqlite3.Error as error:
            # Commit can fail after the rename. Restore the exact bytes (or absence)
            # only if nobody else has since changed the new sidecar.
            if saved is not None:
                try:
                    saved.restore()
                except (OSError, RuntimeError, ValueError) as restore_error:
                    raise ServiceError(500, "数据库保存失败，无法恢复标注文件，请检查同名 JSON") from restore_error
            raise ServiceError(500, "标注保存失败，请重试") from error

    def _require_mutable_caption_task(self, task_id: str) -> Task:
        task = self._require_caption_task(task_id)
        if task.status == "running":
            raise ServiceError(409, "标注任务正在处理中，请等待结束后再删除或恢复标注文件")
        if self.captions is None:
            raise ServiceError(503, "标注任务服务尚未初始化")
        return task

    def _sync_caption_task_summary(self, task: Task) -> None:
        if self.captions is None:
            return
        existing_error = task.summary.get("error") if isinstance(task.summary, dict) else None
        summary = self.captions.summarize_task(
            task.id, error=existing_error if isinstance(existing_error, str) else None
        )
        self.repository.refresh_summary(task.id, summary)

    def soft_delete_caption_item(self, task_id: str, item_id: int) -> CaptionItem:
        task = self._require_mutable_caption_task(task_id)
        assert self.captions is not None
        updated = self.captions.soft_delete_item(task_id, item_id)
        if updated is None:
            raise ServiceError(404, "标注项不存在")
        self._sync_caption_task_summary(task)
        return updated

    def restore_caption_item(self, task_id: str, item_id: int) -> CaptionItem:
        task = self._require_mutable_caption_task(task_id)
        assert self.captions is not None
        updated = self.captions.restore_item(task_id, item_id)
        if updated is None:
            raise ServiceError(404, "标注项不存在")
        self._sync_caption_task_summary(task)
        return updated

    def batch_soft_delete_caption_items(
        self, task_id: str, item_ids: Sequence[int]
    ) -> tuple[int, CaptionTaskCounts]:
        task = self._require_mutable_caption_task(task_id)
        assert self.captions is not None
        affected = self.captions.soft_delete_items(task_id, item_ids)
        self._sync_caption_task_summary(task)
        return affected, self.captions.count_items(task_id)

    def batch_restore_caption_items(
        self, task_id: str, item_ids: Sequence[int]
    ) -> tuple[int, CaptionTaskCounts]:
        task = self._require_mutable_caption_task(task_id)
        assert self.captions is not None
        affected = self.captions.restore_items(task_id, item_ids)
        self._sync_caption_task_summary(task)
        return affected, self.captions.count_items(task_id)

    def resolve_caption_item_image(self, task_id: str, item_id: int) -> Path:
        task = self._require_caption_task(task_id)
        if self.captions is None:
            raise ServiceError(503, "标注任务服务尚未初始化")
        item = self.captions.get_item(task_id, item_id)
        if item is None:
            raise ServiceError(404, "标注项不存在")
        root = Path(task.input_dir)
        image = Path(item.path)
        try:
            if is_link(image):
                raise ServiceError(404, "图片不可访问")
            resolved_root = root.resolve(strict=True)
            resolved_image = image.resolve(strict=True)
            if not resolved_image.is_relative_to(resolved_root) or not resolved_image.is_file():
                raise ServiceError(404, "图片不存在或不可访问")
        except ServiceError:
            raise
        except (OSError, RuntimeError):
            raise ServiceError(404, "图片不存在或不可访问") from None
        return resolved_image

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
