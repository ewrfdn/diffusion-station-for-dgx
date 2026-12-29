from contextlib import asynccontextmanager

from fastapi import HTTPException, Request
from pydantic import BaseModel, ValidationError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect


@asynccontextmanager
async def limited_form(request: Request, *, max_bytes: int, max_files: int, max_fields: int,
                       invalid: str, too_large: str):
    # Parse after authentication. Limit the stream as well as the file, including chunked requests.
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "multipart/form-data":
        raise HTTPException(415, invalid)
    max_request = max_bytes + 1024**2
    length = request.headers.get("content-length", "")
    if length.isdecimal() and int(length) > max_request:
        raise HTTPException(413, too_large)

    async def limited_body():
        received = 0
        async for chunk in request.stream():
            received += len(chunk)
            if received > max_request:
                raise HTTPException(413, too_large)
            yield chunk

    try:
        form = await MultiPartParser(
            request.headers, limited_body(), max_files=max_files, max_fields=max_fields,
        ).parse()
    except ClientDisconnect as error:
        raise HTTPException(400, "上传已中断") from error
    except (MultiPartException, ValueError) as error:
        raise HTTPException(400, invalid) from error
    except OSError as error:
        raise HTTPException(500, "无法暂存文件，请检查服务器临时目录和磁盘空间") from error

    try:
        if len(form.multi_items()) != len(form):
            raise HTTPException(400, invalid)
        yield form
    finally:
        await form.close()


@asynccontextmanager
async def archive_form(request: Request, model: type[BaseModel], max_bytes: int, *, field: str = "archive"):
    too_large = f"ZIP 压缩包不能超过 {max_bytes // 1024**3} GiB"
    async with limited_form(request, max_bytes=max_bytes, max_files=1, max_fields=len(model.model_fields),
                            invalid="请上传一个 ZIP 压缩包并填写导入参数", too_large=too_large) as form:
        archive = form.get(field)
        if not isinstance(archive, UploadFile) or not archive.size:
            raise HTTPException(422, "请选择一个非空的 ZIP 压缩包")
        if archive.size > max_bytes:
            raise HTTPException(413, too_large)
        try:
            body = model.model_validate({k: v for k, v in form.items() if k != field})
        except ValidationError as error:
            raise HTTPException(422, error.errors(include_input=False, include_context=False)) from error
        yield archive, body
