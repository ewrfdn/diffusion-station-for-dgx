"""Original images for signed MCP links only. Normal workbench routes require login."""

import logging
from asyncio import to_thread

from fastapi import APIRouter, Request, Response

from ..services.mcp_image_links import IMAGE_PATH, McpImageLinks
from .images import image_response

router = APIRouter(include_in_schema=False)
HEADERS = {
    "Cache-Control": "private, no-store",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}


def redact_image_query(record: logging.LogRecord) -> bool:
    # Uvicorn access records contain (client, method, path + query, HTTP version, status).
    args = record.args
    if isinstance(args, tuple) and len(args) == 5 and isinstance(args[2], str):
        path, _, _ = args[2].partition("?")
        if path.startswith(IMAGE_PATH + "/"):
            record.args = (*args[:2], path, *args[3:])
    return True


@router.get(IMAGE_PATH + "/{item_id}", response_class=Response)
async def get_mcp_image(request: Request, item_id: str) -> Response:
    state = request.app.state
    links: McpImageLinks = state.mcp_image_links
    kind = await to_thread(links.authorize, item_id, request.query_params.multi_items())
    if kind is not None:
        image = await state.images.get(kind, item_id, "original")
        if image is not None:
            version = image.digest if kind == "caption" else image.generated_image_id
            if version == request.query_params["g"]:
                response = image_response(request, image)
                response.headers.update(HEADERS)
                return response
    return Response(status_code=404, headers=HEADERS)
