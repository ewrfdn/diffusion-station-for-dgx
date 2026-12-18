from typing import Annotated

from fastapi import APIRouter, Depends, Request

from ..llm.client import test_image_request
from ..schemas.common import RecordId
from ..schemas.llm import PROTOCOL_DEFAULTS, Provider, ProviderInput
from ..services.llm_providers import LlmProviderService
from .dependencies import CredentialRoute, require_auth

router = APIRouter(prefix="/llm", tags=["llm"], dependencies=[Depends(require_auth)], route_class=CredentialRoute)


def get_llm(request: Request) -> LlmProviderService:
    return request.app.state.llm


Llm = Annotated[LlmProviderService, Depends(get_llm)]


@router.get("/protocols")
def protocols():
    return {protocol: {"base_url": base_url, "endpoint": endpoint}
            for protocol, (base_url, endpoint) in PROTOCOL_DEFAULTS.items()}


@router.get("/providers")
def list_providers(service: Llm) -> list[Provider]:
    return service.list()


@router.get("/providers/{provider_id}")
def get_provider(provider_id: RecordId, service: Llm) -> Provider:
    return service.get(provider_id)


@router.post("/providers", status_code=201)
def create_provider(body: ProviderInput, service: Llm) -> Provider:
    return service.save(body)


@router.put("/providers/{provider_id}")
def update_provider(provider_id: RecordId, body: ProviderInput, service: Llm) -> Provider:
    return service.save(body, provider_id)


@router.delete("/providers/{provider_id}")
def delete_provider(provider_id: RecordId, service: Llm) -> dict[str, bool]:
    service.delete(provider_id)
    return {"deleted": True}


@router.post("/models/{model_id}/test")
def test_model(model_id: RecordId, service: Llm) -> dict[str, bool]:
    test_image_request(service.resolve(model_id))
    return {"ok": True}
