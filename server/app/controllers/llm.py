from typing import Annotated

from fastapi import APIRouter, Depends, Path, Request

from ..models.llm import PROTOCOL_DEFAULTS, LlmRepository, Provider, ProviderInput
from ..services.llm import test_image_request
from .dependencies import CredentialRoute, require_auth


router = APIRouter(prefix="/llm", tags=["llm"], dependencies=[Depends(require_auth)], route_class=CredentialRoute)


def get_llm(request: Request) -> LlmRepository:
    return request.app.state.llm


Llm = Annotated[LlmRepository, Depends(get_llm)]
RecordId = Annotated[int, Path(gt=0, le=2**53 - 1)]


@router.get("/protocols")
def protocols():
    return {protocol: {"base_url": base_url, "endpoint": endpoint}
            for protocol, (base_url, endpoint) in PROTOCOL_DEFAULTS.items()}


@router.get("/providers")
def list_providers(repository: Llm) -> list[Provider]:
    return repository.list()


@router.get("/providers/{provider_id}")
def get_provider(provider_id: RecordId, repository: Llm) -> Provider:
    return repository.get(provider_id)


@router.post("/providers", status_code=201)
def create_provider(body: ProviderInput, repository: Llm) -> Provider:
    return repository.save(body)


@router.put("/providers/{provider_id}")
def update_provider(provider_id: RecordId, body: ProviderInput, repository: Llm) -> Provider:
    return repository.save(body, provider_id)


@router.delete("/providers/{provider_id}")
def delete_provider(provider_id: RecordId, repository: Llm) -> dict[str, bool]:
    repository.delete(provider_id)
    return {"deleted": True}


@router.post("/models/{model_id}/test")
def test_model(model_id: RecordId, repository: Llm) -> dict[str, bool]:
    test_image_request(repository.resolve(model_id))
    return {"ok": True}
