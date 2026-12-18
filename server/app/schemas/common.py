from typing import Annotated

from pydantic import Field

RecordId = Annotated[int, Field(gt=0, le=2**53 - 1)]
