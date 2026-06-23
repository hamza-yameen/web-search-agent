from typing import Generic, TypeVar, Optional, Any
from pydantic import BaseModel, Field

T = TypeVar("T")


class SuccessResponse(BaseModel, Generic[T]):
    success: bool = Field(True, description="Indicates whether the request was successful")
    message: str = Field(..., description="Response summary message")
    data: T = Field(..., description="Response payload data")


class ErrorDetails(BaseModel):
    code: str = Field(..., description="Error classification code")
    message: str = Field(..., description="Human-readable description of the error")
    details: Optional[Any] = Field(None, description="Detailed error information (e.g., validation failures)")


class ErrorResponse(BaseModel):
    success: bool = Field(False, description="Indicates whether the request was successful")
    error: ErrorDetails = Field(..., description="Error details")
