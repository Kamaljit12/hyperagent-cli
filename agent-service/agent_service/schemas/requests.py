from typing import Optional
from pydantic import BaseModel, HttpUrl, field_validator
from .state import TechnicalSpec


class AnalyzeRequest(BaseModel):
    """Payload sent by any app to trigger the Architect agent."""
    task_id: str
    repo_url: str
    base_branch: str = "main"
    description: str                    # bug report / feature description
    callback_url: str                   # your app's webhook endpoint
    llm_profile: str = "default"        # which role→model binding to use
    metadata: dict = {}                 # echoed back in every webhook call


class ExecuteRequest(BaseModel):
    """Payload sent by any app to trigger the Coder agent after spec approval."""
    task_id: str
    repo_url: str
    base_branch: str = "main"
    technical_spec: TechnicalSpec       # the approved spec from Architect
    callback_url: str
    llm_profile: str = "default"
    metadata: dict = {}
