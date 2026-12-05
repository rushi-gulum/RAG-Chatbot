"""
Projects: separate groups of documents and conversations
"""
import logging
from datetime import datetime
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from auth.firebase_auth import require_auth
from database import get_db, ProjectService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/projects", tags=["projects"])


class ProjectName(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class ProjectArchive(BaseModel):
    archived: bool


class ProjectResponse(BaseModel):
    project_id: str
    name: str
    created_at: datetime
    is_archived: bool = False
    is_default: bool = False
    document_count: int = 0
    conversation_count: int = 0


def _response(db: Session, project, user_id: str) -> ProjectResponse:
    return ProjectResponse(
        project_id=project.project_id,
        name=project.name,
        created_at=project.created_at,
        is_archived=bool(project.is_archived),
        is_default=bool(project.is_default),
        **ProjectService.counts(db, project.project_id, user_id),
    )


def _own_project(db: Session, project_id: str, user_id: str):
    """One of the user's projects; the home for conversations outside projects is not one."""
    project = ProjectService.get_project(db, project_id, user_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if project.is_default:
        raise HTTPException(status_code=400, detail="Conversations outside projects can't be renamed, archived or deleted.")
    return project


def _clean_name(name: str) -> str:
    cleaned = " ".join(name.split())
    if not cleaned:
        raise HTTPException(status_code=400, detail="Give the project a name.")
    return cleaned


@router.get("", response_model=List[ProjectResponse])
def list_projects(db: Session = Depends(get_db), current_user: dict = Depends(require_auth)):
    """The user's projects, archived ones included, oldest first. Creates a first project if there is none."""
    user_id = current_user["uid"]
    return [_response(db, project, user_id) for project in ProjectService.list_projects(db, user_id)]


@router.post("", response_model=ProjectResponse)
def create_project(body: ProjectName, db: Session = Depends(get_db), current_user: dict = Depends(require_auth)):
    user_id = current_user["uid"]
    project = ProjectService.create_project(db, user_id, _clean_name(body.name))
    return _response(db, project, user_id)


@router.put("/{project_id}", response_model=ProjectResponse)
def rename_project(
    project_id: str,
    body: ProjectName,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_auth),
):
    user_id = current_user["uid"]
    project = _own_project(db, project_id, user_id)
    return _response(db, ProjectService.rename_project(db, project, _clean_name(body.name)), user_id)


@router.put("/{project_id}/archive", response_model=ProjectResponse)
def archive_project(
    project_id: str,
    body: ProjectArchive,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_auth),
):
    """Archive a project (hide it and its conversations from the sidebar), or restore it."""
    user_id = current_user["uid"]
    project = _own_project(db, project_id, user_id)
    return _response(db, ProjectService.set_archived(db, project, body.archived), user_id)


@router.delete("/{project_id}")
def delete_project(project_id: str, db: Session = Depends(get_db), current_user: dict = Depends(require_auth)):
    """Delete a project with its documents (records, original files and vectors) and conversations."""
    user_id = current_user["uid"]
    project = _own_project(db, project_id, user_id)

    document_ids = ProjectService.delete_project(db, project)

    from routes.rag import vector_store

    vectors_removed = 0
    for document_id in document_ids:
        try:
            if vector_store is not None and vector_store.delete_document(document_id, user_id).get("status") == "success":
                vectors_removed += 1
        except Exception as error:
            logger.error(f"Could not remove the vectors of a deleted project's document: {error}")

    return {
        "message": "Project deleted",
        "project_id": project_id,
        "documents_deleted": len(document_ids),
        "documents_removed_from_search": vectors_removed,
    }
