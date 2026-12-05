"""
Database services for document and chat management
"""
from sqlalchemy.orm import Session
from .models import ProcessedDocument, ChatSession, ChatMessage, DocumentChunk, DocumentFile, Project
from typing import List, Optional
import hashlib
import json
from datetime import datetime

class DocumentService:
    """Service for managing processed documents"""
    
    @staticmethod
    def calculate_file_hash(file_content: bytes) -> str:
        """Calculate SHA256 hash of file content"""
        return hashlib.sha256(file_content).hexdigest()
    
    @staticmethod
    def is_document_processed(
        db: Session,
        filename: str,
        file_hash: str,
        user_id: str,
    ) -> bool:
        """Check whether this user has already processed this exact file."""
        document = db.query(ProcessedDocument).filter(
            ProcessedDocument.user_id == user_id,
            ProcessedDocument.filename == filename,
            ProcessedDocument.file_hash == file_hash,
            ProcessedDocument.status == "processed"
        ).first()
        return document is not None
    
    @staticmethod
    def mark_document_processed(
        db: Session, 
        filename: str, 
        file_hash: str, 
        file_size: int, 
        chunk_count: int = 0,
        document_id: str = None,
        user_id: str = None
    ) -> ProcessedDocument:
        """Mark document as processed"""
        document = ProcessedDocument(
            user_id=user_id,
            document_id=document_id,
            filename=filename,
            file_hash=file_hash,
            file_size=file_size,
            chunk_count=chunk_count,
            status="processed"
        )
        db.add(document)
        db.commit()
        db.refresh(document)
        return document
    
    @staticmethod
    def get_processed_documents(db: Session, user_id: str = None, project_id: str = None) -> List[ProcessedDocument]:
        """Get all processed documents, optionally filtered by user and project"""
        query = db.query(ProcessedDocument).filter(
            ProcessedDocument.status == "processed"
        )
        
        if user_id:
            query = query.filter(ProcessedDocument.user_id == user_id)
        if project_id:
            query = query.filter(ProcessedDocument.project_id == project_id)
        
        return query.all()

    @staticmethod
    def assign_project(db: Session, document_id: str, user_id: str, project_id: str) -> None:
        """File a processed document under a project."""
        db.query(ProcessedDocument).filter(
            ProcessedDocument.document_id == document_id,
            ProcessedDocument.user_id == user_id,
        ).update({ProcessedDocument.project_id: project_id})
        db.commit()
    
    @staticmethod
    def get_document_by_id(db: Session, document_id: str, user_id: str = None) -> Optional[ProcessedDocument]:
        """Get a specific document by document_id, optionally filtered by user"""
        query = db.query(ProcessedDocument).filter(
            ProcessedDocument.document_id == document_id
        )
        
        if user_id:
            query = query.filter(ProcessedDocument.user_id == user_id)
        
        return query.first()
    
    @staticmethod
    def delete_document(db: Session, document_id: str, user_id: str = None) -> bool:
        """Delete a document from the database"""
        try:
            query = db.query(ProcessedDocument).filter(
                ProcessedDocument.document_id == document_id
            )
            
            if user_id:
                query = query.filter(ProcessedDocument.user_id == user_id)
            
            document = query.first()
            
            if document:
                db.query(DocumentFile).filter(DocumentFile.document_id == document_id).delete()
                db.delete(document)
                db.commit()
                return True
            return False
        except Exception as e:
            db.rollback()
            print(f"Database deletion error: {e}")
            return False
    
    @staticmethod
    def find_processed_document(db: Session, filename: str, file_hash: str, user_id: str, project_id: str = None) -> Optional[ProcessedDocument]:
        """The user's processed copy of this exact file (in this project, when one is given), if there is one."""
        query = db.query(ProcessedDocument).filter(
            ProcessedDocument.user_id == user_id,
            ProcessedDocument.filename == filename,
            ProcessedDocument.file_hash == file_hash,
            ProcessedDocument.status == "processed"
        )
        if project_id:
            query = query.filter(ProcessedDocument.project_id == project_id)
        return query.first()

    @staticmethod
    def save_document_file(
        db: Session,
        document_id: str,
        user_id: str,
        filename: str,
        content_type: str,
        data: bytes,
    ) -> None:
        """Keep the original upload, replacing any earlier copy for this document."""
        existing = db.query(DocumentFile).filter(DocumentFile.document_id == document_id).first()
        if existing:
            existing.data = data
            existing.content_type = content_type
            existing.filename = filename
        else:
            db.add(DocumentFile(
                document_id=document_id,
                user_id=user_id,
                filename=filename,
                content_type=content_type,
                data=data,
            ))
        db.commit()

    @staticmethod
    def has_document_file(db: Session, document_id: str) -> bool:
        return db.query(DocumentFile.id).filter(DocumentFile.document_id == document_id).first() is not None

    @staticmethod
    def get_document_file(db: Session, document_id: str, user_id: str) -> Optional[DocumentFile]:
        """The original file of one of this user's documents."""
        return db.query(DocumentFile).filter(
            DocumentFile.document_id == document_id,
            DocumentFile.user_id == user_id,
        ).first()

    @staticmethod
    def mark_document_failed(db: Session, filename: str, file_hash: str, file_size: int, document_id: str = None, user_id: str = None):
        """Mark document processing as failed"""
        document = ProcessedDocument(
            user_id=user_id,
            document_id=document_id,
            filename=filename,
            file_hash=file_hash,
            file_size=file_size,
            status="failed"
        )
        db.add(document)
        db.commit()

class ChatService:
    """Service for managing chat sessions and messages"""
    
    @staticmethod
    def create_chat_session(db: Session, title: str = "New Chat", user_id: str = None, project_id: str = None) -> ChatSession:
        """Create a new chat session"""
        session = ChatSession(title=title, user_id=user_id, project_id=project_id)
        db.add(session)
        db.commit()
        db.refresh(session)
        return session
    
    @staticmethod
    def get_chat_session(db: Session, session_id: str, user_id: str = None) -> Optional[ChatSession]:
        """Get chat session by ID"""
        query = db.query(ChatSession).filter(
            ChatSession.session_id == session_id,
            ChatSession.is_active == True
        )
        
        if user_id:
            query = query.filter(ChatSession.user_id == user_id)
            
        return query.first()
    
    @staticmethod
    def get_all_chat_sessions(db: Session, user_id: str = None, project_id: str = None, archived: bool = False) -> List[ChatSession]:
        """Get active chat sessions, optionally only one project's. Archived ones are
        listed only when asked for."""
        query = db.query(ChatSession).filter(
            ChatSession.is_active == True
        )
        
        if user_id:
            query = query.filter(ChatSession.user_id == user_id)
        if project_id:
            query = query.filter(ChatSession.project_id == project_id)
        if archived:
            query = query.filter(ChatSession.is_archived == True)
        else:
            query = query.filter(ChatSession.is_archived.isnot(True))
            
        return query.order_by(ChatSession.updated_at.desc()).all()

    @staticmethod
    def update_session(db: Session, session: ChatSession, **changes) -> ChatSession:
        """Archive, restore or move a conversation. These are not activity in it, so
        updated_at keeps its value instead of taking the column's onupdate time."""
        values = {getattr(ChatSession, field): value for field, value in changes.items()}
        # Setting updated_at to itself in the UPDATE stops the onupdate default from firing.
        values[ChatSession.updated_at] = ChatSession.updated_at
        db.query(ChatSession).filter(ChatSession.id == session.id).update(values, synchronize_session=False)
        db.commit()
        db.refresh(session)
        return session
    
    @staticmethod
    def update_session_title(db: Session, session_id: str, title: str, user_id: str = None) -> Optional[ChatSession]:
        """Update chat session title with user ownership validation"""
        query = db.query(ChatSession).filter(
            ChatSession.session_id == session_id
        )
        
        # Add user ownership validation
        if user_id:
            query = query.filter(ChatSession.user_id == user_id)
            
        session = query.first()
        if session:
            session.title = title
            session.updated_at = datetime.utcnow()
            db.commit()
            db.refresh(session)
        return session
    
    @staticmethod
    def delete_chat_session(db: Session, session_id: str, user_id: str = None) -> bool:
        """Delete chat session (soft delete) with user ownership validation"""
        query = db.query(ChatSession).filter(
            ChatSession.session_id == session_id
        )
        
        # Add user ownership validation
        if user_id:
            query = query.filter(ChatSession.user_id == user_id)
            
        session = query.first()
        if session:
            session.is_active = False
            db.commit()
            return True
        return False
    
    @staticmethod
    def add_message(
        db: Session, 
        session_id: str, 
        message_type: str, 
        content: str, 
        sources: List[dict] = None
    ) -> ChatMessage:
        """Add message to chat session"""
        sources_json = json.dumps(sources) if sources else None
        
        message = ChatMessage(
            session_id=session_id,
            message_type=message_type,
            content=content,
            sources_json=sources_json
        )
        db.add(message)
        
        # Update session updated_at
        session = db.query(ChatSession).filter(
            ChatSession.session_id == session_id
        ).first()
        if session:
            session.updated_at = datetime.utcnow()
        
        db.commit()
        db.refresh(message)
        return message
    
    @staticmethod
    def get_chat_history(db: Session, session_id: str) -> List[ChatMessage]:
        """Get chat history for a session"""
        return db.query(ChatMessage).filter(
            ChatMessage.session_id == session_id
        ).order_by(ChatMessage.timestamp.asc()).all()
    
    @staticmethod
    def format_message_for_api(message: ChatMessage) -> dict:
        """Format database message for API response"""
        sources = None
        if message.sources_json:
            try:
                sources = json.loads(message.sources_json)
            except json.JSONDecodeError:
                sources = None
        
        return {
            "id": message.id,
            "type": message.message_type,
            "content": message.content,
            "timestamp": message.timestamp.isoformat(),
            "sources": sources
        }


DEFAULT_PROJECT_NAME = "Conversations"


class ProjectService:
    """Projects keep a user's documents and conversations in separate groups."""

    @staticmethod
    def list_projects(db: Session, user_id: str) -> List[Project]:
        """The user's projects, oldest first. A user always has at least one: documents and
        conversations from before projects existed are filed under the first."""
        projects = db.query(Project).filter(Project.user_id == user_id).order_by(Project.created_at.asc(), Project.id.asc()).all()
        if not projects:
            projects = [ProjectService.create_project(db, user_id, DEFAULT_PROJECT_NAME, is_default=True)]
        default = next((project for project in projects if project.is_default), None)
        if default is None:
            # Before projects could be told apart, the oldest one held everything: it becomes the home
            # for conversations outside any project.
            default = projects[0]
            default.is_default = True
            default.is_archived = False
            db.commit()
        home = default.project_id
        moved = db.query(ProcessedDocument).filter(
            ProcessedDocument.user_id == user_id, ProcessedDocument.project_id.is_(None)
        ).update({ProcessedDocument.project_id: home}, synchronize_session=False)
        # Keep updated_at as it was: filing a conversation is not activity in it, and the
        # column's onupdate would otherwise stamp every moved conversation with now.
        moved += db.query(ChatSession).filter(
            ChatSession.user_id == user_id, ChatSession.project_id.is_(None)
        ).update({ChatSession.project_id: home, ChatSession.updated_at: ChatSession.updated_at}, synchronize_session=False)
        if moved:
            db.commit()
        return projects

    @staticmethod
    def get_project(db: Session, project_id: str, user_id: str) -> Optional[Project]:
        return db.query(Project).filter(Project.project_id == project_id, Project.user_id == user_id).first()

    @staticmethod
    def get_default_project(db: Session, user_id: str) -> Project:
        return next(project for project in ProjectService.list_projects(db, user_id) if project.is_default)

    @staticmethod
    def create_project(db: Session, user_id: str, name: str, is_default: bool = False) -> Project:
        project = Project(user_id=user_id, name=name, is_default=is_default)
        db.add(project)
        db.commit()
        db.refresh(project)
        return project

    @staticmethod
    def rename_project(db: Session, project: Project, name: str) -> Project:
        project.name = name
        project.updated_at = datetime.utcnow()
        db.commit()
        db.refresh(project)
        return project

    @staticmethod
    def set_archived(db: Session, project: Project, archived: bool) -> Project:
        project.is_archived = archived
        db.commit()
        db.refresh(project)
        return project

    @staticmethod
    def counts(db: Session, project_id: str, user_id: str) -> dict:
        documents = db.query(ProcessedDocument).filter(
            ProcessedDocument.project_id == project_id,
            ProcessedDocument.user_id == user_id,
            ProcessedDocument.status == "processed",
        ).count()
        conversations = db.query(ChatSession).filter(
            ChatSession.project_id == project_id,
            ChatSession.user_id == user_id,
            ChatSession.is_active == True,
            ChatSession.is_archived.isnot(True),
        ).count()
        return {"document_count": documents, "conversation_count": conversations}

    @staticmethod
    def document_ids(db: Session, project_id: str, user_id: str) -> List[str]:
        rows = db.query(ProcessedDocument.document_id).filter(
            ProcessedDocument.project_id == project_id,
            ProcessedDocument.user_id == user_id,
            ProcessedDocument.status == "processed",
            ProcessedDocument.document_id.isnot(None),
        ).all()
        return [row[0] for row in rows]

    @staticmethod
    def delete_project(db: Session, project: Project) -> List[str]:
        """Remove a project with its documents and conversations. Returns the removed
        document IDs so their vectors can be deleted from the vector store too."""
        user_id = project.user_id
        document_ids = [
            row[0]
            for row in db.query(ProcessedDocument.document_id).filter(
                ProcessedDocument.project_id == project.project_id,
                ProcessedDocument.user_id == user_id,
            ).all()
            if row[0]
        ]
        if document_ids:
            db.query(DocumentFile).filter(DocumentFile.document_id.in_(document_ids)).delete(synchronize_session=False)
        db.query(ProcessedDocument).filter(
            ProcessedDocument.project_id == project.project_id,
            ProcessedDocument.user_id == user_id,
        ).delete(synchronize_session=False)
        db.query(ChatSession).filter(
            ChatSession.project_id == project.project_id,
            ChatSession.user_id == user_id,
        ).update({ChatSession.is_active: False}, synchronize_session=False)
        db.delete(project)
        db.commit()
        return document_ids
