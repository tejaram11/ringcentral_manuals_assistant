from dataclasses import dataclass
from typing import List, Optional, Sequence, Any, Dict, AsyncIterator
from ingestion.utils import EmbeddingsClient
import requests
import os
import logging
import json
import psycopg2
import psycopg2.extras
from contextlib import contextmanager
from typing import Annotated
import fitz  # PyMuPDF
from PIL import Image, ImageDraw
import io
import uuid  

logger = logging.getLogger(__name__)

@dataclass
class SearchResult:
    id: int
    manual_type: str
    section_path: Optional[str]
    heading: Optional[str]
    content: str
    content_type: Optional[str]
    safety_level: Optional[int]
    logical_page: Optional[int]
    similarity: float
    block_bboxes: Optional[List[List[float]]] = None
    overlay_image_path: Optional[str] = None


class PostgrestSearchClient:
    def __init__(
        self,
        base_url: str,
        timeout: float = 10.0,
        extra_headers: Optional[Dict[str, str]] = None,
        db_host: str = "localhost",
        db_port: int = 5432,
        db_name: str = "postgres",
        db_user: str = "postgres",
        db_password: str = ""
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.headers: Dict[str, str] = {"Content-Type": "application/json"}
        self.embeddings_client = EmbeddingsClient(endpoint_url=os.getenv("EMBEDDINGS_ENDPOINT_URL"),
                                     model=os.getenv("EMBEDDINGS_MODEL"),
                                     normalize=os.getenv("EMBEDDINGS_NORMALIZE"))
        if extra_headers:
            self.headers.update(extra_headers)

        # Database connection for direct SQL queries
        self.connection_string = f"postgresql://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}"

    @contextmanager
    def get_db_connection(self):
        """Context manager for database connections."""
        conn = None
        try:
            conn = psycopg2.connect(self.connection_string)
            yield conn
        except Exception as e:
            logger.error(f"Database connection error: {e}")
            raise
        finally:
            if conn:
                conn.close()

    def search_chunks(
        self,
        embedding: Sequence[float],
        manual_type: Optional[str] = None,
        
    ) -> List[SearchResult]:
        url = f"{self.base_url}/rpc/search_chunks"

        payload: Dict[str, Any] = {
            "q_embedding": "[" + ",".join(str(e) for e in embedding) + "]",
            "p_limit": 5,
        }
        if manual_type is not None:
            payload["p_manual_type"] = manual_type

        resp = self.session.post(
            url,
            json=payload,
            headers=self.headers,
            timeout=self.timeout,
        )
        try:
            resp.raise_for_status()
        except Exception as e:
            logger.error(f"Error searching chunks: {resp.status_code}, {resp.text}")
            return []
        data = resp.json()

        if not isinstance(data, list):
            raise ValueError(f"Unexpected response shape: {data}")
        for chunk in data:
            overlay_path = self.prepare_overlay_image(chunk)
            chunk["overlay_image_path"] = overlay_path

        results: List[SearchResult] = []
        for row in data:
            results.append(
                SearchResult(
                    id=row["id"],
                    manual_type=row["manual_type"],
                    section_path=row.get("section_path"),
                    heading=row.get("heading"),
                    content=row["content"],
                    content_type=row.get("content_type"),
                    safety_level=row.get("safety_level"),
                    logical_page=row.get("logical_page"),
                    similarity=row["similarity"],
                    block_bboxes=row.get("block_bboxes"),
                    overlay_image_path=row.get("overlay_image_path"),
                )
            )
        return results

    def prepare_overlay_image(self, chunk: Dict[str, Any]) -> Optional[str]:
        """
        Create an overlay image showing boundaries of blocks for a search result chunk.

        Args:
            chunk: Dictionary containing chunk data from search results

        Returns:
            Path to the generated overlay image, or None if failed
        """
        try:
            # Get required data from chunk
            manual_type = chunk.get("manual_type")
            physical_page = chunk.get("physical_page")
            block_bboxes = chunk.get("block_bboxes")

            if not manual_type or physical_page is None or not block_bboxes:
                logger.warning("Missing required data in chunk, skipping overlay")
                return None

            # Query database for PDF path
            pdf_path = self._get_pdf_path(manual_type)
            if not pdf_path:
                logger.warning(f"No PDF path found for manual_type: {manual_type}")
                return None

            # Create overlay image
            overlay_path = self._create_overlay_image(pdf_path, physical_page, block_bboxes)
            return overlay_path

        except Exception as e:
            logger.error(f"Error creating overlay image: {e}")
            return None

    def _get_pdf_path(self, manual_type: str) -> Optional[str]:
        """Query database to get PDF path for a manual type."""
        try:
            with self.get_db_connection() as conn:
                with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cursor:
                    cursor.execute("""
                        SELECT pdf_path FROM manuals
                        WHERE manual_type = %s
                        LIMIT 1
                    """, (manual_type,))

                    result = cursor.fetchone()
                    if result:
                        return result['pdf_path']

        except Exception as e:
            logger.error(f"Error querying PDF path: {e}")

        return None


    def _create_overlay_image(self, pdf_path: str, physical_page: int, block_bboxes: List[List[float]]) -> Optional[str]:
        """Create overlay image with boundaries around blocks."""
        try:
            # Open PDF and get page
            doc = fitz.open(pdf_path)
            if physical_page >= len(doc):
                logger.error(f"Physical page {physical_page} out of range for PDF with {len(doc)} pages")
                doc.close()
                return None

            page = doc[physical_page]

            # Get page as pixmap
            pix = page.get_pixmap()
            img_bytes = pix.tobytes("png")

            # Load as PIL Image
            image = Image.open(io.BytesIO(img_bytes))
            draw = ImageDraw.Draw(image)

            # Draw rectangles around each block
            for bbox in block_bboxes:
                if len(bbox) >= 4:
                    x0, y0, x1, y1 = bbox[:4]
                    # Draw rectangle outline (not filled)
                    draw.rectangle([x0, y0, x1, y1], outline="red", width=2)

            # Generate unique filename
            image_filename = f"overlay_{uuid.uuid4().hex}.png"
            image_dir = os.path.join(os.getenv("OVERLAY_IMAGE_DIR"), "overlays")
            os.makedirs(image_dir, exist_ok=True)
            full_image_path = os.path.join(image_dir, image_filename)
            # Return absolute path for Gradio to serve
            relative_image_path = full_image_path

            # Save image
            image.save(full_image_path)
            doc.close()

            logger.info(f"Created overlay image: {full_image_path}")
            return full_image_path

        except Exception as e:
            logger.error(f"Error creating overlay image: {e}")
            return None




class PostgreSQLMessageStore:
    """
    PostgreSQL-based message store for Microsoft Agent Framework threads.
    Persists agent conversation threads to PostgreSQL database.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 5432,
        database: str = "postgres",
        user: str = "postgres",
        password: str = ""
    ):
        self.connection_string = f"postgresql://{user}:{password}@{host}:{port}/{database}"
        self._connection = None
        logger.info("PostgreSQL message store initialized")

    @contextmanager
    def get_connection(self):
        """Context manager for database connections."""
        conn = None
        try:
            conn = psycopg2.connect(self.connection_string)
            yield conn
        except Exception as e:
            logger.error(f"Database connection error: {e}")
            raise
        finally:
            if conn:
                conn.close()

    def save_thread(self, session_id: str, thread_data: Dict[str, Any]) -> None:
        """
        Save or update a thread in the database.

        Args:
            session_id: Unique session identifier
            thread_data: Serialized thread data from Agent Framework
        """
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute("""
                        INSERT INTO agent_sessions (session_id, thread_data, updated_at, last_activity)
                        VALUES (%s, %s, NOW(), NOW())
                        ON CONFLICT (session_id)
                        DO UPDATE SET
                            thread_data = EXCLUDED.thread_data,
                            updated_at = NOW(),
                            last_activity = NOW()
                    """, (session_id, json.dumps(thread_data)))

                    conn.commit()
                    logger.info(f"Thread saved for session: {session_id}")

        except Exception as e:
            logger.error(f"Error saving thread for session {session_id}: {e}")
            raise

    def load_thread(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Load a thread from the database.

        Args:
            session_id: Unique session identifier

        Returns:
            Thread data if found, None otherwise
        """
        try:
            with self.get_connection() as conn:
                with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cursor:
                    cursor.execute("""
                        SELECT thread_data FROM agent_sessions
                        WHERE session_id = %s
                    """, (session_id,))

                    result = cursor.fetchone()
                    if result:
                        # Update last activity
                        cursor.execute("""
                            UPDATE agent_sessions
                            SET last_activity = NOW()
                            WHERE session_id = %s
                        """, (session_id,))
                        conn.commit()

                        # result['thread_data'] is already deserialized from JSONB by psycopg2
                        thread_data = result['thread_data']
                        logger.info(f"Thread loaded for session: {session_id}")
                        return thread_data
                    else:
                        logger.info(f"No thread found for session: {session_id}")
                        return None

        except Exception as e:
            logger.error(f"Error loading thread for session {session_id}: {e}")
            raise

    



