import psycopg2
import psycopg2.extras
from psycopg2 import sql
from typing import List, Dict, Any, Optional, Tuple
from contextlib import contextmanager
import logging
import json
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatabaseManager:
    """
    Database manager using PostgreSQL with pgvector.

    Handles database connections, manual and chunk insertions with proper error handling and transaction management.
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
        logger.info("Database manager initialized")

    @contextmanager
    def get_connection(self):
        
        conn = None
        try:
            conn = psycopg2.connect(self.connection_string)
            yield conn
        except Exception as e:
            if conn:
                conn.rollback()
            logger.error(f"Database connection error: {e}")
            raise
        finally:
            if conn:
                conn.close()

    @contextmanager
    def get_cursor(self):
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            try:
                yield cursor
                conn.commit()
            except Exception as e:
                conn.rollback()
                logger.error(f"Database operation error: {e}")
                raise
            finally:
                cursor.close()

    def ensure_manual_exists(self, manual_name: str, manual_type: str, pdf_path: Optional[str] = None) -> int:
        
        with self.get_cursor() as cursor:
            cursor.execute("""
                SELECT id FROM manuals
                WHERE manual_name = %s AND manual_type = %s
            """, (manual_name, manual_type))

            result = cursor.fetchone()
            if result:
                logger.info(f"Found existing manual: {manual_name} (ID: {result[0]})")
                return result[0]

            cursor.execute("""
                INSERT INTO manuals (manual_name, manual_type, pdf_path)
                VALUES (%s, %s, %s)
                RETURNING id
            """, (manual_name, manual_type, pdf_path))

            manual_id = cursor.fetchone()[0]
            logger.info(f"Created new manual: {manual_name} (ID: {manual_id})")
            return manual_id

    def insert_chunks_batch(
        self,
        manual_id: int,
        chunks_data: List[Dict[str, Any]],
        embeddings: List[List[float]],
        batch_size: int = 100
    ) -> int:
        
        if len(chunks_data) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")

        total_inserted = 0

        for i in range(0, len(chunks_data), batch_size):
            batch_chunks = chunks_data[i:i + batch_size]
            batch_embeddings = embeddings[i:i + batch_size]

            with self.get_cursor() as cursor:
    
                batch_values = []
                for chunk, embedding in zip(batch_chunks, batch_embeddings):
                    batch_values.append((
                        manual_id,
                        chunk['chunk_id'],
                        chunk['physical_page'],
                        chunk['logical_page'],
                        chunk['section_path'],
                        chunk['heading'],
                        chunk['content_type'],
                        chunk['safety_level'],
                        chunk['content'],
                        chunk['block_ids'],
                        psycopg2.extras.Json(chunk['block_bboxes']),  
                        chunk['block_texts'],
                        psycopg2.extras.Json(chunk.get('images', [])),  # Convert to JSONB
                        len(chunk['content'].split()) if chunk['content'] else 0,  
                        embedding
                    ))

                psycopg2.extras.execute_batch(cursor, """
                    INSERT INTO chunks (
                        manual_id, chunk_id, physical_page, logical_page,
                        section_path, heading, content_type, safety_level,
                        content, block_ids, block_bboxes, block_texts,
                        images, token_count, embedding
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """, batch_values)

                batch_count = len(batch_values)
                total_inserted += batch_count
                logger.info(f"Inserted batch of {batch_count} chunks (total: {total_inserted})")

        logger.info(f"Successfully inserted {total_inserted} chunks for manual ID {manual_id}")
        return total_inserted

    def get_manual_stats(self, manual_id: int) -> Dict[str, Any]:
        
        with self.get_cursor() as cursor
            cursor.execute("""
                SELECT manual_name, manual_type, pdf_path, created_at
                FROM manuals WHERE id = %s
            """, (manual_id,))
            manual_row = cursor.fetchone()

            if not manual_row:
                raise ValueError(f"Manual with ID {manual_id} not found")

            cursor.execute("""
                SELECT
                    COUNT(*) as total_chunks,
                    COUNT(DISTINCT physical_page) as total_pages,
                    AVG(token_count) as avg_token_count,
                    SUM(token_count) as total_tokens,
                    MIN(safety_level) as min_safety,
                    MAX(safety_level) as max_safety
                FROM chunks WHERE manual_id = %s
            """, (manual_id,))
            stats_row = cursor.fetchone()

            return {
                'manual_id': manual_id,
                'manual_name': manual_row[0],
                'manual_type': manual_row[1],
                'pdf_path': manual_row[2],
                'created_at': manual_row[3],
                'total_chunks': stats_row[0],
                'total_pages': stats_row[1],
                'avg_token_count': float(stats_row[2]) if stats_row[2] else 0,
                'total_tokens': stats_row[3] or 0,
                'safety_levels': {'min': stats_row[4] or 0, 'max': stats_row[5] or 0}
            }


    def test_connection(self) -> bool:
        
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute("SELECT 1")
                    result = cursor.fetchone()
                    return result is not None
        except Exception as e:
            logger.error(f"Connection test failed: {e}")
            return False

    def get_chunk_by_id(self, chunk_id: int) -> Optional[Dict[str, Any]]:
        
        with self.get_cursor() as cursor:
            cursor.execute("""
                SELECT
                    c.id, c.manual_id, c.chunk_id, c.physical_page, c.logical_page,
                    c.section_path, c.heading, c.content_type, c.safety_level,
                    c.content, c.block_ids, c.block_bboxes, c.block_texts,
                    c.images, c.token_count, c.created_at,
                    m.manual_name, m.manual_type
                FROM chunks c
                JOIN manuals m ON c.manual_id = m.id
                WHERE c.id = %s
            """, (chunk_id,))

            row = cursor.fetchone()
            if not row:
                return None

            return {
                'id': row[0],
                'manual_id': row[1],
                'chunk_id': row[2],
                'physical_page': row[3],
                'logical_page': row[4],
                'section_path': row[5],
                'heading': row[6],
                'content_type': row[7],
                'safety_level': row[8],
                'content': row[9],
                'block_ids': row[10],
                'block_bboxes': row[11],
                'block_texts': row[12],
                'images': row[13],
                'token_count': row[14],
                'created_at': row[15],
                'manual_name': row[16],
                'manual_type': row[17]
            }
