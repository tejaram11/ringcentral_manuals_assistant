import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import asdict
import os

from .utils import EmbeddingsClient
from .database_manager import DatabaseManager

from extraction.parser import TextChunk

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class IngestionManager:
    """
    Manages the ingestion of car manuals into the database.

    Handles PDF parsing, embedding generation, and database insertion with
    proper error handling and progress tracking.
    """

    def __init__(
        self,
        embeddings_endpoint_url: str = "http://localhost:8080/v1/embeddings",
        embeddings_model: str = "Alibaba-NLP/gte-large-en-v1.5",
        embeddings_normalize: bool = True,
        db_host: str = "localhost",
        db_port: int = 5432,
        db_name: str = "postgres",
        db_user: str = "postgres",
        db_password: str = ""
    ):
        self.embeddings_client = EmbeddingsClient(
            endpoint_url=embeddings_endpoint_url,
            model=embeddings_model,
            normalize=embeddings_normalize,
        )

        self.db_manager = DatabaseManager(
            host=db_host,
            port=db_port,
            database=db_name,
            user=db_user,
            password=db_password,
        )


        logger.info("IngestionManager initialized")

    def ingest_chunks(
        self,
        chunks: List[TextChunk],
        manual_id: int,
        manual_name: str,
        delete_existing: bool = False
    ) -> Dict[str, Any]:
        logger.info(f"Ingesting {len(chunks)} chunks for manual_id: {manual_id}")
        try:
            chunks_data = []
            embedding_texts = []    

            for chunk in chunks:
                chunk_dict = asdict(chunk)

                embedding_text = ""
                if chunk.section_path:
                    embedding_text = f"{chunk.section_path}\n\n{chunk.content}"
                else:
                    embedding_text = chunk.content

                chunks_data.append(chunk_dict)
                embedding_texts.append(embedding_text)
            logger.info(f"Generating embeddings for {len(embedding_texts)} texts")
            embeddings = []
            batch_size = os.getenv("EMBEDDINGS_BATCH_SIZE", 20)  

            for i in range(0, len(embedding_texts), batch_size):
                batch_texts = embedding_texts[i:i + batch_size]
                logger.info(f"Processing embedding batch {i//batch_size + 1}/{(len(embedding_texts) + batch_size - 1)//batch_size}")

                try:
                    batch_embeddings = self.embeddings_client.get_embedding_batch(batch_texts)
                    embeddings.extend(batch_embeddings)
                except Exception as e:
                    logger.error(f"Failed to generate embeddings for batch {i//batch_size + 1}: {e}")
                    raise

            if len(embeddings) != len(chunks_data):
                raise ValueError(f"Embeddings count ({len(embeddings)}) doesn't match chunks count ({len(chunks_data)})")

            logger.info(f"Generated {len(embeddings)} embeddings")

            logger.info("Inserting chunks into database...")
            inserted_count = self.db_manager.insert_chunks_batch(
                manual_id=manual_id,
                chunks_data=chunks_data,
                embeddings=embeddings,
                batch_size=50
            )

            stats = self.db_manager.get_manual_stats(manual_id)

            logger.info("Ingestion completed successfully")
            logger.info(f"Total chunks processed: {inserted_count}")

            return {
                'success': True,
                'manual_id': manual_id,
                'manual_name': manual_name,
                'chunks_processed': inserted_count,
                'total_pages': stats['total_pages'],
                'stats': stats
            }

        except Exception as e:
            logger.error(f"PDF processing failed: {e}")
            raise