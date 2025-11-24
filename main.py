from ingestion.ingest import IngestionManager
from agent.agent import SessionChatAgent
from extraction.parser import PDFParser
from ingestion.database_manager import DatabaseManager
from pydantic import BaseModel
import uuid
from typing import Optional
import gradio as gr
from dotenv import load_dotenv
import logging
import json
import re
import os
from time import time
import time
load_dotenv()

EMBEDDINGS_ENDPOINT_URL = os.getenv("EMBEDDINGS_ENDPOINT_URL")
EMBEDDINGS_MODEL = os.getenv("EMBEDDINGS_MODEL")
EMBEDDINGS_NORMALIZE = os.getenv("EMBEDDINGS_NORMALIZE")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
CONFIG_PATH = os.getenv("CONFIG_PATH")
logging.getLogger("httpx").setLevel(logging.ERROR)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ingestion_manager = IngestionManager(embeddings_endpoint_url=EMBEDDINGS_ENDPOINT_URL, 
                                     embeddings_model=EMBEDDINGS_MODEL, 
                                     embeddings_normalize=EMBEDDINGS_NORMALIZE, 
                                     db_host=DB_HOST, 
                                     db_port=DB_PORT, 
                                     db_name=DB_NAME, 
                                     db_user=DB_USER, 
                                     db_password=DB_PASSWORD)
parser = PDFParser(config_path=CONFIG_PATH)
db_manager = DatabaseManager(host=DB_HOST, port=DB_PORT, database=DB_NAME, user=DB_USER, password=DB_PASSWORD)

agent = SessionChatAgent()

def parse_citations_and_render_html(response: str):
    # Look for Citations: with potential markdown formatting
    citations_match = re.search(r'\*\*Citations:\*\*\s*(\[.*\])', response, re.DOTALL)
    if not citations_match:
        # Try without markdown
        citations_match = re.search(r'Citations:\s*(\[.*\])', response, re.DOTALL)
    if not citations_match:
        return response, ""

    try:
        citations_json = citations_match.group(1)
        citations = json.loads(citations_json)

        response = response.replace(citations_match.group(0), "").strip()

        if not citations:
            return response, ""

        citations_html_parts = []
        for cite in citations:
            overlay_html = ""
            if cite.get('overlay_image'):
                # Load image and encode as base64
                try:
                    import base64
                    from PIL import Image
                    from io import BytesIO

                    image = Image.open(cite["overlay_image"])
                    buffered = BytesIO()
                    image.save(buffered, format="PNG")
                    img_str = base64.b64encode(buffered.getvalue()).decode()
                    data_url = f"data:image/png;base64,{img_str}"
                    overlay_html = f'<br><img src="{data_url}" style="max-width: 100%; border: 1px solid #ddd; border-radius: 3px; margin-top: 5px;" alt="Page overlay">'
                except Exception as e:
                    logger.error(f"Error loading overlay image {cite['overlay_image']}: {e}")
                    overlay_html = f'<br><span style="color: red;">Error loading image</span>'

            citation_html = f"""<div style="margin: 5px 0; padding: 8px; background: #f8f9fa; border-left: 3px solid #2E86C1; border-radius: 3px;">
    <strong>Page {cite.get('page', 'N/A')} - {cite.get('source', 'Unknown')}</strong><br>
    <span style="color: #666; font-size: 0.9em;">Section: {cite.get('heading', 'No heading')}</span><br>
    <small style="color: #28a745;">Confidence: {cite.get('confidence', 'N/A')}</small>
    {overlay_html}
</div>"""
            citations_html_parts.append(citation_html)

        # Create collapsible citations section
        collapsible_citations = f"""<details style="margin-top: 10px;">
    <summary style="cursor: pointer; color: #2E86C1; font-weight: 500; padding: 5px; background: #f0f8ff; border-radius: 3px; border: 1px solid #2E86C1;">
    📚 View Sources ({len(citations)} citation{"s" if len(citations) != 1 else ""})
    </summary>
    <div style="margin-top: 8px;">
    {"".join(citations_html_parts)}
    </div>
</details>"""

        return response, collapsible_citations

    except (json.JSONDecodeError, KeyError) as e:
        logger.error(f"Error parsing citations: {e}")
        return response, ""

async def ingest(file, manual_type: Optional[str] = None):
    if file is None:
        return "Please upload a PDF.", False
    if manual_type == "other":
        return "Please select a valid manual type.", False
    if manual_type is None:
        return "Please select a manual type.", False
    file_path = file.name
    logger.info(f"Ingesting file: {file_path} with manual_type: {manual_type}")
    try:
        time_start = time.time()
        chunks = parser.parse_pdf(pdf_path=file_path, manual_type=manual_type)
        manual_name = file_path.split('/')[-1]
        manual_id = db_manager.ensure_manual_exists(manual_name=manual_name, manual_type=manual_type, pdf_path=file_path)
        status = ingestion_manager.ingest_chunks(chunks, manual_id, manual_name)
        if status['success']:
            success_flag = True
        else:
            success_flag = False
        time_end = time.time()
        time_taken = time_end - time_start
        logger.info(f"Time taken to ingest: {time_taken} seconds")
        return f"({len(chunks)} chunks ingested successfully in {time_taken} seconds)", success_flag
    except Exception as e:
        return f"Error parsing PDF: {e}", False
    

async def chat(message: str, history: list, session_id: Optional[str] = None):
    # Generate session_id if not provided
    if session_id is None:
        session_id = str(uuid.uuid4())
        logger.info(f"Generated new session_id: {session_id}")

    logger.info(f"Chatting with message: {message} and session_id: {session_id}")
    try:
        response = await agent.chat(message=message, session_id=session_id)
        logger.info(f"Response: {response}")

        # Parse citations from response and render as HTML
        response, citations_html = parse_citations_and_render_html(response)
        return response + citations_html

        

    except Exception as e:
        logger.error(f"Error in chat function: {e}")
        return f"Sorry, I encountered an error while processing your query"

def init_session_id():
    session_id = str(uuid.uuid4())
    logger.info(f"Initializing new session_id: {session_id}")
    return session_id

if __name__ == "__main__":
    with gr.Blocks(title="Assistant with RAG on Manual") as demo:
        session_state = gr.State()
        demo.load(
            fn=init_session_id,
            inputs=None,
            outputs=session_state,
        )

        with gr.Tab("Ingestion"):
            gr.Markdown("## Upload a manual PDF")
            manual_type = gr.Dropdown(
                ["tiago", "astor", "other"],
                label="Manual type"
            )
            file = gr.File(label="PDF", file_types=[".pdf"])
            run_btn = gr.Button("Ingest")
            status = gr.Textbox(label="Status")
            success_flag = gr.Checkbox(label="Success?", interactive=False)

            run_btn.click(
                fn=ingest,
                inputs=[file, manual_type],
                outputs=[status, success_flag],
            )

        with gr.Tab("Chat"):
            gr.Markdown("## Chat with your manuals")

            # Enhanced chatbot with inline citations and HTML rendering
            chatbot = gr.Chatbot(
                height=500,
                show_copy_button=True,
                render_markdown=True,  # Enable HTML rendering
                bubble_full_width=False
            )

            # Message input
            msg = gr.Textbox(
                placeholder="Ask about car maintenance, troubleshooting, or specifications...",
                show_label=False,
                container=False
            )

            # Clear button
            clear = gr.ClearButton([msg, chatbot])

            # Submit function that handles the chat
            async def submit_message(message, history, session_id):
                if not message.strip():
                    return "", history

                # Generate session_id if not provided
                if session_id is None:
                    session_id = str(uuid.uuid4())
                    logger.info(f"Generated new session_id in submit_message: {session_id}")

                # Get bot response
                bot_response = await chat(message, history, session_id)

                # Add to history
                new_history = history + [[message, bot_response]]

                return "", new_history, session_id

            # Wire up the interactions
            msg.submit(
                submit_message,
                [msg, chatbot, session_state],
                [msg, chatbot, session_state]
            )

        demo.launch()
