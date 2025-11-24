# Chat Assistant

A Retrieval-Augmented Generation (RAG) system with Chat Agent for intelligent querying of car manuals with visual citations and conversational AI.

## Project Overview

This project implements an AI-powered assistant that can answer questions about car manuals (currently supporting Astor and Tiago brands) by extracting information from PDF documents, creating searchable embeddings, and providing conversational responses with visual citations showing exactly where the information came from in the original document.

## Architecture & Components

The system consists of three main components:

1. **Extraction**: PDF parsing and structured text extraction
2. **Ingestion & Search**: Data processing, embedding generation, and similarity search
3. **Agent & UI**: Conversational AI with tool usage and web interface

### Component Dependencies

```
PDF Files → Extraction → Ingestion → PostgreSQL Database
                                        ↓
User Query → Agent → Search Tool → Database → Citations with Overlays
                                        ↓
                             Gradio UI → User Response
```

## Data Flow

```mermaid
sequenceDiagram
    participant U as User
    participant G as Gradio UI
    participant P as PDFParser
    participant I as IngestionManager
    participant DB as PostgreSQL
    participant A as Agent
    participant S as Search Tool
    participant O as Overlay Generator

    %% Ingestion Phase
    U->>G: Upload PDF + Manual Type
    G->>P: Parse PDF
    P->>P: Extract blocks & chunks
    P->>I: Return structured chunks
    I->>I: Generate embeddings
    I->>DB: Store chunks + embeddings
    DB->>G: Confirm ingestion

    %% Query Phase
    U->>G: Ask question
    G->>A: Send message + session
    A->>S: Call search_car_manuals tool
    S->>DB: Vector similarity search
    DB->>S: Return relevant chunks
    S->>O: Generate overlay images
    O->>S: Return image paths
    S->>A: Format results + citations
    A->>G: Return response + citations
    G->>U: Display answer with overlays
```

## Extraction Component

The extraction component handles intelligent PDF parsing with specialized logic for different manual layouts.

### Parser Design
Since both of the pdfs have 3 parts in every page, the reading order for every page is top to bottom in each partition and left to right for partitions in each page. and every partition can contains one or more section of text, table, images etc.

The `PDFParser` class processes PDFs using PyMuPDF (fitz) with configurable parameters for different manual types:

- **Single-page layout** (Tiago): Simple vertical text flow
- **Dual-page layout** (Astor): Left-right page processing with logical page mapping

### Internal Data Structures

**Block**: Fundamental unit containing text and positioning
```python
@dataclass
class Block:
    id: int                    # Unique identifier
    physical_page: int         # PDF page number (0-based)
    manual_type: str          # 'tiago' or 'astor'
    bbox: Tuple[float, float, float, float]  # [x0, y0, x1, y1]
    text: str                 # Extracted text content
    avg_font_size: float      # Average font size for classification
    content_type: str         # 'body', 'heading', 'image', etc.
```

**TextChunk**: Structured content unit for search and display
```python
@dataclass
class TextChunk:
    chunk_id: int            # Sequential chunk identifier
    manual_name: str         # Source document name
    logical_page: int        # Reader-friendly page number
    heading: str            # Associated section heading
    content: str            # Formatted markdown content
    block_bboxes: List[Tuple]  # Source block boundaries
    images: List[Tuple]      # Associated image coordinates
```

### Processing Flow

1. **Block Extraction**: Parse PDF pages into text and image blocks with precise bounding boxes
2. **Layout Analysis**: Detect pages (Astor: left/right split, Tiago: single page)
3. **Content Classification**: Identify headings, warnings, safety instructions using font size and text patterns
4. **Table Detection**: Convert tabular data to markdown format using column clustering
5. **Logical Page Mapping**: Convert physical pages to logical reading order
6. **Chunk Creation**: Group related content with vertical gap analysis and size limits
7. **Image Association**: Link images to relevant text chunks using proximity analysis

### Key Processing Decisions

- **Heading Detection**: Uses font size percentiles + pattern matching (numbered sections, ALL CAPS)
- **Column Detection**: Clustering strategy based on x-coordinate gaps
- **Chunk Boundaries**: Conservative splitting to preserve context (80% of max size threshold) 
- **Chunk filtering and merging**: Filtering  to remove escape sequences and merging chunks of same type keeping the content cohesive and duplicate free.
- **Table Recognition**: Multi-block analysis with header + data row detection
- **Safety Classification**: Pattern matching for WARNING/CAUTION/NOTE keywords and adding tags in line representing semantic meaning of the text
## Ingestion and Search Component

Handles data transformation from raw chunks to searchable embeddings with efficient retrieval.

### Data Flow from Parser

Raw chunks from extraction undergo:
1. **Text Preparation**: Combine section path + content for embedding context
2. **Batch Processing**: Process chunks in configurable batches (default: 20)
3. **Embedding Generation**: Convert text to 1024-dimensional vectors using GTE-large model
4. **Database Insertion**: Store chunks, metadata, and vectors in PostgreSQL with pgvector

### Embedding Configuration

- **Model**: Alibaba-NLP/gte-large-en-v1.5 (1024 dimensions) hosted on RTX 4090 GPU
- **Endpoint**: Configurable OpenAI like HTTP service for embedding generation using text-embedding-inference docker container.
- **Normalization**: Optional vector normalization 
- **Batch Size**: Configurable for performance tuning 

### Similarity Search Implementation

**Database Schema**:
- `manuals` table: PDF metadata and type classification
- `chunks` table: Content with vector embeddings and HNSW index
- `search_chunks()` function: Database function exposed as POST /rpc/search_chunks using PostgREST for Cosine similarity search with manual type filtering

**Search Process**:
1. Query text → embedding vector
2. Cosine similarity search against chunk vectors
3. Manual type filtering when specified
4. Top-k results with similarity scores

### Image Overlay Creation

For each search result, generate visual citations:

1. **PDF Rendering**: Extract page as high-resolution image
2. **Boundary Drawing**: Draw red rectangles around chunk's text blocks
3. **Image Storage**: Save overlay PNGs with unique filenames
4. **Citation Linking**: Associate overlays with search results

**Overlay Data Structure**:
```python
{
    'page': logical_page_number,
    'source': manual_type,
    'heading': section_heading,
    'confidence': similarity_score,
    'overlay_image': image_file_path
}
```

## Agent and UI Component

Conversational interface with tool-augmented AI responses.

### Agent Architecture

**SessionChatAgent** using Microsoft Agent Framework:
- **Model**: xAI Grok-4.1-fast via OpenRouter
- **Persistence**: PostgreSQL-backed conversation threads
- **Tools**: Single `search_car_manuals` function for information retrieval

### Multi-turn Conversation Handling

**Session Management**:
- UUID-based session identifiers
- Thread serialization/deserialization for continuity in turns of conversation
- Automatic session creation and loading

**Context Preservation**:
- Full conversation history maintained
- Tool call results integrated into responses
- Citation data passed through conversation flow

### Tool Usage Pattern

**search_car_manuals Function**:
- Input: Query string + optional manual type filter
- Process: Embedding generation → vector search → overlay creation
- Output: Formatted results + citation JSON + CITATION_DATA marker

**Agent Response Flow**:
1. Receive user query
2. Analyze for brand relevance (only Astor/Tiago supported)
3. Call search tool when needed or respond based on previous conversation history
4. Format response with citations
5. Include complete citation JSON array

### UI Implementation

**Gradio-based Interface** with two tabs:

**Ingestion Tab**:
- PDF file upload
- Manual type selection (tiago/astor/other)
- Progress feedback and status display

**Chat Tab**:
- Markdown-enabled chatbot with copy buttons
- Session persistence across page refreshes
- Inline citation display with collapsible sources
- Base64-encoded overlay images in citations

**Citation Display**:
- Collapsible "View Sources" section
- Page number, source, heading, confidence score
- Embedded overlay images with borders
- Structured HTML formatting

## Sample Usage Scenarios

### Positive Scenario: Asking about the car specifications and follow up questions
``` bash 
- tell me how can i check engine oil level in my tiago car ? 

Response: 

To check the engine oil level in your Tiago car (Petrol engine), follow these steps as per the manual:

Warm up the engine to its normal operating temperature.
Turn the engine OFF and wait for 5 minutes to allow the oil to drain back into the oil pan. Ensure the vehicle is parked on a level surface.
Locate the dipstick (refer to the Engine Compartment diagram in the manual for its position).
Pull out the dipstick, wipe it clean with a lint-free cloth, and fully reinsert it.
Pull the dipstick out again and check the oil level. It should be between the MIN and MAX marks.
If the level is low, top up with the recommended engine oil (do not exceed the MAX mark, as this may cause engine damage).
Notes:
Do not remove the oil filler cap while the engine is running.
Oil consumption varies based on driving style and conditions.
For the exact location of the dipstick and filler cap, refer to the Engine Compartment section in your Tiago manual. If you have a Diesel variant, the process is similar but confirm via the specific Diesel engine compartment details.
``` 
![image.png](assets/image.png)

**Follow-up Question 1:** 
OK, how about the warranty period ? 

``` bash 
The standard manufacturer's warranty for the Tata Tiago covers defects in material and workmanship for 24 months from the date of sale or 75,000 km, whichever occurs earlier. During this period, Tata Motors will repair or replace defective parts free of charge (subject to terms like bringing the vehicle to an authorized dealer/service center).

Key points from the warranty terms:

Replaced parts are warranted only until the original warranty expires.
Exclusions apply to parts like tyres, batteries, and audio/video equipment (covered under their respective warranties).
Warranty is void if repairs are done outside authorized service centers or not per standard procedures.
Additionally, optional extended warranty options are available (e.g., 24 + 24 months or up to 1,00,000 km, whichever first), which activate after the standard warranty ends. Details are in the Extended Warranty Booklet, including coverage for mechanical/electrical breakdowns.

For your specific vehicle's warranty status (based on sale date/mileage), check your warranty card, owner's manual, or contact your Tata Motors dealer.
```

### Negative Scenario: asking a out of scope question
``` bash 
- tell me about taj mahal ? 

Response: 
I'm sorry, but I only have information about Astor and Tiago cars. If you have questions about those models, feel free to ask! 😊
```



## Screenshots

### [Screenshot 1: PDF Ingestion Interface]
![image.png](assets/image2.png)
![image.png](assets/image3.png)

### [Screenshot 2: Chat Interface and multi-turn conversation] 
![image.png](assets/image4.png)

### [Screenshot 3: Citation Display with Overlays]
![image.png](assets/image5.png)



## Setup 

### Prerequisites

**System Requirements:**
- Python 3.10
- Docker and Docker Compose
- NVIDIA GPU for embeddings generation. 

**API Keys and Services:**
- OpenRouter API key (for llm model access like xAI Grok-4.1-fast)
- Embeddings service endpoint (text-embedding-inference or compatible)

**External Services: deployed using docker-compose **
- PostgreSQL database with pgvector
- PostgREST API server
- Embeddings inference server

### Installation Steps
1. **Create virtual environment**
   ```bash
   uv venv ~/env/<environment-name>
   ```

2. **Install Python Dependencies**
   ```bash
   # Install core dependencies
   uv pip install -r requirements.txt

   # Install agent framework (pre-release)
   uv pip install agent_framework --pre
   ```

3. **Start Infrastructure**
   ```bash
   # Start PostgreSQL, PostgREST, pgAdmin and text-embedding-inference
   docker compose up -d

   # Wait for services to be healthy
   docker compose ps 
   ```

4. **Configure Environment**
   ``` bash
   Edit the .env for correct variables
   ```

5. **Run Application**
   ```bash
   python main.py
   ```
The UI will be available at http://localhost:7860

### Configuration

**Required Environment Variables:**
- `OPENROUTER_API_KEY`: Your OpenRouter API key for LLM access
- `EMBEDDINGS_ENDPOINT_URL`: URL for text embedding service
- `DB_HOST/PORT/NAME/USER/PASSWORD`: PostgreSQL connection details
- `CONFIG_PATH`: Path to YAML configuration file (optional, uses defaults)

**Optional Environment Variables:**
- `EMBEDDINGS_BATCH_SIZE`: Batch size for embedding generation (default: 20)
- `OVERLAY_IMAGE_DIR`: Directory for storing overlay images
- `POSTGREST_URL`: PostgREST API endpoint URL

## Usage

1. **Ingest Manuals**: Upload PDF files through the "Ingestion" tab
2. **Ask Questions**: Use the chat interface to query about car maintenance, specifications, and troubleshooting
3. **View Citations**: Expand the "View Sources" section to see page references and visual overlays

The system maintains conversation context until we refresh the page and provides accurate, cited answers from the original manual content.


## Scalability improvements -
   1. Parsing and chunking can be parallelized to accept multiple pdfs at once. 
   2. User Query caching can be implemented in chat to reduce the latency. 
   3. Since the index creation from the chunks is done online, for a large no of pdfs, the process can be taken offline and batched. 
   4. Having multiple replicas of database and load balancer for postgrest endpoint for similarity search. 
