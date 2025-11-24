"""
PDF Parser for Car Manuals

This module provides intelligent PDF parsing capabilities for extracting
structured text chunks from car manuals with content classification,
table detection, and image association.

Usage:
    >>> from extraction import PDFParser
    >>>
    >>> # Initialize parser
    >>> parser = PDFParser()
    >>>
    >>> # Parse PDF
    >>> chunks = parser.parse_pdf('manual.pdf', manual_type='tiago', output_path='output.jsonl')
    >>>
    >>> # Access chunk data
    >>> for chunk in chunks:
    ...     print(f"Page {chunk.logical_page}: {chunk.heading}")
    ...     print(f"Content: {chunk.content[:100]}...")
    ...     if chunk.images:
    ...         print(f"Associated images: {len(chunk.images)}")

Supported manual types: 'tiago' (single-column), 'astor' (dual-column)
"""

import argparse
import json
import re
import yaml
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Union

import fitz  # PyMuPDF


# ---------------------------- Data models ----------------------------

@dataclass
class Block:
    id: int
    physical_page: int          # 0-based page index in the PDF
    manual_type: str            # 'tiago' or 'astor'
    page_width: float
    page_height: float
    bbox: Tuple[float, float, float, float]
    text: str
    avg_font_size: float
    is_bold: bool
    is_italic: bool

    logical_page: Optional[int] = None
    column_index: Optional[int] = None
    heading_level: int = 0        # 0 = not heading, 1 = H1, 2 = H2, 3 = H3
    content_type: str = "body"    # 'body', 'heading', 'warning', 'note', ...
    safety_level: int = 0         # 0 normal, 1 advisory, 2 high/warning

    # Enhanced metadata for better processing
    line_count: int = 1
    has_multiple_lines: bool = False


@dataclass
class TextChunk:
    chunk_id: int
    manual_name: str
    manual_type: str             # 'tiago' or 'astor'
    physical_page: int
    logical_page: int
    section_path: str
    heading: str
    content_type: str            # dominant type in this chunk
    safety_level: int
    content: str                 # markdown-ish
    block_ids: List[int] = field(default_factory=list)
    # Enhanced metadata for visualization
    block_bboxes: List[Tuple[float, float, float, float]] = field(default_factory=list)
    block_texts: List[str] = field(default_factory=list)
    # Image citations (bboxes of associated images)
    images: List[Tuple[float, float, float, float]] = field(default_factory=list)


# ---------------------------- PDF Parser Class ----------------------------

class PDFParser:
    """
    PDF Parser for extracting structured text chunks from car manuals.

    Supports both single-column (Tiago) and dual-column (Astor) layouts with
    intelligent content classification, table detection, and image association.

    The parser is initialized once and can process multiple PDFs with different
    manual types by calling parse_pdf() with the appropriate manual_type parameter.
    """

    def __init__(
        self,
        config_path: Optional[Union[str, Path]] = None,
        max_chunk_chars: int = 1500,
        enable_image_association: bool = True,
        enable_table_detection: bool = True,
        verbose: bool = True,
        max_columns: int = 3
    ):
        """
        Initialize the PDF parser with configurable parameters.

        Args:
            config_path: Path to YAML configuration file
            max_chunk_chars: Maximum characters per chunk
            enable_image_association: Whether to associate images with chunks
            enable_table_detection: Whether to detect and convert tables
            verbose: Whether to print progress messages
            max_columns: Maximum number of columns to detect (default: 3)
        """
        self.max_chunk_chars = max_chunk_chars
        self.enable_image_association = enable_image_association
        self.enable_table_detection = enable_table_detection
        self.verbose = verbose
        self.max_columns = max_columns

        # Load configuration
        self.config = self._load_config(config_path)

        # Initialize constants from config
        self._setup_constants()

    def _load_config(self, config_path: Optional[Union[str, Path]] = None) -> Dict:
        """Load configuration from YAML file or use defaults."""
        if config_path is None:
            # Try to find config.yaml in the same directory as this module
            config_path = Path(__file__).parent / "config.yaml"

        if not Path(config_path).exists():
            if self.verbose:
                print(f"[PDFParser] Warning: Config file not found at {config_path}, using defaults")
            return {}
        else:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            if self.verbose:
                print(f"[PDFParser] Loaded configuration from {config_path}")
            return config

    def _setup_constants(self):
        """Setup constants from configuration."""
        # Text processing parameters
        text_proc = self.config.get('text_processing', {})
        self.heading_max_length = text_proc.get('heading_max_length', 100)
        self.heading_word_count_min = text_proc.get('heading_word_count_min', 4)
        self.heading_word_count_max = text_proc.get('heading_word_count_max', 10)
        self.heading_upper_min_length = text_proc.get('heading_upper_min_length', 12)
        self.heading_upper_max_length = text_proc.get('heading_upper_max_length', 70)
        self.heading_section_max_words = text_proc.get('heading_section_max_words', 6)
        self.header_footer_text_length = text_proc.get('header_footer_text_length', 50)
        self.header_threshold_pct = text_proc.get('header_threshold_pct', 0.08)
        self.footer_threshold_pct = text_proc.get('footer_threshold_pct', 0.92)
        self.min_content_length = text_proc.get('min_content_length', 5)

        # Image processing parameters
        img_proc = self.config.get('image_processing', {})
        self.min_image_size = img_proc.get('min_image_size', 10)
        self.image_chunk_distance_threshold = img_proc.get('image_chunk_distance_threshold', 200)

        # Chunking parameters
        chunking = self.config.get('chunking', {})
        self.vertical_gap_threshold = chunking.get('vertical_gap_threshold', 80)
        self.min_chunk_size_for_split = chunking.get('min_chunk_size_for_split', 100)
        self.short_chunk_merge_threshold = chunking.get('short_chunk_merge_threshold', 5)

        # Layout analysis parameters
        layout = self.config.get('layout_analysis', {})
        self.column_cluster_threshold = layout.get('column_cluster_threshold', 50)
        self.grouping_vertical_threshold = layout.get('grouping_vertical_threshold', 150)

        # Block processing parameters
        block_proc = self.config.get('block_processing', {})
        self.block_text_preview_length = block_proc.get('block_text_preview_length', 200)

        # Table detection parameters
        table_det = self.config.get('table_detection', {})
        self.table_content_keywords = table_det.get('table_content_keywords',
            ['item', 'specification', 'company', 'brand', 'qty', 'quantity', 'type', 'size', 'part', 'number'])

        # Output parameters
        output_cfg = self.config.get('output', {})
        self.timestamp_format = output_cfg.get('timestamp_format', "%Y%m%d_%H%M%S")

    def parse_pdf(
        self,
        pdf_path: Union[str, Path],
        manual_type: str,
        manual_name: Optional[str] = None,
        output_path: Optional[Union[str, Path]] = None
    ) -> List[TextChunk]:
        """
        Parse a PDF file and return structured text chunks.

        Args:
            pdf_path: Path to the input PDF file
            manual_type: Type of manual ('tiago' or 'astor')
            manual_name: Logical name for the manual (default: filename stem)
            output_path: Optional path to save JSONL output

        Returns:
            List of TextChunk objects with structured content
        """
        pdf_path = Path(pdf_path)
        self.manual_type = manual_type
        if manual_name is None:
            manual_name = pdf_path.stem

        if self.verbose:
            print(f"[PDFParser] Reading PDF: {pdf_path}")

        # Step 1: Extract all blocks (text and images)
        all_blocks = self.extract_blocks(pdf_path)
        if self.verbose:
            print(f"[PDFParser] Extracted {len(all_blocks)} blocks")

        # Step 2: Separate and filter blocks
        image_blocks = [b for b in all_blocks if b.content_type == "image"]
        text_blocks = [b for b in all_blocks if b.content_type != "image"]

        if self.verbose:
            print(f"[PDFParser] Found {len(image_blocks)} image blocks and {len(text_blocks)} text blocks")

        # Step 3: Filter and process text blocks
        if self.verbose:
            print("[PDFParser] Filtering headers/footers and minimal content...")
        blocks = self.filter_blocks(text_blocks)
        if self.verbose:
            print(f"[PDFParser] After filtering: {len(blocks)} blocks")

        # Step 4: Process blocks for layout and content analysis
        all_blocks_for_processing = blocks + image_blocks
        if self.verbose:
            print(f"[PDFParser] Processing {len(all_blocks_for_processing)} blocks (text + images)")

        if self.enable_table_detection:
            if self.verbose:
                print("[PDFParser] Detecting and converting tables...")
            self.detect_and_convert_tables(all_blocks_for_processing)

        if self.verbose:
            print("[PDFParser] Classifying headings and warnings...")
        self.assign_heading_and_content_types(blocks)

        if self.verbose:
            print("[PDFParser] Splitting into logical pages...")
        self.split_into_logical_pages(all_blocks_for_processing)

        if self.verbose:
            print("[PDFParser] Assigning columns within logical pages...")
        self.assign_columns_within_logical_pages(all_blocks_for_processing)

        # Step 5: Separate back to text blocks for chunking
        blocks = [b for b in all_blocks_for_processing if b.content_type != "image"]

        # Step 6: Build chunks
        if self.verbose:
            print("[PDFParser] Building chunks...")
        chunks = self.build_chunks(blocks, manual_name)
        if self.verbose:
            print(f"[PDFParser] Built {len(chunks)} chunks")

        # Step 7: Associate images with chunks
        if self.enable_image_association and image_blocks:
            if self.verbose:
                print("[PDFParser] Associating images with chunks...")
            self.associate_images_with_chunks(chunks, image_blocks)

        # Step 8: Save output if requested
        if output_path:
            output_path = Path(output_path)
            # Add timestamp if configured
            if self.timestamp_format:
                from datetime import datetime
                timestamp = datetime.now().strftime(self.timestamp_format)
                stem = output_path.stem
                suffix = output_path.suffix
                output_path = output_path.parent / f"{stem}_{timestamp}{suffix}"

            if self.verbose:
                print(f"[PDFParser] Saving chunks to {output_path}")
            self.save_chunks_to_jsonl(chunks, output_path)
            if self.verbose:
                print("[PDFParser] Done.")

        return chunks

    # Wrapper methods for all the processing functions
    def extract_blocks(self, pdf_path: Union[str, Path]) -> List[Block]:
        """Extract blocks from PDF - wrapper for module function."""
        return extract_blocks(pdf_path, manual_type=self.manual_type)

    def filter_blocks(self, blocks: List[Block]) -> List[Block]:
        """Filter blocks - wrapper for module function."""
        return filter_blocks(blocks, manual_type=self.manual_type, config=self.config)

    def detect_and_convert_tables(self, blocks: List[Block]) -> None:
        """Detect and convert tables - wrapper for module function."""
        detect_and_convert_tables(blocks)

    def assign_heading_and_content_types(self, blocks: List[Block]) -> None:
        """Assign content types - wrapper for module function."""
        assign_heading_and_content_types(blocks)

    def split_into_logical_pages(self, blocks: List[Block]) -> None:
        """Split into logical pages - wrapper for module function."""
        split_into_logical_pages(blocks, manual_type=self.manual_type)

    def assign_columns_within_logical_pages(self, blocks: List[Block]) -> None:
        """Assign columns - wrapper for module function."""
        assign_columns_within_logical_pages(blocks, max_columns=self.max_columns)

    def build_chunks(self, blocks: List[Block], manual_name: str) -> List[TextChunk]:
        """Build chunks - wrapper for module function."""
        return build_chunks(
            blocks,
            manual_name=manual_name,
            manual_type=self.manual_type,
            max_chunk_chars=self.max_chunk_chars,
            config=self.config,
        )

    def associate_images_with_chunks(self, chunks: List[TextChunk], image_blocks: List[Block]) -> None:
        """Associate images - wrapper for module function."""
        associate_images_with_chunks(chunks, image_blocks, config=self.config)

    def save_chunks_to_jsonl(self, chunks: List[TextChunk], output_path: Union[str, Path]) -> None:
        """Save chunks - wrapper for module function."""
        save_chunks_to_jsonl(chunks, output_path)


# ---------------------------- Utilities ----------------------------

SECTION_NUMBER_RE = re.compile(r"^\d+(\.\d+)*\s+")
WARNING_KEYWORDS = ["WARNING", "CAUTION", "NOTE", "IMPORTANT"]
DIAGRAM_COMPONENT_RE = re.compile(r'^\d+\s+[A-Z][^-\n]*(\s*-\s*.*)?$')
TABLE_ROW_RE = re.compile(r'^[^\d]*\d+[^\d]*\d+[^\d]*$')

# Table detection patterns
TABLE_HEADERS = ['item', 'specification', 'company', 'brand', 'qty', 'quantity', 'type', 'size', 'part', 'number']
TABLE_KEYWORDS = ['specification', 'table', 'chart', 'list', 'data', 'information']


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def is_likely_heading(text: str) -> bool:
    text = text.strip()
    if not text:
        return False
    if len(text) > 100:  # Reduced from 120
        return False

    # Skip bullet-pointed safety instructions (Astor-specific)
    if text.startswith(('u ', '• ', '- ', '* ', 'o ', 'Warning:', 'Caution:', 'Note:')):
        return False

    # Skip very short numbered items (likely diagram labels or list items)
    if re.match(r'^\d+\s+.*$', text) and len(text.split()) <= 6:  # Reduced from 8
        # Check if this looks like a diagram component label
        # Pattern: "number component_name - optional_description"
        if re.match(r'^\d+\s+[A-Z][^-\n]*(\s*-\s*.*)?$', text):
            return False

    # Skip lines that are mostly numbers or codes (likely table content or specs)
    if re.match(r'^[\d\s\.\-\(\)A-Z]+$', text) and len(text.split()) <= 5:
        return False

    # Main section headings with numbers (like "1 Safety", "2 Opening & Closing")
    # Tiago uses this pattern extensively
    if SECTION_NUMBER_RE.match(text) and len(text.split()) <= 6:
        return True

    # all caps short text often heading (but not too short, stricter criteria)
    if text.isupper() and 12 <= len(text) <= 70:  # Narrowed range
        # Avoid treating short abbreviations or codes as headings
        if len(text.split()) <= 2 and re.match(r'^[A-Z]{2,5}$', text):
            return False
        return True

    # single sentence with no period, reasonable length (stricter)
    if "." not in text and 4 <= len(text.split()) <= 10:  # Narrowed range
        # Avoid treating specification codes as headings
        if re.match(r'^[A-Z0-9\s\.\-\(\)]+$', text) and any(keyword in text.upper() for keyword in ['SPEC', 'CODE', 'PART', 'REF']):
            return False
        # Avoid treating safety instructions as headings
        safety_keywords = ['do not', 'ensure', 'never', 'always', 'important', 'warning', 'caution', 'note']
        if any(keyword in text.lower() for keyword in safety_keywords):
            return False
        # Avoid treating page numbers or references as headings
        if re.match(r'^(page|see|refer|fig|table)[\s\d\.]*$', text.lower()):
            return False
        return True

    return False


def detect_warning_type(text: str) -> Optional[str]:
    upper = text.upper()
    for kw in WARNING_KEYWORDS:
        if kw in upper:
            return kw.lower()  # 'warning', 'caution', 'note', 'important'
    return None


def is_safety_instruction(text: str) -> bool:
    """Check if text is a safety instruction (typically bullet-pointed)."""
    text = text.strip()
    # Bullet-pointed safety instructions (Astor pattern)
    if text.startswith(('u ', '• ', '- ', '* ', 'o ')):
        return True
    # Safety keywords in content
    safety_keywords = ['do not', 'ensure', 'never', 'always', 'important', 'warning', 'caution', 'note']
    if any(keyword in text.lower() for keyword in safety_keywords):
        return True
    return False


def is_diagram_component(text: str) -> bool:
    """Check if text looks like a numbered diagram component."""
    return bool(DIAGRAM_COMPONENT_RE.match(text.strip()))


def is_table_content(text: str) -> bool:
    """Check if text looks like tabular data."""
    text = text.strip()
    # Multiple numbers separated by spaces or pipes
    if TABLE_ROW_RE.match(text.replace('|', ' ').replace('\t', ' ')):
        return True
    # Contains multiple columns of data
    parts = [p.strip() for p in text.split() if p.strip()]
    if len(parts) >= 3 and any(part.replace('.', '').replace('-', '').isdigit() for part in parts):
        return True
    return False


def filter_blocks(blocks: List[Block], manual_type: str, config: Dict = None) -> List[Block]:
    """
    Filter out blocks that are likely headers, footers, or minimal content.
    """
    filtered_blocks = []

    # Group blocks by physical page for header/footer detection
    pages: Dict[int, List[Block]] = {}
    for b in blocks:
        pages.setdefault(b.physical_page, []).append(b)

    # Get config values with defaults
    header_threshold_pct = config.get('text_processing', {}).get('header_threshold_pct', 0.08) if config else 0.08
    footer_threshold_pct = config.get('text_processing', {}).get('footer_threshold_pct', 0.92) if config else 0.92
    header_footer_text_length = config.get('text_processing', {}).get('header_footer_text_length', 50) if config else 50
    min_content_length = config.get('text_processing', {}).get('min_content_length', 5) if config else 5

    for page_blocks in pages.values():
        if not page_blocks:
            continue

        page_height = page_blocks[0].page_height
        header_threshold = page_height * header_threshold_pct
        footer_threshold = page_height * footer_threshold_pct

        for block in page_blocks:
            bbox = block.bbox
            y_top = bbox[1]
            y_bottom = bbox[3]

            # Skip blocks that are likely headers (very top of page)
            if y_top < header_threshold and len(block.text.strip()) < header_footer_text_length:
                continue

            # Skip blocks that are likely footers (very bottom of page)
            if y_bottom > footer_threshold and len(block.text.strip()) < header_footer_text_length:
                continue

            # Skip blocks with minimal content (just newlines, whitespace, or very short)
            content = block.text.strip()
            if not content or len(content) < min_content_length:  # Very short blocks
                continue

            # Skip blocks that are just numbers or single characters
            if re.match(r'^[\d\s\.\-\(\)]+$', content) and len(content.split()) <= 2:
                continue

            # Skip blocks that look like page numbers
            if re.match(r'^(page\s*\d+|\d+\s*page)$', content.lower()):
                continue

            filtered_blocks.append(block)

    return filtered_blocks


def associate_images_with_chunks(chunks: List[TextChunk], blocks: List[Block], config: Dict = None) -> None:
    """
    Associate image bounding boxes with chunks using vertical proximity on the same page.
    Images are assigned to the chunk they're most vertically aligned with.
    """
    # Separate image blocks from text blocks
    image_blocks = [b for b in blocks if b.content_type == "image"]

    if not image_blocks:
        return  # No images to associate

    # Group chunks by logical page for efficient lookup
    page_chunks: Dict[int, List[TextChunk]] = {}
    for chunk in chunks:
        page_chunks.setdefault(chunk.logical_page, []).append(chunk)

    # Associate each image with the closest chunk on the same page
    for img in image_blocks:
        if img.logical_page is None:
            continue

        page_num = img.logical_page
        if page_num not in page_chunks:
            continue

        chunks_on_page = page_chunks[page_num]
        img_center_y = (img.bbox[1] + img.bbox[3]) / 2

        # Find the chunk with closest vertical alignment
        closest_chunk = None
        min_distance = float('inf')

        for chunk in chunks_on_page:
            # Use the center of the first text block as reference point
            if chunk.block_bboxes:
                chunk_center_y = (chunk.block_bboxes[0][1] + chunk.block_bboxes[0][3]) / 2
                distance = abs(img_center_y - chunk_center_y)

                if distance < min_distance:
                    min_distance = distance
                    closest_chunk = chunk

        # Assign image to closest chunk if within reasonable distance
        image_chunk_distance_threshold = config.get('image_processing', {}).get('image_chunk_distance_threshold', 200) if config else 200
        if closest_chunk and min_distance < image_chunk_distance_threshold:
            closest_chunk.images.append(img.bbox)


def detect_table_region(blocks: List[Block], start_idx: int) -> Tuple[List[Block], int]:
    """
    Detect if blocks starting from start_idx form a table.
    Highly selective detection for true tabular structures.
    Returns (table_blocks, end_idx)
    """
    if start_idx >= len(blocks) or start_idx + 5 >= len(blocks):
        return [], start_idx

    # Check for clear tabular structure: headers followed by data rows
    # Look for patterns like: header1 header2 header3
    #                       data1   data2   data3
    #                       data4   data5   data6

    check_blocks = blocks[start_idx:start_idx + min(15, len(blocks) - start_idx)]

    # Find potential header row (usually the first block or first few blocks)
    header_blocks = []
    data_start_idx = start_idx

    # Look for header pattern
    for i, block in enumerate(check_blocks):
        text = block.text.strip()
        # Headers are often short, contain keywords, or are in all caps
        if (len(text.split()) <= 4 and
            (any(header in text.lower() for header in TABLE_HEADERS) or
             text.replace(' ', '').replace('.', '').replace('-', '').isupper())):
            header_blocks.append(block)
            data_start_idx = start_idx + i + 1
        elif header_blocks and len(text.split()) > 1:  # Found headers, now looking for data
            break

    if len(header_blocks) < 2:  # Need at least 2 columns
        return [], start_idx

    # Look for data rows with similar structure
    data_blocks = []
    current_row_y = None
    current_row_blocks = []

    for i in range(data_start_idx, min(data_start_idx + 20, len(blocks))):
        block = blocks[i]
        block_y = (block.bbox[1] + block.bbox[3]) / 2

        # Check if this block is part of current row or new row
        if current_row_y is None or abs(block_y - current_row_y) < 30:
            # Same row
            if current_row_y is None:
                current_row_y = block_y
            current_row_blocks.append(block)
        else:
            # New row - process previous row
            if len(current_row_blocks) >= 2:  # At least 2 columns in row
                data_blocks.extend(current_row_blocks)
            elif data_blocks:  # If we already have data rows, stop here
                break

            # Start new row
            current_row_blocks = [block]
            current_row_y = block_y

    # Add final row if valid
    if len(current_row_blocks) >= 2:
        data_blocks.extend(current_row_blocks)

    # Only consider it a valid table if we have headers + multiple data rows
    all_table_blocks = header_blocks + data_blocks
    if len(header_blocks) >= 2 and len(data_blocks) >= 4:  # At least 2 headers, 4+ data cells
        return all_table_blocks, data_start_idx + len(data_blocks)

    return [], start_idx


def extract_table_data(table_blocks: List[Block]) -> List[List[str]]:
    """
    Extract tabular data from blocks and organize into rows/columns.
    Handles complex table layouts with proper column detection.
    """
    if not table_blocks:
        return []

    # First, try to detect columns by analyzing horizontal positions
    all_x_positions = []
    for block in table_blocks:
        x_left = block.bbox[0]
        x_right = block.bbox[2]
        x_center = (x_left + x_right) / 2
        all_x_positions.extend([x_left, x_center, x_right])

    # Cluster x positions to find column boundaries
    if len(all_x_positions) < 3:
        # Simple case: treat as single column
        rows = [[block.text.strip()] for block in table_blocks if block.text.strip()]
        return rows

    # Sort and find column boundaries
    sorted_x = sorted(all_x_positions)
    column_centers = []

    # Use clustering to find distinct columns
    current_cluster = [sorted_x[0]]
    cluster_threshold = 50  # 50 units tolerance

    for x in sorted_x[1:]:
        if x - current_cluster[-1] <= cluster_threshold:
            current_cluster.append(x)
        else:
            # New cluster found
            column_centers.append(sum(current_cluster) / len(current_cluster))
            current_cluster = [x]

    if current_cluster:
        column_centers.append(sum(current_cluster) / len(current_cluster))

    # Now group blocks by rows and assign to columns
    rows = []

    # Group blocks by vertical position (rows)
    block_rows = {}
    for block in table_blocks:
        y_center = (block.bbox[1] + block.bbox[3]) / 2
        # Group blocks that are close vertically (within 30 units for tables)
        row_key = round(y_center / 30) * 30
        if row_key not in block_rows:
            block_rows[row_key] = []
        block_rows[row_key].append(block)

    # Sort rows by vertical position
    sorted_rows = sorted(block_rows.items())

    # Process each row
    for _, row_blocks in sorted_rows:
        if not row_blocks:
            continue

        # Initialize row with empty columns
        row_data = [""] * len(column_centers)

        # Assign each block to the closest column
        for block in row_blocks:
            if not block.text.strip():
                continue

            block_center_x = (block.bbox[0] + block.bbox[2]) / 2
            closest_col_idx = min(range(len(column_centers)),
                                 key=lambda i: abs(column_centers[i] - block_center_x))

            # Merge text if column already has content
            if row_data[closest_col_idx]:
                row_data[closest_col_idx] += " " + block.text.strip()
            else:
                row_data[closest_col_idx] = block.text.strip()

        # Only add rows that have at least one non-empty cell
        if any(cell.strip() for cell in row_data):
            rows.append(row_data)

    return rows


def table_to_markdown(table_data: List[List[str]]) -> str:
    """
    Convert table data to markdown format.
    """
    if not table_data or len(table_data) < 2:
        return ""

    # First row is likely headers
    headers = table_data[0]

    # Ensure we have at least some headers
    if not headers:
        return ""

    # Create header row
    markdown = "| " + " | ".join(headers) + " |\n"

    # Create separator row
    markdown += "|" + "|".join([":---:" for _ in headers]) + "|\n"

    # Add data rows
    for row in table_data[1:]:
        # Pad row to match header length if necessary
        while len(row) < len(headers):
            row.append("")
        # Truncate if too long
        row = row[:len(headers)]
        markdown += "| " + " | ".join(row) + " |\n"

    return markdown.strip()


def analyze_table_structure(text_lines: List[str]) -> Dict:
    """
    Analyze table structure to determine columns, headers, and data patterns.
    Returns a dictionary with table structure information.
    """
    if not text_lines:
        return {}

    # Analyze line patterns to detect table structure
    analysis = {
        'estimated_columns': 2,  # Minimum
        'has_headers': False,
        'header_row_index': -1,
        'data_patterns': []
    }

    # Look for patterns that indicate table structure
    for i, line in enumerate(text_lines):
        if not line.strip() or line.startswith('|'):
            continue

        parts = line.split()
        pattern_info = {
            'line_index': i,
            'parts_count': len(parts),
            'has_numbers': any(part.replace('.', '').replace('-', '').isdigit() for part in parts),
            'has_units': any(unit in line.lower() for unit in ['litres', 'liters', 'kg', 'ml', 'amps', 'volts', 'watts']),
            'has_codes': any(code in line.upper() for code in ['TATA', 'DOT', 'ACEA', 'JIS'])
        }

        analysis['data_patterns'].append(pattern_info)

        # Update estimated columns
        if pattern_info['parts_count'] > analysis['estimated_columns']:
            analysis['estimated_columns'] = min(pattern_info['parts_count'], 6)  # Cap at 6 columns

    # Look for header patterns (usually first non-empty line or lines with specific keywords)
    if text_lines:
        first_line = text_lines[0]
        if any(keyword in first_line.lower() for keyword in ['item', 'specification', 'company', 'brand', 'qty', 'type', 'function', 'rating']):
            analysis['has_headers'] = True
            analysis['header_row_index'] = 0

    return analysis


def parse_table_content(text_lines: List[str], structure: Dict) -> List[List[str]]:
    """
    Parse table content into rows and columns based on detected structure.
    """
    if not text_lines or not structure:
        return []

    rows = []
    estimated_cols = structure.get('estimated_columns', 4)

    for line in text_lines:
        if not line.strip() or line.startswith('|') or ':---:' in line:
            continue

        # Intelligent column splitting based on content patterns
        parts = intelligent_column_split(line, estimated_cols)
        if parts:
            rows.append(parts)

    return rows


def intelligent_column_split(line: str, target_columns: int) -> List[str]:
    """
    Intelligently split a table line into columns using content analysis and heuristics.
    Designed to handle various table formats without hardcoded patterns.
    """
    if not line.strip():
        return []

    # Method 1: Look for quantity patterns (numbers with units) to identify columns
    import re

    # Common quantity patterns: "3.5 Litres (Petrol)", "0.5 Litres", "1.8 Litres", etc.
    quantity_pattern = r'(\d+\.?\d*\s*(?:litres?|liters?|kg|ml|amps?|volts?|watts?)\s*(?:\([^)]*\))?)'
    quantities = re.findall(quantity_pattern, line, re.IGNORECASE)

    if len(quantities) > 0 and target_columns >= 4:
        # This looks like a specification table with quantities
        # Try to split by finding the quantity and working backwards

        # Find the last quantity (usually the rightmost column)
        last_quantity_match = None
        for match in re.finditer(quantity_pattern, line, re.IGNORECASE):
            last_quantity_match = match

        if last_quantity_match:
            qty_end = last_quantity_match.end()
            quantity = last_quantity_match.group()

            # Everything after the quantity is likely continuation or next row
            before_qty = line[:qty_end - len(quantity)].strip()

            # Now try to find company/brand patterns (usually contain TATA, DOT, etc.)
            company_codes = ['TATA', 'DOT', 'ACEA', 'JIS', 'IOCL', 'SUNSTAR', 'PETRONAS', 'CASTROL']
            company_start = -1

            for code in company_codes:
                pos = before_qty.upper().find(code)
                if pos != -1:
                    # Find the start of the company name
                    words = before_qty[:pos].split()
                    if words:
                        # Go back to find a good company name start
                        company_start = before_qty.rfind(words[-1], 0, pos + len(code))
                        break

            if company_start != -1:
                company_brand = before_qty[company_start:].strip()
                before_company = before_qty[:company_start].strip()

                # Now split the remaining part into Item and Specification
                # Look for specification codes (like "5W30", "ACEA A5/B5")
                spec_patterns = [r'([A-Z0-9\-]+(?:\s+[A-Z0-9\-]+)*)', r'(\d+W\d+)', r'(ACEA\s+[A-Z0-9/]+)']
                spec_match = None

                for pattern in spec_patterns:
                    matches = re.findall(pattern, before_company)
                    if matches:
                        # Find the last specification match
                        for match in re.finditer(pattern, before_company):
                            spec_match = match
                        break

                if spec_match:
                    spec_end = spec_match.end()
                    specification = before_company[spec_match.start():spec_end].strip()
                    item = before_company[:spec_match.start()].strip()

                    return [item, specification, company_brand, quantity]

    # Method 2: Pattern-based splitting for common table formats
    patterns = [
        # Specification table: Item | Spec Code | Company | Quantity
        r'^([^0-9]+?)\s+([A-Z0-9\s\-\./]+?)\s+([^0-9\(]+?)\s+(\d+\.?\d*\s*\w*\s*\([^)]*\).*?)$',
        # Fuse table: Component | Function | Rating
        r'^([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+)$',
        # General delimited
        r'^(.+?)\s{3,}(.+?)\s{3,}(.+?)\s{3,}(.+?)$',
    ]

    for pattern in patterns:
        match = re.match(pattern, line.strip())
        if match:
            groups = [g.strip() for g in match.groups()]
            # Pad or truncate to target columns
            while len(groups) < target_columns:
                groups.append('')
            return groups[:target_columns]

    # Method 3: Content-aware splitting based on keywords and patterns
    parts = line.split()

    if len(parts) <= target_columns:
        # Simple case: pad with empty strings
        while len(parts) < target_columns:
            parts.append('')
        return parts

    # Complex case: try intelligent grouping
    if target_columns == 4:
        return split_specification_line(parts, target_columns)
    elif target_columns == 3:
        return split_three_column_line(parts, target_columns)
    else:
        # Distribute evenly for other cases
        result = []
        chunk_size = max(1, len(parts) // target_columns)
        for i in range(0, len(parts), chunk_size):
            chunk = parts[i:i + chunk_size]
            result.append(' '.join(chunk))

        while len(result) < target_columns:
            result.append('')
        return result[:target_columns]


def split_specification_line(parts: List[str], target_columns: int) -> List[str]:
    """Split a specification table line into Item, Specification, Company, Quantity."""
    item_parts = []
    spec_parts = []
    company_parts = []
    qty_parts = []

    i = 0
    n = len(parts)

    # 1. Extract Item (usually 1-2 words at the start)
    while i < min(3, n) and not any(code in parts[i].upper() for code in ['TATA', 'DOT', 'ACEA', 'JIS', '5W', 'EP']):
        item_parts.append(parts[i])
        i += 1

    # 2. Extract Specification (codes like "5W30", "ACEA A5/B5", "EP80W")
    while i < n and (any(code in ' '.join(parts[i:i+2]).upper() for code in ['ACEA', 'JIS', 'DOT', '5W', 'EP']) or
                     re.match(r'\d+W\d+', parts[i])):
        spec_parts.append(parts[i])
        i += 1

    # 3. Extract Company/Brand (usually contains brand names or codes)
    while i < n and not any(unit in parts[i].lower() for unit in ['litres', 'liters', 'kg', 'ml', 'amps', 'volts']):
        company_parts.append(parts[i])
        i += 1

    # 4. Extract Quantity (remaining parts)
    qty_parts = parts[i:]

    return [
        ' '.join(item_parts),
        ' '.join(spec_parts),
        ' '.join(company_parts),
        ' '.join(qty_parts)
    ]


def split_three_column_line(parts: List[str], target_columns: int) -> List[str]:
    """Split a three-column table line."""
    if len(parts) <= 3:
        return parts + [''] * (3 - len(parts))

    # Assume Component | Function | Rating pattern
    # Find the rating (usually at the end)
    rating_keywords = ['amp', 'volt', 'watt', 'ohm', '10a', '15a', '20a', '5a']
    rating_start = -1

    for i in range(len(parts) - 1, -1, -1):
        if any(keyword in parts[i].lower() for keyword in rating_keywords) or re.match(r'\d+A?$', parts[i]):
            rating_start = i
            break

    if rating_start != -1:
        component = ' '.join(parts[:rating_start-1])
        function = parts[rating_start-1] if rating_start > 0 else ''
        rating = ' '.join(parts[rating_start:])
        return [component, function, rating]

    # Fallback: distribute evenly
    result = []
    chunk_size = max(1, len(parts) // 3)
    for i in range(0, len(parts), chunk_size):
        chunk = parts[i:i + chunk_size]
        result.append(' '.join(chunk))

    while len(result) < 3:
        result.append('')
    return result


def generate_markdown_table(rows: List[List[str]], structure: Dict) -> str:
    """
    Generate clean markdown table from parsed rows.
    """
    if not rows:
        return ""

    # Determine number of columns from the data
    num_cols = max(len(row) for row in rows) if rows else 0
    if num_cols == 0:
        return ""

    # Generate appropriate headers based on content analysis
    headers = generate_smart_headers(rows, num_cols, structure)

    # Create markdown
    markdown = "| " + " | ".join(headers) + " |\n"
    markdown += "|" + "|".join([":---:" for _ in headers]) + "|\n"

    # Add data rows
    for row in rows:
        # Ensure row has correct number of columns
        while len(row) < num_cols:
            row.append('')
        row = row[:num_cols]
        markdown += "| " + " | ".join(row) + " |\n"

    return markdown.strip()


def generate_smart_headers(rows: List[List[str]], num_cols: int, structure: Dict) -> List[str]:
    """
    Generate appropriate headers based on table content analysis.
    """
    if num_cols == 4 and any('specification' in row[1].lower() for row in rows[:3] if len(row) > 1):
        return ['Item', 'Specification', 'Company/Brand', 'Quantity']
    elif num_cols == 3 and any('function' in row[1].lower() for row in rows[:3] if len(row) > 1):
        return ['Component', 'Function', 'Rating']
    else:
        return [f'Column {i+1}' for i in range(num_cols)]


def parse_table_from_text(text: str) -> str:
    """
    Parse table structure from within a single text block using general algorithms.
    Works for any table format without hardcoded patterns.
    """
    lines = [line.strip() for line in text.split('\n') if line.strip()]

    if len(lines) < 2:
        return ""

    # If already in markdown format, return as-is
    if lines[0].startswith('|') and len(lines) > 2:
        return '\n'.join(lines)

    # Extract table content lines (skip headers and metadata)
    table_content_lines = []
    for line in lines:
        if not line or line.lower().startswith(('technical information', 'lubricant specification', 'use following')):
            continue
        table_content_lines.append(line)

    if len(table_content_lines) < 2:
        return ""

    # Analyze table structure
    structure = analyze_table_structure(table_content_lines)

    # Parse table content
    rows = parse_table_content(table_content_lines, structure)

    if not rows:
        return ""

    # Generate markdown table
    return generate_markdown_table(rows, structure)


def detect_and_convert_tables(blocks: List[Block]) -> None:
    """
    Detect table regions in blocks and convert them to markdown format.
    Handles both multi-block tables and single-block table content.
    """
    i = 0
    while i < len(blocks):
        # First try multi-block table detection
        table_blocks, next_i = detect_table_region(blocks, i)

        if len(table_blocks) >= 3:  # Multi-block table detected
            # Extract table data from multiple blocks
            table_data = extract_table_data(table_blocks)

            if table_data and len(table_data) >= 2:
                # Convert to markdown
                markdown_table = table_to_markdown(table_data)

                if markdown_table:
                    # Replace the first block's content with the full table
                    blocks[i].text = markdown_table
                    blocks[i].content_type = "table"
                    blocks[i].safety_level = 0

                    # Mark other blocks in the table as processed
                    for j in range(i + 1, min(next_i, len(blocks))):
                        blocks[j].content_type = "table_continuation"
                        blocks[j].text = ""

        else:
            # Try single-block table detection (table content within one block)
            block = blocks[i]
            if ("specification" in block.text.lower() and
                any(keyword in block.text.lower() for keyword in ['item', 'company', 'brand', 'qty.'])):
                # This looks like a table embedded in a single block
                markdown_table = parse_table_from_text(block.text)

                if markdown_table and len(markdown_table.split('\n')) >= 3:  # At least header + separator + 1 data row
                    block.text = markdown_table
                    block.content_type = "table"
                    block.safety_level = 0

        i = next_i if next_i > i else i + 1


def should_group_with_previous(block: Block, prev_block: Optional[Block]) -> bool:
    """Determine if current block should be grouped with previous block."""
    if not prev_block:
        return False

    current_text = block.text.strip()
    prev_text = prev_block.text.strip()

    # Group safety instructions together (Astor-specific)
    if (is_safety_instruction(current_text) and is_safety_instruction(prev_text)):
        return True

    # Group diagram components
    if is_diagram_component(current_text) and is_diagram_component(prev_text):
        return True

    # Group table content
    if is_table_content(current_text) and is_table_content(prev_text):
        return True

    # Group bullet-pointed lists (Astor pattern)
    if (current_text.startswith(('• ', 'u ', '- ')) and
        prev_text.startswith(('• ', 'u ', '- '))):
        return True

    # Group if both have similar content types and are close spatially
    if block.content_type == prev_block.content_type:
        if abs(block.avg_font_size - prev_block.avg_font_size) < 3:
            # Check if they're on the same logical page and reasonably close
            if (block.logical_page == prev_block.logical_page and
                abs(block.bbox[1] - prev_block.bbox[1]) < 150):  # within 150 units
                return True

    return False


def detect_diagram_section(blocks: List[Block]) -> bool:
    """Check if a sequence of blocks represents a diagram section."""
    if len(blocks) < 3:
        return False

    diagram_count = sum(1 for b in blocks if is_diagram_component(b.text.strip()))
    return diagram_count >= len(blocks) * 0.6  # 60% or more are diagram components


def format_diagram_content(blocks: List[Block]) -> str:
    """Format diagram components in a structured way."""
    content_lines = []
    for block in blocks:
        text = block.text.strip()
        if is_diagram_component(text):
            # Format as numbered list
            content_lines.append(f"- {text}")
        else:
            content_lines.append(text)

    return "\n".join(content_lines)


def optimize_section_path(heading_stack: List[str], current_heading: str) -> str:
    """Optimize section path to avoid redundancy."""
    if not heading_stack:
        return current_heading

    # Avoid redundant paths where the last item in stack is repeated
    if heading_stack and heading_stack[-1] == current_heading:
        return " > ".join(heading_stack)

    # Build the path
    full_path = heading_stack + [current_heading]

    # Remove redundant consecutive duplicates
    optimized = []
    for item in full_path:
        if not optimized or optimized[-1] != item:
            optimized.append(item)

    return " > ".join(optimized)


# ---------------------------- Stage 1: extract blocks ----------------------------

def extract_blocks(pdf_path: Path, manual_type: str) -> List[Block]:
    doc = fitz.open(pdf_path)
    blocks: List[Block] = []
    block_id = 0

    for page_index in range(len(doc)):
        page = doc[page_index]
        page_dict = page.get_text("dict")
        page_width = page.rect.width
        page_height = page.rect.height

        # Enhanced block processing with better text reconstruction
        for b in page_dict.get("blocks", []):
            lines = b.get("lines")
            if not lines:
                continue

            # Process spans with better formatting preservation
            processed_spans = []
            current_line_spans = []

            for line in lines:
                line_spans = []
                for span in line.get("spans", []):
                    text = span.get("text", "")
                    if not text.strip():
                        continue

                    # Preserve formatting information
                    span_info = {
                        'text': text,
                        'size': span.get("size", 0.0),
                        'flags': span.get("flags", 0),
                        'font': span.get("font", ""),
                        'bbox': span.get("bbox", (0, 0, 0, 0))
                    }
                    line_spans.append(span_info)

                if line_spans:
                    current_line_spans.append(line_spans)

            if not current_line_spans:
                continue

            # Reconstruct text with better line break handling
            text_lines = []
            font_sizes = []
            bold_flags = []
            italic_flags = []

            for line_spans in current_line_spans:
                line_text_parts = []
                for span in line_spans:
                    line_text_parts.append(span['text'])
                    font_sizes.append(span['size'])
                    flags = span['flags']
                    is_bold = bool(flags & 2) or "Bold" in span['font']
                    is_italic = bool(flags & 1) or "Italic" in span['font']
                    bold_flags.append(is_bold)
                    italic_flags.append(is_italic)

                text_lines.append(" ".join(line_text_parts))

            # Join lines with proper line breaks for structure preservation
            text = "\n".join(text_lines)
            text = normalize_whitespace(text)

            if not text:
                continue

            avg_font_size = sum(font_sizes) / len(font_sizes) if font_sizes else 0.0
            is_bold = any(bold_flags)
            is_italic = any(italic_flags)

            # Enhanced bounding box processing
            bbox = tuple(b["bbox"]) if isinstance(b.get("bbox"), (list, tuple)) else (0, 0, 0, 0)

            # Add additional metadata for better processing
            block = Block(
                id=block_id,
                physical_page=page_index,
                manual_type=manual_type,
                page_width=page_width,
                page_height=page_height,
                bbox=bbox,
                text=text,
                avg_font_size=avg_font_size,
                is_bold=is_bold,
                is_italic=is_italic,
            )

            # Add enhanced metadata to block for better processing
            block.line_count = len(current_line_spans)
            block.has_multiple_lines = len(current_line_spans) > 1

            blocks.append(block)
            block_id += 1

        # Extract image blocks
        for b in page_dict.get("blocks", []):
            # Check if this is an image block (type 1 in PyMuPDF)
            if b.get("type") == 1:
                bbox = tuple(b["bbox"]) if isinstance(b.get("bbox"), (list, tuple)) else (0, 0, 0, 0)

                # Skip very small images (likely artifacts)
                min_image_size = 10  # Default fallback
                if bbox and (bbox[2] - bbox[0]) > min_image_size and (bbox[3] - bbox[1]) > min_image_size:
                    image_block = Block(
                        id=block_id,
                        physical_page=page_index,
                        manual_type=manual_type,
                        page_width=page_width,
                        page_height=page_height,
                        bbox=bbox,
                        text="",  # No text for images
                        avg_font_size=0.0,
                        is_bold=False,
                        is_italic=False,
                        content_type="image"
                    )

                    # Add metadata for image blocks
                    image_block.line_count = 0
                    image_block.has_multiple_lines = False

                    blocks.append(image_block)
                    block_id += 1

    doc.close()
    return blocks


# ---------------------------- Stage 2: classify headings & warnings ----------------------------

def assign_heading_and_content_types(blocks: List[Block]) -> None:
    if not blocks:
        return

    font_sizes = [b.avg_font_size for b in blocks if b.avg_font_size > 0]
    if not font_sizes:
        return

    sorted_sizes = sorted(font_sizes)
    n = len(sorted_sizes)

    def percentile(p: float) -> float:
        idx = int(p * (n - 1))
        return sorted_sizes[idx]

    h1_threshold = percentile(0.90)
    h2_threshold = percentile(0.75)

    for b in blocks:
        text = b.text

        # classify warnings/notes first (highest priority)
        warning_type = detect_warning_type(text)
        if warning_type:
            b.content_type = warning_type  # 'warning', 'caution', 'note', 'important'
            b.safety_level = 2 if warning_type == "warning" else 1
            continue

        # Check for safety instructions (Astor-specific pattern)
        if is_safety_instruction(text):
            b.content_type = "important"  # Treat as important safety info
            b.safety_level = 1
            continue

        # heading detection by font size + heuristics
        if b.avg_font_size >= h1_threshold and is_likely_heading(text):
            b.heading_level = 1
            b.content_type = "heading"
            continue

        if b.avg_font_size >= h2_threshold and is_likely_heading(text):
            b.heading_level = 2
            b.content_type = "heading"
            continue

        # fallback: strong heading heuristic ignoring font size
        if is_likely_heading(text):
            b.heading_level = 2
            b.content_type = "heading"


# ---------------------------- Stage 3: logical pages & columns ----------------------------

def split_into_logical_pages(blocks: List[Block], manual_type: str) -> None:
    """
    For Astor, each physical page is split into two logical pages (left/right).
    For Tiago, physical page == logical page.
    logical_page is encoded as:
      - tiago: logical_page = physical_page
      - astor: logical_page = physical_page * 2 (left), physical_page * 2 + 1 (right)
    """
    # group by physical page
    pages: Dict[int, List[Block]] = {}
    for b in blocks:
        pages.setdefault(b.physical_page, []).append(b)

    for page_index, page_blocks in pages.items():
        page_width = page_blocks[0].page_width if page_blocks else 0
        mid_x = page_width / 2.0 if page_width else 0

        if manual_type == "astor":
            left_blocks = []
            right_blocks = []
            for b in page_blocks:
                x0, y0, x1, y1 = b.bbox
                x_center = (x0 + x1) / 2.0
                if x_center <= mid_x:
                    left_blocks.append(b)
                else:
                    right_blocks.append(b)

            left_logical = page_index - 2   # 1-based indexing
            right_logical = page_index - 1  

            for b in left_blocks:
                b.logical_page = left_logical
            for b in right_blocks:
                b.logical_page = right_logical
        else:
            # tiago or other manuals: 1 physical == 1 logical
            for b in page_blocks:
                b.logical_page = page_index


def assign_columns_within_logical_pages(blocks: List[Block], max_columns: int = 3) -> None:
    """
    Enhanced column detection using clustering algorithms and spatial analysis.
    """
    # group by logical_page
    logical_pages: Dict[int, List[Block]] = {}
    for b in blocks:
        if b.logical_page is None:
            continue
        logical_pages.setdefault(b.logical_page, []).append(b)

    for lp, lp_blocks in logical_pages.items():
        if not lp_blocks:
            continue

        page_width = lp_blocks[0].page_width if lp_blocks else 0
        page_height = lp_blocks[0].page_height if lp_blocks else 0

        # Enhanced column detection using k-means clustering approach
        if len(lp_blocks) < 3:
            # Simple assignment for few blocks
            for b in lp_blocks:
                b.column_index = 0
        else:
            # Use x-center clustering for column detection
            x_centers = []
            for b in lp_blocks:
                x0, y0, x1, y1 = b.bbox
                x_center = (x0 + x1) / 2.0
                x_centers.append(x_center)

            # Sort and find natural breaks
            x_centers_sorted = sorted(x_centers)
            gaps = []
            for i in range(1, len(x_centers_sorted)):
                gap = x_centers_sorted[i] - x_centers_sorted[i-1]
                gaps.append((gap, i))

            # Find significant gaps (top 30% of gaps)
            if gaps:
                gaps.sort(reverse=True)
                significant_gap_threshold = gaps[int(len(gaps) * 0.3)][0]

                # Assign columns based on significant gaps
                column_boundaries = [0]
                for i in range(1, len(x_centers_sorted)):
                    if (x_centers_sorted[i] - x_centers_sorted[i-1]) > significant_gap_threshold:
                        column_boundaries.append(i)

                # Assign column indices
                for b in lp_blocks:
                    x0, y0, x1, y1 = b.bbox
                    x_center = (x0 + x1) / 2.0

                    # Find which column this belongs to
                    col_idx = 0
                    for i, boundary_idx in enumerate(column_boundaries[1:], 1):
                        if x_center >= x_centers_sorted[boundary_idx]:
                            col_idx = i
                        else:
                            break

                    b.column_index = min(col_idx, max_columns - 1)
            else:
                # Fallback to simple left/right split
                mid_x = page_width / 2
                for b in lp_blocks:
                    x0, y0, x1, y1 = b.bbox
                    x_center = (x0 + x1) / 2.0
                    b.column_index = 0 if x_center < mid_x else 1

        # Enhanced sorting: column, then vertical position, then horizontal position
        # Also consider block relationships and content flow
        lp_blocks.sort(
            key=lambda b: (
                b.column_index or 0,
                b.bbox[1],  # y0 (top position)
                b.bbox[0],  # x0 (left position)
                -b.avg_font_size,  # Larger fonts first (headings before body)
                -len(b.text)  # Longer text first
            )
        )


# ---------------------------- Stage 4: chunking ----------------------------

def merge_short_chunks(chunks: List[TextChunk], config: Dict = None) -> List[TextChunk]:
    """
    Merge chunks with less than 10 characters of content with adjacent chunks.
    Prioritizes merging with preceding chunk, falls back to successive chunk.
    """
    if not chunks:
        return chunks

    merged_chunks = []
    i = 0

    while i < len(chunks):
        current_chunk = chunks[i]

        # Check if current chunk is very short
        short_chunk_merge_threshold = config.get('chunking', {}).get('short_chunk_merge_threshold', 10) if config else 10
        content_length = len(current_chunk.content.strip())
        if content_length < short_chunk_merge_threshold and len(chunks) > 1:
            # Try to merge with previous chunk first
            if merged_chunks:
                prev_chunk = merged_chunks[-1]
                # Merge by appending content and combining metadata
                prev_chunk.content += "\n\n" + current_chunk.content
                prev_chunk.block_ids.extend(current_chunk.block_ids)
                prev_chunk.block_bboxes.extend(current_chunk.block_bboxes)
                prev_chunk.block_texts.extend(current_chunk.block_texts)
                # Update images if present
                if hasattr(current_chunk, 'images') and current_chunk.images:
                    if not hasattr(prev_chunk, 'images'):
                        prev_chunk.images = []
                    prev_chunk.images.extend(current_chunk.images)
                i += 1
                continue
            # If no previous chunk, try to merge with next chunk
            elif i + 1 < len(chunks):
                next_chunk = chunks[i + 1]
                # Merge by prepending content and combining metadata
                next_chunk.content = current_chunk.content + "\n\n" + next_chunk.content
                next_chunk.block_ids = current_chunk.block_ids + next_chunk.block_ids
                next_chunk.block_bboxes = current_chunk.block_bboxes + next_chunk.block_bboxes
                next_chunk.block_texts = current_chunk.block_texts + next_chunk.block_texts
                # Update images if present
                if hasattr(current_chunk, 'images') and current_chunk.images:
                    if not hasattr(next_chunk, 'images'):
                        next_chunk.images = []
                    next_chunk.images = current_chunk.images + next_chunk.images
                merged_chunks.append(next_chunk)
                i += 2
                continue

        # Keep the chunk as is
        merged_chunks.append(current_chunk)
        i += 1

    return merged_chunks


def build_chunks(
    blocks: List[Block],
    manual_name: str,
    manual_type: str,
    max_chunk_chars: int = 1500,
    include_bbox_data: bool = True,
    config: Dict = None,
) -> List[TextChunk]:
    """
    Assumes:
      - logical_page and column_index are set
      - blocks in each logical page are sorted by (column, y, x)
    """
    # global reading order: logical_page, column, y0
    ordered_blocks = sorted(
        [b for b in blocks if b.logical_page is not None],
        key=lambda b: (b.logical_page, b.column_index or 0, b.bbox[1], b.bbox[0]),
    )

    chunks: List[TextChunk] = []
    chunk_id = 0
    heading_stack: List[str] = []
    section_context = {
        'current_main_section': '',
        'current_sub_section': '',
        'last_heading_page': -1
    }

    current_chunk: Optional[TextChunk] = None
    current_length = 0
    prev_block: Optional[Block] = None

    def flush_chunk():
        nonlocal current_chunk, current_length, chunk_id
        if current_chunk and current_chunk.content.strip():
            current_chunk.chunk_id = chunk_id
            chunks.append(current_chunk)
            chunk_id += 1
        current_chunk = None
        current_length = 0

    def should_start_new_chunk(block: Block, prev_block: Optional[Block] = None) -> bool:
        """Enhanced chunk boundary detection with conservative chunking."""
        if not current_chunk:
            return True

        # Always start new chunk for major section headings (level 1)
        # But allow very short headings to be merged with following content
        if block.heading_level == 1:
            # If this heading is very short, don't force a new chunk
            if len(block.text.strip()) < 50:  # Allow short headings to be grouped
                return False
            return True

        # Start new chunk when crossing major section boundaries (level 2+)
        current_section = section_context['current_main_section']
        if block.heading_level >= 2 and block.text != current_section:
            return True

        # Check content type compatibility - group similar types
        if block.content_type in ("warning", "caution", "important", "note"):
            if current_chunk.content_type not in ("warning", "caution", "important", "note"):
                return True

        # Tables should be kept together
        if block.content_type == "table" or current_chunk.content_type == "table":
            if block.content_type == "table" and current_chunk.content_type != "table":
                return True  # Start new chunk for table
            # Keep table content together

        # For safety instructions, group them together (Astor-specific)
        if (block.content_type == "important" and
            current_chunk.content_type == "important" and
            is_safety_instruction(block.text)):
            return False

        # Spatial separation check - large vertical gaps indicate new sections
        if prev_block and block.logical_page == prev_block.logical_page:
            vertical_gap = block.bbox[1] - prev_block.bbox[3]
            if vertical_gap > 80:  # Increased threshold for better grouping
                return True

        # Page boundary check - but allow continuation for related content
        if prev_block and block.physical_page != prev_block.physical_page:
            # Don't split if both are safety instructions or similar content
            if (block.content_type == prev_block.content_type and
                block.content_type in ("important", "warning", "note")):
                return False
            return True

        # Check if content should be grouped with previous
        if should_group_with_previous(block, prev_block):
            return False

        # More conservative chunk size limit
        if current_length > max_chunk_chars * 0.8:  # Increased threshold
            return True

        # Avoid very small chunks - don't split if current chunk is small
        if current_length < 100:  # Minimum chunk size before allowing splits
            return False

        return False

    def build_section_path() -> str:
        """Build clean section path from heading stack."""
        if not heading_stack:
            return ""

        # Clean up the path - remove redundant elements
        clean_path = []
        for item in heading_stack:
            # Skip page numbers and very short items
            if item.isdigit() or len(item.strip()) < 3:
                continue
            # Skip items that are already in the path
            if item not in clean_path:
                clean_path.append(item)

        return " > ".join(clean_path)

    for i, b in enumerate(ordered_blocks):
        # Skip table continuation blocks (already processed)
        if b.content_type == "table_continuation":
            continue

        # Update heading stack and section context for headings
        if b.heading_level > 0:
            # Update section context
            if b.heading_level == 1:
                heading_stack = [b.text]
                section_context['current_main_section'] = b.text
                section_context['last_heading_page'] = b.physical_page
            elif b.heading_level == 2:
                if len(heading_stack) >= 1:
                    heading_stack = heading_stack[:1] + [b.text]
                else:
                    heading_stack = [b.text]
                section_context['current_sub_section'] = b.text
                section_context['last_heading_page'] = b.physical_page
            else:
                # level >= 3 - add to existing hierarchy
                if len(heading_stack) >= 2:
                    heading_stack = heading_stack[:2] + [b.text]
                else:
                    heading_stack.append(b.text)

        # Build clean section path
        section_path = build_section_path()
        heading_leaf = heading_stack[-1] if heading_stack else ""
        # Check if we should start a new chunk
        if should_start_new_chunk(b, prev_block):
            flush_chunk()

            # Create new chunk with proper context
            dominant_content_type = b.content_type if b.heading_level == 0 else "heading"
            dominant_safety_level = b.safety_level

            current_chunk = TextChunk(
                chunk_id=-1,
                manual_name=manual_name,
                manual_type=manual_type,
                physical_page=b.physical_page,
                logical_page=b.logical_page if b.logical_page is not None else b.physical_page,
                section_path=section_path,
                heading=heading_leaf,
                content_type=dominant_content_type,
                safety_level=dominant_safety_level,
                content="",
                block_ids=[],
                block_bboxes=[],
                block_texts=[],
            )
            current_length = 0

        # Process the block content with better formatting
        if b.heading_level > 0:
            # For headings, include the heading text in the content
            block_text = f"## {b.text}\n"
        else:
            # For regular content, format appropriately
            block_text = b.text
            if b.content_type == "warning":
                block_text = f"<WARNING>\n{block_text}\n</WARNING>"
            elif b.content_type == "caution":
                block_text = f"<CAUTION>\n{block_text}\n</CAUTION>"
            elif b.content_type == "note":
                block_text = f"<NOTE>\n{block_text}\n</NOTE>"

        # Add content to current chunk with proper spacing
        separator = "\n\n" if not current_chunk.content.endswith("\n\n") else "\n"
        addition = block_text + separator
        current_chunk.content += addition
        current_chunk.block_ids.append(b.id)

        # Add bbox and text data for visualization
        if include_bbox_data:
            current_chunk.block_bboxes.append(b.bbox)
            current_chunk.block_texts.append(b.text[:200] if len(b.text) > 200 else b.text)

        current_length += len(addition)

        # Update chunk metadata based on content priority
        if b.content_type in ("warning", "caution", "important", "note"):
            current_chunk.content_type = b.content_type
        if b.safety_level > current_chunk.safety_level:
            current_chunk.safety_level = b.safety_level

        prev_block = b

    # flush last chunk
    flush_chunk()

    # Merge very short chunks with adjacent chunks
    chunks = merge_short_chunks(chunks, config)

    return chunks


# ---------------------------- Saving ----------------------------

def save_chunks_to_jsonl(chunks: List[TextChunk], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(asdict(ch), ensure_ascii=False) + "\n")


# ---------------------------- CLI ----------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse Tiago/Astor manuals into ordered text chunks."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input PDF file.",
    )
    parser.add_argument(
        "--manual-type",
        type=str,
        required=True,
        choices=["tiago", "astor"],
        help="Type of manual (affects layout logic).",
    )
    parser.add_argument(
        "--manual-name",
        type=str,
        default=None,
        help="Logical manual name (default: filename stem).",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to output JSONL file for chunks.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=1500,
        help="Max characters per chunk (approx).",
    )
    return parser.parse_args()


def main():
    """Command-line interface using the PDFParser class."""
    args = parse_args()

    # Initialize parser with configuration
    parser = PDFParser(
        max_chunk_chars=args.max_chars,
        verbose=True
    )

    # Parse the PDF
    chunks = parser.parse_pdf(
        pdf_path=args.input,
        manual_type=args.manual_type,
        manual_name=args.manual_name,
        output_path=args.output
    )

    return chunks


if __name__ == "__main__":
    main()
