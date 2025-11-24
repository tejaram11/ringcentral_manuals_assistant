#!/usr/bin/env python3
"""
PDF Block Visualization Script

This script creates clean visualizations showing extracted blocks overlaid on PDF pages,
similar to visualize_layout.py but using extracted JSONL data.

Usage:
    python3 visualize_blocks.py --pdf data/input/APP-TIAGO-FINAL-OMSB.pdf --jsonl data/output/tiago_with_bbox.jsonl --output data/output/visualization.pdf
"""

import argparse
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
import io
from pathlib import Path
from typing import Dict, List, Tuple

import fitz  # PyMuPDF

class BlockVisualizer:
    def __init__(self, pdf_path: str, jsonl_path: str, output_path: str, max_pages: int = None):
        self.pdf_path = Path(pdf_path)
        self.jsonl_path = Path(jsonl_path)
        self.output_path = Path(output_path)
        self.max_pages = max_pages

        # Color scheme for different content types (RGB tuples for matplotlib)
        self.colors = {
            'heading': (1.0, 0.0, 0.0, 0.7),      # Red with transparency
            'body': (0.0, 0.7, 0.0, 0.7),         # Green with transparency
            'warning': (1.0, 0.5, 0.0, 0.7),      # Orange with transparency
            'caution': (1.0, 1.0, 0.0, 0.7),      # Yellow with transparency
            'note': (0.0, 0.0, 1.0, 0.7),         # Blue with transparency
            'important': (0.5, 0.0, 0.5, 0.7)     # Purple with transparency
        }

        # Edge colors (solid, more visible)
        self.edge_colors = {
            'heading': (1.0, 0.0, 0.0),      # Red
            'body': (0.0, 0.7, 0.0),         # Green
            'warning': (1.0, 0.5, 0.0),      # Orange
            'caution': (1.0, 1.0, 0.0),      # Yellow
            'note': (0.0, 0.0, 1.0),         # Blue
            'important': (0.5, 0.0, 0.5)     # Purple
        }

    def load_blocks(self) -> Dict[int, List[Dict]]:
        """Load and group blocks by physical page from JSONL data."""
        blocks_by_page = {}

        with open(self.jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                chunk = json.loads(line)
                page_num = chunk['physical_page']

                if page_num not in blocks_by_page:
                    blocks_by_page[page_num] = []

                # Extract block information from the chunk with bbox data
                block_ids = chunk.get('block_ids', [])
                block_bboxes = chunk.get('block_bboxes', [])
                block_texts = chunk.get('block_texts', [])

                for i, block_id in enumerate(block_ids):
                    # Get bbox if available, otherwise skip
                    if i < len(block_bboxes) and block_bboxes[i] != [0, 0, 0, 0]:
                        bbox = tuple(block_bboxes[i])
                        text = block_texts[i] if i < len(block_texts) else "No text"

                        block_info = {
                            'id': block_id,
                            'chunk_id': chunk['chunk_id'],
                            'content_type': chunk['content_type'],
                            'heading': chunk['heading'],
                            'section_path': chunk['section_path'],
                            'safety_level': chunk['safety_level'],
                            'text': text[:50] + '...' if len(text) > 50 else text,
                            'bbox': bbox
                        }
                        blocks_by_page[page_num].append(block_info)

        return blocks_by_page

    def render_page_with_blocks(self, pdf_path: Path, page_num: int, blocks: List[Dict], output_path: Path):
        """Render a single page with overlaid blocks using matplotlib."""
        doc = fitz.open(pdf_path)
        page = doc[page_num]

        # Rasterize the page to image
        pix = page.get_pixmap(dpi=150)  # Higher DPI for better quality
        img_bytes = pix.tobytes("png")
        image = Image.open(io.BytesIO(img_bytes))

        # Create figure with appropriate size
        fig, ax = plt.subplots(figsize=(12, 16))

        # Display the PDF page image
        ax.imshow(image, extent=(0, page.rect.width, page.rect.height, 0), origin="upper")

        # Draw rectangles for each block
        for block in blocks:
            bbox = block['bbox']
            if bbox == (0, 0, 0, 0):
                continue

            x0, y0, x1, y1 = bbox
            w = x1 - x0
            h = y1 - y0

            content_type = block['content_type']

            # Draw filled rectangle with transparency
            fill_color = self.colors.get(content_type, (0.5, 0.5, 0.5, 0.7))
            rect = Rectangle((x0, y0), w, h,
                           fill=True, facecolor=fill_color,
                           edgecolor=self.edge_colors.get(content_type, (0, 0, 0)),
                           linewidth=2)
            ax.add_patch(rect)

            # Add label with content type and safety level
            label = f"{content_type[:3].upper()}"
            if block['safety_level'] > 0:
                label += f"({block['safety_level']})"

            # Position label at top-left of block
            text_x = x0 + 2
            text_y = y0 + 12  # Small offset from top

            # Ensure text stays within image bounds
            text_y = min(text_y, page.rect.height - 10)
            text_x = min(text_x, page.rect.width - 50)

            # Draw white background for text readability
            ax.text(text_x, text_y, label,
                   fontsize=10, color='white', fontweight='bold',
                   bbox=dict(boxstyle="round,pad=0.2",
                           facecolor="black", alpha=0.8))

        # Set axis limits and remove ticks
        ax.set_xlim(0, page.rect.width)
        ax.set_ylim(page.rect.height, 0)
        ax.axis('off')

        # Add title with page info
        ax.set_title(f'Page {page_num} - {len(blocks)} blocks', fontsize=14, pad=20)

        # Save the figure
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        doc.close()

    def create_visualization(self):
        """Main method to create visualizations for all pages."""
        print(f"Loading PDF: {self.pdf_path}")
        doc = fitz.open(self.pdf_path)

        print(f"Loading blocks from: {self.jsonl_path}")
        blocks_by_page = self.load_blocks()

        # Determine pages to process
        max_pages = self.max_pages if self.max_pages else len(doc)
        pages_to_process = range(min(max_pages, len(doc)))

        print(f"Processing {len(pages_to_process)} pages...")

        # Create output directory
        output_dir = self.output_path.parent / f"{self.output_path.stem}_pages"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Process each page
        for page_num in pages_to_process:
            if page_num in blocks_by_page:
                blocks_on_page = blocks_by_page[page_num]
                print(f"  Page {page_num}: {len(blocks_on_page)} blocks")

                # Create output path for this page
                page_output = output_dir / f"page_{page_num:03d}.png"

                # Render page with blocks
                self.render_page_with_blocks(self.pdf_path, page_num, blocks_on_page, page_output)
            else:
                print(f"  Page {page_num}: No blocks found")

        doc.close()

        # Create a combined PDF from all PNGs if requested
        if str(self.output_path).endswith('.pdf'):
            print("Creating combined PDF...")
            self.create_pdf_from_images(output_dir, self.output_path)

        print("Visualization complete!")
        print(f"Individual page images saved in: {output_dir}")
        if str(self.output_path).endswith('.pdf'):
            print(f"Combined PDF saved as: {self.output_path}")

    def create_pdf_from_images(self, image_dir: Path, output_pdf: Path):
        """Combine individual page images into a single PDF."""
        from PIL import Image as PILImage

        image_files = sorted(image_dir.glob("page_*.png"))
        if not image_files:
            return

        # Open first image to get dimensions
        first_image = PILImage.open(image_files[0])
        pdf_images = []

        for img_file in image_files:
            img = PILImage.open(img_file)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            pdf_images.append(img)

        # Save as PDF
        if pdf_images:
            pdf_images[0].save(output_pdf, save_all=True, append_images=pdf_images[1:])

        # Close images
        for img in pdf_images:
            img.close()


def main():
    parser = argparse.ArgumentParser(
        description="Create clean block visualizations overlaid on PDF pages",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create PNG images for first 5 pages (fast preview)
  python3 visualize_blocks.py --pdf data/input/APP-TIAGO-FINAL-OMSB.pdf --jsonl data/output/tiago_with_bbox.jsonl --output data/output/visualization.pdf --max-pages 5

  # Create PNG images for all pages
  python3 visualize_blocks.py --pdf data/input/APP-TIAGO-FINAL-OMSB.pdf --jsonl data/output/tiago_with_bbox.jsonl --output data/output/full_visualization.pdf

  # Create individual PNG files only (no PDF)
  python3 visualize_blocks.py --pdf data/input/APP-TIAGO-FINAL-OMSB.pdf --jsonl data/output/tiago_with_bbox.jsonl --output data/output/visualization.png --max-pages 10
        """
    )

    parser.add_argument(
        "--pdf",
        required=True,
        help="Path to the input PDF file"
    )

    parser.add_argument(
        "--jsonl",
        required=True,
        help="Path to the extracted JSONL file with bbox data"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Path for the output (PDF for combined, or PNG for individual pages)"
    )

    parser.add_argument(
        "--max-pages",
        type=int,
        help="Maximum number of pages to process (for testing)"
    )

    args = parser.parse_args()

    # Create output directory if it doesn't exist
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    # Create and run visualizer
    visualizer = BlockVisualizer(args.pdf, args.jsonl, args.output, args.max_pages)
    visualizer.create_visualization()


if __name__ == "__main__":
    main()
