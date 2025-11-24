# visualize_layout.py

import argparse
import io
from pathlib import Path
from typing import List, Dict

import fitz  # PyMuPDF
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

from parser import (
    extract_blocks,
    split_into_logical_pages,
    assign_columns_within_logical_pages,
    Block,
)


def group_blocks_by_logical_page(blocks: List[Block]) -> Dict[int, List[Block]]:
    pages: Dict[int, List[Block]] = {}
    for b in blocks:
        if b.logical_page is None:
            continue
        pages.setdefault(b.logical_page, []).append(b)
    return pages


def render_page_with_boxes(
    pdf_path: Path,
    blocks: List[Block],
    logical_page: int,
    output_path: Path,
):
    doc = fitz.open(pdf_path)

    # determine which physical page this logical page corresponds to
    phys_pages = {b.physical_page for b in blocks if b.logical_page == logical_page}
    if not phys_pages:
        print(f"[viz] No blocks for logical page {logical_page}, skipping.")
        doc.close()
        return

    physical_page_index = sorted(phys_pages)[0]
    page = doc[physical_page_index]

    # rasterize the page
    pix = page.get_pixmap()
    img_bytes = pix.tobytes("png")

    # load through PIL
    image = Image.open(io.BytesIO(img_bytes))

    # create figure
    fig, ax = plt.subplots(figsize=(8, 10))

    # show image in PDF coordinate space
    # extent maps image coords to (0, width) x (0, height) with origin at top-left
    ax.imshow(
        image,
        extent=(0, page.rect.width, page.rect.height, 0),
        origin="upper",
    )

    # draw rectangles for each block in this logical page
    for b in blocks:
        if b.logical_page != logical_page:
            continue

        x0, y0, x1, y1 = b.bbox
        w = x1 - x0
        h = y1 - y0
        col = b.column_index if b.column_index is not None else -1

        rect = Rectangle(
            (x0, y0),
            w,
            h,
            fill=False,
            linewidth=0.8,
        )
        ax.add_patch(rect)
        ax.text(
            x0,
            max(y0 - 2, 0),
            f"id={b.id}, c={col}",
            fontsize=4,
            color="red",
        )

    ax.set_xlim(0, page.rect.width)
    ax.set_ylim(page.rect.height, 0)
    ax.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    doc.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize detected blocks and columns on a given page."
    )
    parser.add_argument("--input", type=str, required=True, help="Path to PDF.")
    parser.add_argument(
        "--manual-type",
        type=str,
        required=True,
        choices=["tiago", "astor"],
        help="Manual type (affects logical pages).",
    )
    parser.add_argument(
        "--page",
        type=int,
        default=0,
        help="Physical page index (0-based) to visualize.",
    )
    parser.add_argument(
        "--logical",
        type=str,
        default="all",
        help="Logical page index to visualize, or 'all'. For astor, each physical page -> two logical pages.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to write PNG debug images.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    pdf_path = Path(args.input)
    manual_type = args.manual_type
    output_dir = Path(args.output_dir)

    print(f"[viz] Extracting blocks from {pdf_path}")
    blocks = extract_blocks(pdf_path, manual_type=manual_type)
    split_into_logical_pages(blocks, manual_type=manual_type)
    assign_columns_within_logical_pages(blocks, max_columns=3)

    # filter by physical page
    blocks = [b for b in blocks if b.physical_page == args.page]

    lp_groups = group_blocks_by_logical_page(blocks)
    if args.logical == "all":
        logical_pages = sorted(lp_groups.keys())
    else:
        logical_pages = [int(args.logical)]

    for lp in logical_pages:
        lp_blocks = lp_groups.get(lp, [])
        if not lp_blocks:
            continue
        out_path = output_dir / f"page_{args.page}_logical_{lp}.png"
        print(f"[viz] Rendering physical page {args.page}, logical page {lp} -> {out_path}")
        render_page_with_boxes(pdf_path, lp_blocks, lp, out_path)


if __name__ == "__main__":
    main()
