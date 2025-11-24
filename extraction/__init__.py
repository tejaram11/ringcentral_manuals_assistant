"""
PDF Parser for Car Manuals

This module provides intelligent PDF parsing capabilities for extracting
structured text chunks from car manuals with content classification,
table detection, and image association.
"""

from .parser import PDFParser, Block, TextChunk

__all__ = ['PDFParser', 'Block', 'TextChunk']

__version__ = "1.0.0"
