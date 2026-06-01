"""
Document Parser Module

Handles parsing of Word (.docx), PowerPoint (.pptx), and Excel (.xlsx) files.
Provides utilities for extracting text, structure, and metadata from documents.
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, asdict
from abc import ABC, abstractmethod

# Document parsing libraries
try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

try:
    from docx import Document as WordDocument
    from docx.table import Table as WordTable
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

try:
    from pptx import Presentation
    from pptx.util import Inches, Pt
    HAS_PPTX = True
except ImportError:
    HAS_PPTX = False

try:
    from openpyxl import load_workbook
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False


@dataclass
class DocumentSection:
    """Represents a section of a document"""
    title: str
    content: str
    level: int  # Heading level (1=top, 2=sub, etc.)
    section_type: str  # 'heading', 'paragraph', 'table', 'list', 'image', 'chart'
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentOutline:
    """High-level outline of a document"""
    title: str
    sections: List[Dict[str, Any]]
    total_words: int
    total_pages: int
    document_type: str
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BaseDocumentParser(ABC):
    """Abstract base class for document parsers"""
    
    def __init__(self, file_path: str):
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        self._content_cache = None
        self._outline_cache = None
    
    @abstractmethod
    def get_full_text(self) -> str:
        """Extract all text from the document"""
        pass
    
    @abstractmethod
    def get_outline(self) -> DocumentOutline:
        """Get high-level document outline"""
        pass
    
    @abstractmethod
    def get_section(self, section_id: str) -> DocumentSection:
        """Get a specific section by ID"""
        pass
    
    @abstractmethod
    def search_content(self, query: str, max_results: int = 10) -> List[Dict[str, Any]]:
        """Search for content within the document"""
        pass
    
    @abstractmethod
    def get_chunks(self, chunk_size: int = 1000, overlap: int = 200) -> List[Dict[str, Any]]:
        """Split document into chunks for RAG"""
        pass


class WordDocumentParser(BaseDocumentParser):
    """Parser for Microsoft Word (.docx) files"""
    
    def __init__(self, file_path: str, infer_sections: bool = True):
        """
        Initialize Word document parser.
        
        Args:
            file_path: Path to the .docx file
            infer_sections: If True, use heuristics to detect sections even without
                           proper Heading styles (useful for poorly formatted docs)
        """
        if not HAS_DOCX:
            raise ImportError("python-docx is required. Install with: pip install python-docx")
        super().__init__(file_path)
        self.document = WordDocument(self.file_path)
        self._sections: List[DocumentSection] = []
        self._infer_sections = infer_sections
        self._parse_document()
    
    def _is_likely_heading(self, para) -> tuple:
        """
        Use heuristics to detect if a paragraph is likely a heading.
        
        Returns:
            (is_heading: bool, level: int)
        """
        text = para.text.strip()
        
        if not text:
            return False, 0
        
        # Check 1: Official Heading style
        style_name = para.style.name if para.style else "Normal"
        if style_name.startswith("Heading"):
            try:
                level = int(style_name.split()[-1])
                return True, level
            except:
                return True, 1
        
        # Check 2: Title style
        if style_name in ["Title", "Subtitle"]:
            return True, 1 if style_name == "Title" else 2
        
        if not self._infer_sections:
            return False, 0
        
        # === Heuristic checks for documents without proper styles ===
        
        # Check 3: Short text that's all bold
        runs = para.runs
        if runs and len(text) < 100:
            all_bold = all(run.bold for run in runs if run.text.strip())
            if all_bold and len(runs) > 0:
                # Guess level based on font size if available
                try:
                    font_size = runs[0].font.size
                    if font_size:
                        pt_size = font_size.pt
                        if pt_size >= 16:
                            return True, 1
                        elif pt_size >= 14:
                            return True, 2
                        elif pt_size >= 12:
                            return True, 3
                except:
                    pass
                return True, 2  # Default to level 2 for bold text
        
        # Check 4: Numbered section patterns (e.g., "1.", "1.1", "Section 1:")
        import re
        section_patterns = [
            r'^(\d+\.)+\s+\S',  # "1." or "1.1." or "1.1.1."
            r'^[IVX]+\.\s+\S',  # Roman numerals "I." "II."
            r'^[A-Z]\.\s+\S',  # Letter sections "A." "B."
            r'^(Section|Chapter|Part)\s+\d+',  # "Section 1", "Chapter 2"
            r'^(SECTION|CHAPTER|PART)\s+\d+',  # Uppercase versions
        ]
        
        for pattern in section_patterns:
            if re.match(pattern, text):
                # Count dots to determine level
                dot_count = text.split()[0].count('.')
                level = max(1, min(dot_count + 1, 4))
                return True, level
        
        # Check 5: ALL CAPS short text (common heading pattern)
        if len(text) < 80 and text.isupper() and len(text.split()) <= 10:
            return True, 2
        
        # Check 6: Ends with colon and is short (e.g., "Introduction:")
        if len(text) < 60 and text.endswith(':') and '\n' not in text:
            return True, 3
        
        return False, 0
    
    def _parse_document(self):
        """Parse document structure with smart section inference"""
        self._sections = []
        current_section_idx = 0
        
        # First pass: identify all headings and paragraphs
        raw_elements = []
        
        for para in self.document.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            
            is_heading, level = self._is_likely_heading(para)
            style_name = para.style.name if para.style else "Normal"
            
            raw_elements.append({
                'text': text,
                'is_heading': is_heading,
                'level': level,
                'style': style_name,
                'para': para
            })
        
        # Second pass: group paragraphs under their headings
        current_heading = None
        current_content = []
        
        for elem in raw_elements:
            if elem['is_heading']:
                # Save previous section if exists
                if current_heading is not None or current_content:
                    self._save_section(current_heading, current_content, current_section_idx)
                    current_section_idx += 1
                
                current_heading = elem
                current_content = []
            else:
                current_content.append(elem['text'])
        
        # Save last section
        if current_heading is not None or current_content:
            self._save_section(current_heading, current_content, current_section_idx)
            current_section_idx += 1
        
        # If no sections were created (no headings at all), create logical chunks
        if len(self._sections) == 0 or (len(self._sections) == 1 and not self._sections[0].title):
            self._create_logical_sections(raw_elements)
        
        # Parse tables
        for table_idx, table in enumerate(self.document.tables):
            table_content = self._table_to_text(table)
            section = DocumentSection(
                title=f"Table {table_idx + 1}",
                content=table_content,
                level=0,
                section_type="table",
                metadata={"table_idx": table_idx, "rows": len(table.rows), "cols": len(table.columns)}
            )
            self._sections.append(section)
    
    def _save_section(self, heading, content_paragraphs, idx):
        """Save a section with its heading and content"""
        if heading:
            title = heading['text'][:100]
            level = heading['level']
            section_type = "heading"
            full_content = heading['text'] + "\n\n" + "\n\n".join(content_paragraphs)
        else:
            title = f"Section {idx + 1}"
            level = 1
            section_type = "content"
            full_content = "\n\n".join(content_paragraphs)
        
        section = DocumentSection(
            title=title,
            content=full_content.strip(),
            level=level,
            section_type=section_type,
            metadata={"section_idx": idx}
        )
        self._sections.append(section)
    
    def _create_logical_sections(self, raw_elements):
        """Create logical sections when no headings are detected (every ~10 paragraphs)"""
        self._sections = []
        paragraphs_per_section = 10
        
        all_texts = [elem['text'] for elem in raw_elements]
        
        for i in range(0, len(all_texts), paragraphs_per_section):
            chunk = all_texts[i:i + paragraphs_per_section]
            section_num = i // paragraphs_per_section + 1
            
            # Use first sentence as title
            first_text = chunk[0] if chunk else ""
            title = first_text[:80] + "..." if len(first_text) > 80 else first_text
            
            section = DocumentSection(
                title=f"Section {section_num}: {title}",
                content="\n\n".join(chunk),
                level=1,
                section_type="inferred",
                metadata={"section_idx": section_num - 1, "inferred": True}
            )
            self._sections.append(section)
    
    def _table_to_text(self, table: 'WordTable') -> str:
        """Convert Word table to text"""
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            rows.append(" | ".join(cells))
        return "\n".join(rows)
    
    def get_full_text(self) -> str:
        """Get all text from document"""
        texts = []
        for section in self._sections:
            if section.section_type == "heading":
                texts.append(f"\n{'#' * section.level} {section.content}\n")
            else:
                texts.append(section.content)
        return "\n".join(texts)
    
    def get_outline(self) -> DocumentOutline:
        """Get document outline (headings only)"""
        outline_sections = []
        for i, section in enumerate(self._sections):
            if section.section_type == "heading":
                outline_sections.append({
                    "id": str(i),
                    "title": section.title,
                    "level": section.level
                })
        
        full_text = self.get_full_text()
        return DocumentOutline(
            title=self.file_path.stem,
            sections=outline_sections,
            total_words=len(full_text.split()),
            total_pages=len(full_text) // 3000 + 1,  # Rough estimate
            document_type="word"
        )
    
    def get_section(self, section_id: str) -> DocumentSection:
        """Get section by ID (index)"""
        idx = int(section_id)
        if 0 <= idx < len(self._sections):
            return self._sections[idx]
        raise ValueError(f"Section {section_id} not found")
    
    def search_content(self, query: str, max_results: int = 10) -> List[Dict[str, Any]]:
        """Search for content matching query"""
        query_lower = query.lower()
        results = []
        
        for i, section in enumerate(self._sections):
            if query_lower in section.content.lower():
                # Find snippet around the match
                content_lower = section.content.lower()
                pos = content_lower.find(query_lower)
                start = max(0, pos - 100)
                end = min(len(section.content), pos + len(query) + 100)
                snippet = section.content[start:end]
                
                results.append({
                    "section_id": str(i),
                    "section_title": section.title,
                    "snippet": f"...{snippet}...",
                    "section_type": section.section_type
                })
                
                if len(results) >= max_results:
                    break
        
        return results
    
    def get_chunks(self, chunk_size: int = 1000, overlap: int = 200) -> List[Dict[str, Any]]:
        """Split document into overlapping chunks"""
        full_text = self.get_full_text()
        chunks = []
        
        start = 0
        chunk_id = 0
        while start < len(full_text):
            end = start + chunk_size
            chunk_text = full_text[start:end]
            
            # Try to end at a sentence boundary
            if end < len(full_text):
                last_period = chunk_text.rfind('.')
                if last_period > chunk_size // 2:
                    chunk_text = chunk_text[:last_period + 1]
                    end = start + last_period + 1
            
            chunks.append({
                "chunk_id": chunk_id,
                "text": chunk_text,
                "start_char": start,
                "end_char": end
            })
            
            chunk_id += 1
            start = end - overlap
        
        return chunks


class PowerPointParser(BaseDocumentParser):
    """Parser for Microsoft PowerPoint (.pptx) files"""
    
    def __init__(self, file_path: str):
        if not HAS_PPTX:
            raise ImportError("python-pptx is required. Install with: pip install python-pptx")
        super().__init__(file_path)
        self.presentation = Presentation(self.file_path)
        self._slides: List[Dict[str, Any]] = []
        self._parse_presentation()
    
    def _parse_presentation(self):
        """Parse presentation structure"""
        self._slides = []
        
        for slide_idx, slide in enumerate(self.presentation.slides):
            slide_data = {
                "slide_number": slide_idx + 1,
                "title": "",
                "content": [],
                "notes": "",
                "shapes": []
            }
            
            # Extract title
            if slide.shapes.title:
                slide_data["title"] = slide.shapes.title.text
            
            # Extract text from all shapes
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text:
                    if shape == slide.shapes.title:
                        continue  # Already captured
                    slide_data["content"].append(shape.text)
                
                # Track shape types
                slide_data["shapes"].append(shape.shape_type.name if hasattr(shape, 'shape_type') else 'unknown')
            
            # Extract speaker notes
            if slide.has_notes_slide:
                notes_slide = slide.notes_slide
                slide_data["notes"] = notes_slide.notes_text_frame.text if notes_slide.notes_text_frame else ""
            
            self._slides.append(slide_data)
    
    def get_full_text(self) -> str:
        """Get all text from presentation"""
        texts = []
        for slide in self._slides:
            texts.append(f"\n--- Slide {slide['slide_number']}: {slide['title']} ---\n")
            texts.extend(slide['content'])
            if slide['notes']:
                texts.append(f"\n[Notes: {slide['notes']}]")
        return "\n".join(texts)
    
    def get_outline(self) -> DocumentOutline:
        """Get presentation outline (slide titles)"""
        outline_sections = []
        for slide in self._slides:
            outline_sections.append({
                "id": str(slide['slide_number']),
                "title": slide['title'] or f"Slide {slide['slide_number']}",
                "level": 1,
                "content_preview": " | ".join(slide['content'][:2])[:100] if slide['content'] else ""
            })
        
        full_text = self.get_full_text()
        return DocumentOutline(
            title=self.file_path.stem,
            sections=outline_sections,
            total_words=len(full_text.split()),
            total_pages=len(self._slides),
            document_type="powerpoint"
        )
    
    def get_section(self, section_id: str) -> DocumentSection:
        """Get slide by number"""
        slide_num = int(section_id)
        for slide in self._slides:
            if slide['slide_number'] == slide_num:
                return DocumentSection(
                    title=slide['title'] or f"Slide {slide_num}",
                    content="\n".join(slide['content']),
                    level=1,
                    section_type="slide",
                    metadata={
                        "slide_number": slide_num,
                        "notes": slide['notes'],
                        "shape_types": slide['shapes']
                    }
                )
        raise ValueError(f"Slide {section_id} not found")
    
    def search_content(self, query: str, max_results: int = 10) -> List[Dict[str, Any]]:
        """Search for content in slides"""
        query_lower = query.lower()
        results = []
        
        for slide in self._slides:
            slide_text = slide['title'] + " " + " ".join(slide['content']) + " " + slide['notes']
            if query_lower in slide_text.lower():
                results.append({
                    "section_id": str(slide['slide_number']),
                    "section_title": slide['title'],
                    "snippet": slide_text[:200] + "...",
                    "section_type": "slide"
                })
                
                if len(results) >= max_results:
                    break
        
        return results
    
    def get_chunks(self, chunk_size: int = 1000, overlap: int = 200) -> List[Dict[str, Any]]:
        """Split presentation into chunks (by slides or combined)"""
        chunks = []
        current_chunk = ""
        current_slides = []
        chunk_id = 0
        
        for slide in self._slides:
            slide_text = f"[Slide {slide['slide_number']}] {slide['title']}\n" + "\n".join(slide['content'])
            
            if len(current_chunk) + len(slide_text) > chunk_size and current_chunk:
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": current_chunk,
                    "slides": current_slides.copy()
                })
                chunk_id += 1
                current_chunk = ""
                current_slides = []
            
            current_chunk += slide_text + "\n"
            current_slides.append(slide['slide_number'])
        
        if current_chunk:
            chunks.append({
                "chunk_id": chunk_id,
                "text": current_chunk,
                "slides": current_slides
            })
        
        return chunks


class ExcelParser(BaseDocumentParser):
    """Parser for Microsoft Excel (.xlsx) files"""
    
    def __init__(self, file_path: str):
        if not HAS_PANDAS:
            raise ImportError("pandas is required. Install with: pip install pandas openpyxl")
        super().__init__(file_path)
        self.excel_file = pd.ExcelFile(self.file_path)
        self._sheets: Dict[str, pd.DataFrame] = {}
        self._parse_workbook()
    
    def _parse_workbook(self):
        """Parse all sheets"""
        for sheet_name in self.excel_file.sheet_names:
            self._sheets[sheet_name] = pd.read_excel(self.excel_file, sheet_name=sheet_name)
    
    def get_full_text(self) -> str:
        """Get all data as text"""
        texts = []
        for sheet_name, df in self._sheets.items():
            texts.append(f"\n=== Sheet: {sheet_name} ===\n")
            texts.append(df.to_string())
        return "\n".join(texts)
    
    def get_outline(self) -> DocumentOutline:
        """Get workbook outline (sheet names and structure)"""
        outline_sections = []
        for sheet_name, df in self._sheets.items():
            outline_sections.append({
                "id": sheet_name,
                "title": sheet_name,
                "level": 1,
                "rows": len(df),
                "columns": list(df.columns)[:10],  # First 10 columns
                "column_count": len(df.columns)
            })
        
        full_text = self.get_full_text()
        return DocumentOutline(
            title=self.file_path.stem,
            sections=outline_sections,
            total_words=len(full_text.split()),
            total_pages=len(self._sheets),
            document_type="excel"
        )
    
    def get_section(self, section_id: str) -> DocumentSection:
        """Get sheet by name"""
        if section_id in self._sheets:
            df = self._sheets[section_id]
            return DocumentSection(
                title=section_id,
                content=df.to_string(),
                level=1,
                section_type="sheet",
                metadata={
                    "rows": len(df),
                    "columns": list(df.columns),
                    "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()}
                }
            )
        raise ValueError(f"Sheet {section_id} not found")
    
    def get_sheet_preview(self, sheet_name: str, num_rows: int = 10) -> Dict[str, Any]:
        """Get preview of a sheet"""
        if sheet_name not in self._sheets:
            return {"error": f"Sheet {sheet_name} not found"}
        
        df = self._sheets[sheet_name]
        preview_df = df.head(num_rows)
        
        return {
            "sheet_name": sheet_name,
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "columns": list(df.columns),
            "preview": preview_df.to_dict('records'),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()}
        }
    
    def search_content(self, query: str, max_results: int = 10) -> List[Dict[str, Any]]:
        """Search for content in all sheets"""
        query_lower = query.lower()
        results = []
        
        for sheet_name, df in self._sheets.items():
            # Search in column names
            for col in df.columns:
                if query_lower in str(col).lower():
                    results.append({
                        "section_id": sheet_name,
                        "section_title": sheet_name,
                        "match_type": "column_name",
                        "snippet": f"Column: {col}",
                        "section_type": "sheet"
                    })
            
            # Search in cell values
            for col in df.columns:
                mask = df[col].astype(str).str.lower().str.contains(query_lower, na=False)
                if mask.any():
                    matching_values = df.loc[mask, col].head(3).tolist()
                    results.append({
                        "section_id": sheet_name,
                        "section_title": sheet_name,
                        "match_type": "cell_value",
                        "column": str(col),
                        "snippet": f"Values: {matching_values}",
                        "section_type": "sheet"
                    })
            
            if len(results) >= max_results:
                break
        
        return results[:max_results]
    
    def get_chunks(self, chunk_size: int = 1000, overlap: int = 200) -> List[Dict[str, Any]]:
        """Split workbook into chunks (by sheets or rows)"""
        chunks = []
        chunk_id = 0
        
        for sheet_name, df in self._sheets.items():
            sheet_text = f"[Sheet: {sheet_name}]\nColumns: {list(df.columns)}\n"
            
            # Split large sheets into row chunks
            rows_per_chunk = max(10, chunk_size // 100)  # Estimate rows per chunk
            
            for start_row in range(0, len(df), rows_per_chunk):
                end_row = min(start_row + rows_per_chunk, len(df))
                chunk_df = df.iloc[start_row:end_row]
                chunk_text = sheet_text + chunk_df.to_string()
                
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "sheet": sheet_name,
                    "start_row": start_row,
                    "end_row": end_row
                })
                chunk_id += 1
        
        return chunks


class LLMSectionInference:
    """
    Use LLM to infer logical sections from document text.
    Useful when documents lack proper structure/headings.
    """
    
    def __init__(self, model_name: str = "dev-gpt-41-longco-2025-04-14"):
        self.model_name = model_name
        self._client = None
    
    def _get_client(self):
        """Lazy-load LLM client"""
        if self._client is None:
            import sys
            sys.path.insert(0, str(Path(__file__).parent.parent))
            from Agents.substrate import SubstrateLLM
            self._client = SubstrateLLM()
        return self._client
    
    def infer_sections(
        self, 
        text: str, 
        chunk_size: int = 50000,
        max_sections_per_chunk: int = 6
    ) -> List[Dict[str, Any]]:
        """
        Infer logical sections from document text using LLM.
        
        Args:
            text: Full document text
            chunk_size: Size of chunks to process at a time
            max_sections_per_chunk: Maximum sections to identify per chunk
            
        Returns:
            List of inferred sections with title, start_line, and description
        """
        lines = text.split('\n')
        all_sections = []
        current_pos = 0
        chunk_num = 0
        
        while current_pos < len(text):
            chunk_end = min(current_pos + chunk_size, len(text))
            chunk = text[current_pos:chunk_end]
            
            # Calculate line numbers for this chunk
            start_line = text[:current_pos].count('\n') + 1
            end_line = text[:chunk_end].count('\n') + 1
            
            print(f"  🔍 LLM analyzing chunk {chunk_num + 1} (lines {start_line}-{end_line})...")
            
            sections = self._identify_sections_in_chunk(
                chunk, start_line, end_line, chunk_num, max_sections_per_chunk
            )
            all_sections.extend(sections)
            
            current_pos = chunk_end
            chunk_num += 1
        
        # Merge adjacent sections if they have similar titles
        merged = self._merge_similar_sections(all_sections)
        return merged
    
    def _identify_sections_in_chunk(
        self, 
        chunk: str, 
        start_line: int, 
        end_line: int, 
        chunk_num: int,
        max_sections: int
    ) -> List[Dict[str, Any]]:
        """Use LLM to identify section boundaries in a chunk"""
        client = self._get_client()
        
        prompt = f"""Analyze this document chunk and identify logical sections or topic changes.

For each section, provide:
1. A descriptive title (what the section is about)
2. The approximate starting line number within this chunk
3. A brief description of the section's content

This is chunk {chunk_num + 1}, covering lines {start_line} to {end_line}.

DOCUMENT CHUNK:
{chunk[:40000]}

Respond in JSON format only:
{{
  "sections": [
    {{"title": "Section Title", "start_line": <line_number>, "description": "Brief description of content"}}
  ]
}}

Guidelines:
- Identify {2}-{max_sections} logical sections in this chunk
- Focus on major topic or context changes
- Use descriptive titles that convey the content
- Line numbers should be within the range {start_line}-{end_line}"""

        try:
            response = client.send_request(
                model_name=self.model_name,
                request={
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 1500,
                    "temperature": 0.0
                },
                endpoint="chat"
            )
            
            if response and 'choices' in response:
                content = response['choices'][0]['message']['content']
                # Extract JSON from response
                import re
                json_match = re.search(r'\{[\s\S]*\}', content)
                if json_match:
                    data = json.loads(json_match.group())
                    sections = data.get('sections', [])
                    # Add chunk info to each section
                    for s in sections:
                        s['chunk'] = chunk_num
                    return sections
        except Exception as e:
            print(f"  ⚠️ LLM sectioning error: {e}")
        
        # Fallback: return single section for this chunk
        return [{
            "title": f"Content Block {chunk_num + 1}",
            "start_line": start_line,
            "description": f"Content from lines {start_line}-{end_line}",
            "chunk": chunk_num
        }]
    
    def _merge_similar_sections(
        self, 
        sections: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Merge sections with very similar titles (likely same section split across chunks)"""
        if not sections:
            return sections
        
        merged = [sections[0]]
        
        for section in sections[1:]:
            prev = merged[-1]
            
            # Simple similarity: same title or very similar
            if (section['title'].lower() == prev['title'].lower() or
                section['title'].lower() in prev['title'].lower() or
                prev['title'].lower() in section['title'].lower()):
                # Merge: keep first title, extend description
                prev['description'] = prev['description'] + "; " + section['description']
            else:
                merged.append(section)
        
        return merged
    
    def create_sections_from_inference(
        self, 
        text: str, 
        inferred: List[Dict[str, Any]]
    ) -> List[DocumentSection]:
        """
        Convert LLM-inferred sections into DocumentSection objects.
        
        Args:
            text: Full document text
            inferred: List of inferred section info from infer_sections()
            
        Returns:
            List of DocumentSection objects
        """
        lines = text.split('\n')
        total_lines = len(lines)
        sections = []
        
        for i, info in enumerate(inferred):
            start_line = info.get('start_line', 1)
            
            # Determine end line (start of next section or end of document)
            if i + 1 < len(inferred):
                end_line = inferred[i + 1].get('start_line', total_lines) - 1
            else:
                end_line = total_lines
            
            # Clamp to valid range
            start_line = max(1, min(start_line, total_lines))
            end_line = max(start_line, min(end_line, total_lines))
            
            # Extract content (convert to 0-indexed)
            content = '\n'.join(lines[start_line - 1:end_line])
            
            section = DocumentSection(
                title=info.get('title', f'Section {i + 1}'),
                content=content,
                level=1,  # Could infer from title structure
                section_type="llm_inferred",
                metadata={
                    "section_idx": i,
                    "start_line": start_line,
                    "end_line": end_line,
                    "description": info.get('description', ''),
                    "inferred_by_llm": True
                }
            )
            sections.append(section)
        
        return sections


def get_parser(file_path: str) -> BaseDocumentParser:
    """Factory function to get appropriate parser for file type"""
    path = Path(file_path)
    extension = path.suffix.lower()
    
    parsers = {
        '.docx': WordDocumentParser,
        '.doc': WordDocumentParser,  # May not work for old .doc files
        '.pptx': PowerPointParser,
        '.ppt': PowerPointParser,  # May not work for old .ppt files
        '.xlsx': ExcelParser,
        '.xls': ExcelParser,  # May need xlrd for old .xls files
    }
    
    if extension not in parsers:
        raise ValueError(f"Unsupported file type: {extension}. Supported: {list(parsers.keys())}")
    
    return parsers[extension](file_path)


# Utility functions for all parsers
def count_tokens_estimate(text: str) -> int:
    """Rough estimate of token count (approx 4 chars per token)"""
    return len(text) // 4


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate text to approximate token limit"""
    max_chars = max_tokens * 4
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "... [truncated]"
