import asyncio
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.exceptions import ConversionError
from fastapi import HTTPException

from .extraction.extraction_pdf import ExtractionPDF
from .extraction.extraction_word import ExtractionDOCX


class DocumentProcessor:
    def __init__(self):

        pdf_pipeline_options = PdfPipelineOptions()
        pdf_pipeline_options.artifacts_path = "/root/.cache/huggingface/hub"
        pdf_pipeline_options.do_ocr = False
        pdf_pipeline_options.do_table_structure = True
        pdf_pipeline_options.generate_page_images = False
        pdf_options = PdfFormatOption(pipeline_options=pdf_pipeline_options)

        self.docs_converter = DocumentConverter(
            allowed_formats=[InputFormat.PDF, InputFormat.DOCX],
            format_options={InputFormat.PDF: pdf_options},
        )

        self.extract_dict = {".pdf": ExtractionPDF, ".docx": ExtractionDOCX}

    async def get_Document(self, file_name: str, file_bytes: bytes):

        file_name_path = Path(file_name)
        file_ext = file_name_path.suffix.lower()
        extract_class = self.extract_dict.get(file_ext)

        if not extract_class:
            print("Файл не поддерживается")
            return

        extractor = extract_class(self.docs_converter)
        try:
            conversion_result = await asyncio.to_thread(
                extractor.extract, file_name=file_name, file_bytes=file_bytes
            )
        except (RuntimeError, ConversionError) as e:
            raise HTTPException("Не удалось разобрать документ") from e

        docling_doc = conversion_result.document
        document_text = await asyncio.to_thread(
            conversion_result.document.export_to_markdown
        )

        return document_text, docling_doc
