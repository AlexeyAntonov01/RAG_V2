from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat
from docling.document_converter import(
    DocumentConverter,
    PdfFormatOption
    )
from .extraction.extraction_pdf import ExtractionPDF
from .extraction.extraction_word import ExtractionDOCX
import asyncio
from fastapi import UploadFile
from pathlib import Path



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
            format_options={
                InputFormat.PDF: pdf_options
            }
            )    

        
        self.extract_dict = {

            ".pdf": ExtractionPDF,
            ".docx": ExtractionDOCX

        }


    async def get_Document(self,file:UploadFile):

        file_ext = Path(file.filename).suffix.lower()
        extract_class = self.extract_dict.get(file_ext)

        if not extract_class:

            print("Файл не поддерживается")
            return
        
        file_bytes = await file.read()

        extractor = extract_class(self.docs_converter)
        conversion_result = await asyncio.to_thread(extractor.extract,file,file_bytes=file_bytes)
        docling_doc = conversion_result.document
        document_text = conversion_result.document.export_to_markdown()

        return document_text,docling_doc



       



