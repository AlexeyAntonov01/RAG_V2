import os
import hashlib
from pathlib import Path
import docx
from docx.shared import Cm, RGBColor
from docling.document_converter import DocumentConverter
from docling.datamodel.base_models import DocumentStream
from .extraction_abc import Extraction
from fastapi import UploadFile
from io import BytesIO

class ExtractionDOCX(Extraction): 

    def __init__(self, docs_converter: DocumentConverter):
        self.docs_converter = docs_converter

    def extract(self, file:UploadFile,file_bytes):

        file_name = file.filename
        images_folder = Path("data/output_images")
        
        images_folder.mkdir(parents=True, exist_ok=True)
        
        try:
            doc = docx.Document(docx=BytesIO(file_bytes))
            images_by_id = doc.part.related_parts

            for paragraph in doc.paragraphs:
                p_element = paragraph._p
                drawing = p_element.xpath('.//w:drawing')

                if drawing:
                    drawing_obj = drawing[0]
                    rId_list = drawing_obj.xpath('.//a:blip/@r:embed')

                    if rId_list:
                        rId = rId_list[0]

                        if rId in images_by_id:
                            img_part = images_by_id[rId]

                            ext = img_part.content_type.split('/')[-1]
                            if ext == 'x-png': 
                                ext = 'png'

                            img_hash = hashlib.md5(img_part.blob).hexdigest()
                            
                            unique_filename_to_save = images_folder / f"{img_hash}.{ext}"

                            with open(unique_filename_to_save, 'wb') as f:
                                f.write(img_part.blob)

                            drawing_obj.getparent().remove(drawing_obj)
                            new_run = paragraph.add_run(f'<image_ref>{img_hash}</image_ref>')
                            new_run.font.color.rgb = RGBColor(255, 0, 0)
            
            for section in doc.sections:
                section.top_margin = Cm(1.27)     
                section.bottom_margin = Cm(1.27)  
                section.left_margin = Cm(1.27)    
                section.right_margin = Cm(1.27)   

            output_stream = BytesIO()
            doc.save(output_stream)
            output_stream.seek(0)

        except Exception as e:
            raise e
        
        source = DocumentStream(name=file_name, stream=BytesIO(output_stream.getvalue()))
        result = self.docs_converter.convert(source)

        return result
