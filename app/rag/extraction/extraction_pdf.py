from .extraction_abc import Extraction
from docling.document_converter import DocumentConverter
import pymupdf
from fastapi import UploadFile
from docling.datamodel.base_models import DocumentStream
from io import BytesIO

class ExtractionPDF(Extraction):
     
    def __init__(self,docs_converter:DocumentConverter):
         
         self.docs_converter = docs_converter
    

    def extract(self,file:UploadFile,file_bytes):

        file_name = file.filename
        file_stream = BytesIO(file_bytes)


        try:
            with pymupdf.open(stream=file_stream, filetype="pdf") as doc:
                    
                for num, page in enumerate(doc):

                    images = page.get_image_info(hashes=True)

                    try:

                        for img in images:

                            filename_hash = f"{img['digest'].hex()}.png"
                            save_path = f"data/output_images/{filename_hash}"

                            pix = page.get_pixmap(clip = img['bbox'],matrix=pymupdf.Matrix(3,3))
                            pix.save(save_path)
                            pix = None

                            page.add_redact_annot(img['bbox'], fill = (1,1,1))
                            page.apply_redactions()

                            point = pymupdf.Point(img['bbox'][0], img['bbox'][1])
                            
                            page.insert_text(point,
                                            f'<image_ref>{filename_hash}</image_ref>',
                                            fontsize=7, 
                                            color = (1,0,0))
                            
                    except Exception as page_error:
                        print(f'Ошибка при разборе картинки на {num}:{page_error}')

                output_bytes = doc.tobytes(garbage=4, deflate=True, clean=True)
                

        except Exception as e:
            print(f"Критическая ошибка при работе с файлом {file_name}: {e}")
            raise e
        
        source = DocumentStream(name=file_name, stream=BytesIO(output_bytes))

        result = self.docs_converter.convert(source)

        return result