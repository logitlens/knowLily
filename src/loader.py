
from abc import ABC, abstractmethod
from pathlib import Path
import hashlib
import logging

import pymupdf


logger = logging.getLogger(__name__)


def generate_document_id(path: Path) -> str:

    return hashlib.sha256(
        str(path.resolve()).encode("utf-8")
    ).hexdigest()


class BaseLoader(ABC):

    @abstractmethod
    def load(self, path: Path) -> list[dict]:
        pass


class TextLoader(BaseLoader):

    def load(self, path: Path) -> list[dict]:

        document_id = generate_document_id(path)

        return [{
            "document_id": document_id,
            "source": path.name,
            "file_type": path.suffix.lower(),
            "page_number": None,
            "content": path.read_text(
                encoding="utf-8"
            )
        }]


class MarkdownLoader(TextLoader):
    pass


class PDFLoader(BaseLoader):

    def __init__(
        self,
        enable_ocr: bool = False,
        min_text_length: int = 20
    ):

        self.enable_ocr = enable_ocr
        self.min_text_length = min_text_length

    def load(self, path: Path) -> list[dict]:

        documents = []

        document_id = generate_document_id(path)

        with pymupdf.open(path) as pdf:

            if pdf.needs_pass:
                raise ValueError(
                    f"Password-protected PDF: {path.name}"
                )

            for index, page in enumerate(pdf):

                text = page.get_text(sort=True)

                extraction_method = "native"

                if (
                    self.enable_ocr
                    and len(text.strip())
                    < self.min_text_length
                ):

                    text_page = page.get_textpage_ocr(
                        language="eng",
                        dpi=300,
                        full=True
                    )

                    text = page.get_text(
                        textpage=text_page,
                        sort=True
                    )

                    extraction_method = "ocr"

                if not text.strip():

                    logger.warning(
                        "No text extracted: %s, page %s",
                        path.name,
                        index + 1
                    )

                    continue

                documents.append({
                    "document_id": document_id,
                    "source": path.name,
                    "file_type": ".pdf",
                    "page_number": index + 1,
                    "total_pages": len(pdf),
                    "extraction_method": extraction_method,
                    "content": text
                })

        return documents



def load_documents(
    directory: str,
    enable_ocr: bool = False
) -> list[dict]:

    loaders = {
        ".txt": TextLoader(),
        ".md": MarkdownLoader(),
        ".pdf": PDFLoader(
            enable_ocr=enable_ocr
        )
    }

    documents = []

    for path in sorted(
        Path(directory).rglob("*")
    ):

        if not path.is_file():
            continue

        loader = loaders.get(
            path.suffix.lower()
        )

        if loader is None:
            continue

        try:

            loaded_documents = loader.load(path)

            documents.extend(
                loaded_documents
            )

        except Exception:

            logger.exception(
                "Failed to load document: %s",
                path
            )

    return documents
