"""Documents of one filing-based task: an index document followed by one document per table."""
from __future__ import annotations

from .tools.document import PageDocument


class FilingDocument(PageDocument):
    def metadata(self) -> dict:
        return {"source": "SEC filing, as filed", "filing": self.source_filename}

    def overview(self) -> dict:
        o = super().overview()
        if not self.table:
            o["note"] = "Index of the filing's table documents. Each table document has one table, table_0."
        return o


def make_document(filing: str, pre: list[str], table: list[list[str]]) -> FilingDocument:
    return FilingDocument.from_finqa_record({"pre_text": pre, "table": table, "post_text": [], "filename": filing})


def restore(task: dict):
    """Documents of a stored task (index first)."""
    return [make_document(task["filing"], d["pre_text"], d["table"]) for d in task["documents"]]
