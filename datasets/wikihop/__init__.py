"""WikiHop data ingestion. Installed as hipc_wikihop."""

from .loader import WikiHop, encode, read_records

__all__ = ["WikiHop", "encode", "read_records"]
