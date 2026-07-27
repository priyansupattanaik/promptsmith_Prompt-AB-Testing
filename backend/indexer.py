"""Codebase indexer: tree-sitter parsing + local embeddings + ChromaDB."""

from __future__ import annotations

import ast
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

SKIP_DIRS = {
    "venv",
    ".venv",
    "env",
    ".env",
    "__pycache__",
    ".git",
    "node_modules",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    "chroma_db",
    ".chroma",
    "dist",
    "build",
    ".eggs",
    "site-packages",
}

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "codebase_chunks"


class CodebaseIndexer:
    """Parse Python repos, embed code chunks, and store them in ChromaDB."""

    def __init__(self, chroma_path: str = "./chroma_db") -> None:
        self.chroma_path = chroma_path
        self._embedder: Optional[SentenceTransformer] = None
        self._parser = None
        self._language = None
        self._use_tree_sitter: Optional[bool] = None
        self._client = chromadb.PersistentClient(
            path=chroma_path,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._indexed_repos: Set[str] = set()

    # ------------------------------------------------------------------
    # Lazy loaders (heavy deps)
    # ------------------------------------------------------------------

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            logger.info("Loading embedding model %s ...", EMBEDDING_MODEL)
            self._embedder = SentenceTransformer(EMBEDDING_MODEL)
        return self._embedder

    def _ensure_parser(self) -> None:
        """Prefer tree-sitter; fall back to stdlib ast if unavailable."""
        if self._use_tree_sitter is not None:
            return
        try:
            import tree_sitter_python as tspython
            from tree_sitter import Language, Parser

            self._language = Language(tspython.language())
            try:
                self._parser = Parser(self._language)
            except TypeError:
                # Older bindings: set language attribute after construct
                self._parser = Parser()
                self._parser.language = self._language
            self._use_tree_sitter = True
            logger.info("Using tree-sitter for code parsing")
        except Exception as exc:  # noqa: BLE001
            self._use_tree_sitter = False
            self._parser = None
            logger.warning(
                "tree-sitter unavailable (%s); falling back to stdlib ast parser",
                exc,
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def index_repository(self, repo_path: str) -> Dict[str, Any]:
        """Walk *repo_path*, parse .py files, and upsert chunks into ChromaDB."""
        root = Path(repo_path).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Repository path not found: {repo_path}")

        self._ensure_parser()
        py_files = list(self._walk_python_files(root))
        chunks: List[Dict[str, Any]] = []

        for file_path in py_files:
            try:
                if self._use_tree_sitter:
                    file_chunks = self._extract_chunks(file_path, root)
                else:
                    file_chunks = self._extract_chunks_ast(file_path, root)
                chunks.extend(file_chunks)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to parse %s: %s", file_path, exc)

        if not chunks:
            return {
                "status": "ok",
                "repo_path": str(root),
                "files_scanned": len(py_files),
                "chunks_indexed": 0,
                "message": "No extractable code chunks found",
            }

        # Deduplicate by chunk ID against existing store
        existing_ids: Set[str] = set()
        try:
            existing = self._collection.get(include=[])
            existing_ids = set(existing.get("ids") or [])
        except Exception:  # noqa: BLE001
            existing_ids = set()

        new_chunks = [c for c in chunks if c["id"] not in existing_ids]
        # Also update existing ones so re-index refreshes content
        update_chunks = [c for c in chunks if c["id"] in existing_ids]

        upserted = 0
        if new_chunks or update_chunks:
            all_to_store = new_chunks + update_chunks
            texts = [c["document"] for c in all_to_store]
            embeddings = self.embedder.encode(
                texts, show_progress_bar=False, convert_to_numpy=True
            ).tolist()
            self._collection.upsert(
                ids=[c["id"] for c in all_to_store],
                embeddings=embeddings,
                documents=texts,
                metadatas=[c["metadata"] for c in all_to_store],
            )
            upserted = len(all_to_store)

        self._indexed_repos.add(str(root))
        logger.info(
            "Indexed %s: %d files, %d chunks upserted",
            root,
            len(py_files),
            upserted,
        )
        return {
            "status": "ok",
            "repo_path": str(root),
            "files_scanned": len(py_files),
            "chunks_indexed": upserted,
            "new_chunks": len(new_chunks),
            "updated_chunks": len(update_chunks),
        }

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Semantic search over indexed chunks. Returns list of hit dicts."""
        if not query or not query.strip():
            return []

        count = self._collection.count()
        if count == 0:
            return []

        k = min(top_k, count)
        embedding = self.embedder.encode(
            [query], show_progress_bar=False, convert_to_numpy=True
        ).tolist()

        results = self._collection.query(
            query_embeddings=embedding,
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        hits: List[Dict[str, Any]] = []
        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        for i, chunk_id in enumerate(ids):
            meta = metas[i] if i < len(metas) else {}
            distance = dists[i] if i < len(dists) else None
            hits.append(
                {
                    "id": chunk_id,
                    "document": docs[i] if i < len(docs) else "",
                    "name": meta.get("name", ""),
                    "type": meta.get("type", ""),
                    "file": meta.get("file", ""),
                    "line_start": meta.get("line_start", 0),
                    "line_end": meta.get("line_end", 0),
                    "distance": distance,
                }
            )
        return hits

    def is_indexed(self, repo_path: str) -> bool:
        """Return True if the collection has any documents (repo was indexed)."""
        return self._collection.count() > 0

    # ------------------------------------------------------------------
    # File walking
    # ------------------------------------------------------------------

    def _walk_python_files(self, root: Path):
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d
                for d in dirnames
                if d not in SKIP_DIRS and not d.startswith(".")
            ]
            for name in filenames:
                if name.endswith(".py"):
                    yield Path(dirpath) / name

    # ------------------------------------------------------------------
    # AST extraction via tree-sitter
    # ------------------------------------------------------------------

    def _extract_chunks(self, file_path: Path, root: Path) -> List[Dict[str, Any]]:
        source_bytes = file_path.read_bytes()
        try:
            source_text = source_bytes.decode("utf-8")
        except UnicodeDecodeError:
            source_text = source_bytes.decode("utf-8", errors="replace")

        tree = self._parser.parse(source_bytes)
        rel_path = str(file_path.relative_to(root)).replace("\\", "/")
        chunks: List[Dict[str, Any]] = []

        # Top-level functions and classes
        for node in tree.root_node.children:
            if node.type == "function_definition":
                chunk = self._function_chunk(node, source_text, rel_path)
                if chunk:
                    chunks.append(chunk)
            elif node.type == "class_definition":
                class_chunk, method_chunks = self._class_chunks(
                    node, source_text, rel_path
                )
                if class_chunk:
                    chunks.append(class_chunk)
                chunks.extend(method_chunks)
            elif node.type == "decorated_definition":
                # @decorator-wrapped def/class
                for child in node.children:
                    if child.type == "function_definition":
                        chunk = self._function_chunk(
                            child, source_text, rel_path, decorator_node=node
                        )
                        if chunk:
                            chunks.append(chunk)
                    elif child.type == "class_definition":
                        class_chunk, method_chunks = self._class_chunks(
                            child, source_text, rel_path, decorator_node=node
                        )
                        if class_chunk:
                            chunks.append(class_chunk)
                        chunks.extend(method_chunks)

        return chunks

    def _function_chunk(
        self,
        node,
        source: str,
        rel_path: str,
        decorator_node=None,
        parent_class: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        name = self._child_text(node, "name", source)
        if not name:
            return None

        start_node = decorator_node if decorator_node is not None else node
        line_start = start_node.start_point[0] + 1
        line_end = node.end_point[0] + 1
        body = source[start_node.start_byte : node.end_byte]
        docstring = self._extract_docstring(node, source)
        signature = self._function_signature(node, source)
        qualified = f"{parent_class}.{name}" if parent_class else name
        chunk_type = "method" if parent_class else "function"

        document = (
            f"File: {rel_path}\n"
            f"Type: {chunk_type}\n"
            f"Name: {qualified}\n"
            f"Lines: {line_start}-{line_end}\n"
            f"Signature: {signature}\n"
        )
        if docstring:
            document += f"Docstring: {docstring}\n"
        document += f"Code:\n{body}"

        chunk_id = f"{rel_path}:{chunk_type}:{qualified}:{line_start}"
        return {
            "id": chunk_id,
            "document": document,
            "metadata": {
                "file": rel_path,
                "type": chunk_type,
                "name": qualified,
                "line_start": line_start,
                "line_end": line_end,
                "signature": signature[:500] if signature else "",
                "docstring": (docstring or "")[:500],
            },
        }

    def _class_chunks(
        self,
        node,
        source: str,
        rel_path: str,
        decorator_node=None,
    ):
        name = self._child_text(node, "name", source)
        if not name:
            return None, []

        start_node = decorator_node if decorator_node is not None else node
        line_start = start_node.start_point[0] + 1
        line_end = node.end_point[0] + 1
        body = source[start_node.start_byte : node.end_byte]
        docstring = self._extract_docstring(node, source)

        methods: List[str] = []
        method_chunks: List[Dict[str, Any]] = []
        fields: List[str] = []

        body_node = None
        for child in node.children:
            if child.type == "block":
                body_node = child
                break

        if body_node:
            for child in body_node.children:
                target = child
                dec_node = None
                if child.type == "decorated_definition":
                    dec_node = child
                    for sub in child.children:
                        if sub.type in ("function_definition", "class_definition"):
                            target = sub
                            break

                if target.type == "function_definition":
                    m_name = self._child_text(target, "name", source)
                    if m_name:
                        methods.append(m_name)
                        mc = self._function_chunk(
                            target,
                            source,
                            rel_path,
                            decorator_node=dec_node,
                            parent_class=name,
                        )
                        if mc:
                            method_chunks.append(mc)
                elif target.type == "expression_statement":
                    # Pydantic / typed field: x: int = ...
                    field_info = self._extract_annotated_assignment(target, source)
                    if field_info:
                        fields.append(field_info)
                elif target.type == "assignment":
                    field_info = self._extract_assignment(target, source)
                    if field_info:
                        fields.append(field_info)

        is_model = bool(fields) or self._looks_like_pydantic(node, source)
        chunk_type = "model" if is_model and not methods else "class"
        if is_model and methods:
            chunk_type = "class"  # hybrid — still a class with methods

        methods_str = ", ".join(methods) if methods else "(none)"
        fields_str = ", ".join(fields) if fields else ""

        document = (
            f"File: {rel_path}\n"
            f"Type: {chunk_type}\n"
            f"Name: {name}\n"
            f"Lines: {line_start}-{line_end}\n"
            f"Methods: {methods_str}\n"
        )
        if fields_str:
            document += f"Fields: {fields_str}\n"
        if docstring:
            document += f"Docstring: {docstring}\n"
        document += f"Code:\n{body}"

        chunk_id = f"{rel_path}:{chunk_type}:{name}:{line_start}"
        class_chunk = {
            "id": chunk_id,
            "document": document,
            "metadata": {
                "file": rel_path,
                "type": chunk_type,
                "name": name,
                "line_start": line_start,
                "line_end": line_end,
                "signature": f"class {name}",
                "docstring": (docstring or "")[:500],
                "methods": methods_str[:500],
                "fields": fields_str[:500],
            },
        }
        return class_chunk, method_chunks

    # ------------------------------------------------------------------
    # Node helpers
    # ------------------------------------------------------------------

    def _child_text(self, node, field_name: str, source: str) -> Optional[str]:
        child = node.child_by_field_name(field_name)
        if child is None:
            return None
        return source[child.start_byte : child.end_byte]

    def _function_signature(self, node, source: str) -> str:
        name = self._child_text(node, "name", source) or "unknown"
        params = node.child_by_field_name("parameters")
        params_text = (
            source[params.start_byte : params.end_byte] if params else "()"
        )
        ret = node.child_by_field_name("return_type")
        ret_text = f" -> {source[ret.start_byte : ret.end_byte]}" if ret else ""
        return f"def {name}{params_text}{ret_text}"

    def _extract_docstring(self, node, source: str) -> Optional[str]:
        """Pull the first string expression from a function/class body."""
        body = None
        for child in node.children:
            if child.type == "block":
                body = child
                break
        if body is None or not body.children:
            return None

        first = body.children[0]
        # Skip comments / newlines
        for child in body.children:
            if child.type == "expression_statement":
                first = child
                break
            if child.type not in ("comment", "\n"):
                break

        if first.type != "expression_statement":
            return None
        if not first.children:
            return None
        string_node = first.children[0]
        if string_node.type not in ("string", "concatenated_string"):
            return None
        raw = source[string_node.start_byte : string_node.end_byte]
        # Strip quotes / triple quotes
        if raw.startswith('"""') or raw.startswith("'''"):
            raw = raw[3:-3] if len(raw) >= 6 else raw
        elif (raw.startswith('"') and raw.endswith('"')) or (
            raw.startswith("'") and raw.endswith("'")
        ):
            raw = raw[1:-1]
        return raw.strip()[:800] or None

    def _extract_annotated_assignment(self, node, source: str) -> Optional[str]:
        text = source[node.start_byte : node.end_byte].strip()
        # Match patterns like: email: EmailStr = Field(...)
        if ":" in text and not text.startswith("#"):
            # Keep first line only for readability
            first_line = text.split("\n")[0].strip()
            if first_line and not first_line.startswith(("'''", '"""', "pass")):
                return first_line[:200]
        return None

    def _extract_assignment(self, node, source: str) -> Optional[str]:
        text = source[node.start_byte : node.end_byte].strip().split("\n")[0]
        if text and not text.startswith(("#", "'''", '"""')):
            return text[:200]
        return None

    def _looks_like_pydantic(self, node, source: str) -> bool:
        # Check superclasses for BaseModel / Enum
        for child in node.children:
            if child.type == "argument_list":
                args = source[child.start_byte : child.end_byte]
                if any(
                    marker in args
                    for marker in ("BaseModel", "Enum", "BaseSettings")
                ):
                    return True
        return False

    # ------------------------------------------------------------------
    # stdlib ast fallback (when tree-sitter is not installed)
    # ------------------------------------------------------------------

    def _extract_chunks_ast(
        self, file_path: Path, root: Path
    ) -> List[Dict[str, Any]]:
        source_text = file_path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(source_text)
        except SyntaxError as exc:
            logger.warning("AST parse error in %s: %s", file_path, exc)
            return []

        rel_path = str(file_path.relative_to(root)).replace("\\", "/")
        lines = source_text.splitlines()
        chunks: List[Dict[str, Any]] = []

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                chunk = self._ast_function_chunk(node, lines, rel_path)
                if chunk:
                    chunks.append(chunk)
            elif isinstance(node, ast.ClassDef):
                class_chunk, method_chunks = self._ast_class_chunks(
                    node, lines, rel_path
                )
                if class_chunk:
                    chunks.append(class_chunk)
                chunks.extend(method_chunks)

        return chunks

    def _ast_source_segment(
        self, node: ast.AST, lines: List[str]
    ) -> str:
        start = (node.lineno or 1) - 1
        end = node.end_lineno or node.lineno or start + 1
        return "\n".join(lines[start:end])

    def _ast_function_signature(self, node: ast.AST) -> str:
        try:
            return ast.unparse(node).split("\n")[0]
        except Exception:  # noqa: BLE001
            name = getattr(node, "name", "unknown")
            return f"def {name}(...)"

    def _ast_function_chunk(
        self,
        node: ast.AST,
        lines: List[str],
        rel_path: str,
        parent_class: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        name = getattr(node, "name", None)
        if not name:
            return None
        line_start = node.lineno or 1
        line_end = node.end_lineno or line_start
        body = self._ast_source_segment(node, lines)
        docstring = ast.get_docstring(node) or ""
        signature = self._ast_function_signature(node)
        qualified = f"{parent_class}.{name}" if parent_class else name
        chunk_type = "method" if parent_class else "function"

        document = (
            f"File: {rel_path}\n"
            f"Type: {chunk_type}\n"
            f"Name: {qualified}\n"
            f"Lines: {line_start}-{line_end}\n"
            f"Signature: {signature}\n"
        )
        if docstring:
            document += f"Docstring: {docstring}\n"
        document += f"Code:\n{body}"

        chunk_id = f"{rel_path}:{chunk_type}:{qualified}:{line_start}"
        return {
            "id": chunk_id,
            "document": document,
            "metadata": {
                "file": rel_path,
                "type": chunk_type,
                "name": qualified,
                "line_start": line_start,
                "line_end": line_end,
                "signature": signature[:500],
                "docstring": docstring[:500],
            },
        }

    def _ast_class_chunks(
        self, node: ast.ClassDef, lines: List[str], rel_path: str
    ):
        name = node.name
        line_start = node.lineno or 1
        line_end = node.end_lineno or line_start
        body = self._ast_source_segment(node, lines)
        docstring = ast.get_docstring(node) or ""

        methods: List[str] = []
        method_chunks: List[Dict[str, Any]] = []
        fields: List[str] = []

        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                methods.append(item.name)
                mc = self._ast_function_chunk(
                    item, lines, rel_path, parent_class=name
                )
                if mc:
                    method_chunks.append(mc)
            elif isinstance(item, ast.AnnAssign) and isinstance(
                item.target, ast.Name
            ):
                try:
                    fields.append(ast.unparse(item).split("\n")[0][:200])
                except Exception:  # noqa: BLE001
                    fields.append(item.target.id)
            elif isinstance(item, ast.Assign):
                for t in item.targets:
                    if isinstance(t, ast.Name):
                        fields.append(t.id)

        base_names = []
        for base in node.bases:
            try:
                base_names.append(ast.unparse(base))
            except Exception:  # noqa: BLE001
                pass
        is_model = bool(fields) or any(
            b in ("BaseModel", "Enum", "BaseSettings")
            or b.endswith((".BaseModel", ".Enum"))
            for b in base_names
        )
        chunk_type = "model" if is_model and not methods else "class"
        if is_model and methods:
            chunk_type = "class"

        methods_str = ", ".join(methods) if methods else "(none)"
        fields_str = ", ".join(fields) if fields else ""

        document = (
            f"File: {rel_path}\n"
            f"Type: {chunk_type}\n"
            f"Name: {name}\n"
            f"Lines: {line_start}-{line_end}\n"
            f"Methods: {methods_str}\n"
        )
        if fields_str:
            document += f"Fields: {fields_str}\n"
        if docstring:
            document += f"Docstring: {docstring}\n"
        document += f"Code:\n{body}"

        chunk_id = f"{rel_path}:{chunk_type}:{name}:{line_start}"
        class_chunk = {
            "id": chunk_id,
            "document": document,
            "metadata": {
                "file": rel_path,
                "type": chunk_type,
                "name": name,
                "line_start": line_start,
                "line_end": line_end,
                "signature": f"class {name}",
                "docstring": docstring[:500],
                "methods": methods_str[:500],
                "fields": fields_str[:500],
            },
        }
        return class_chunk, method_chunks
