from .common import RAGBaseline
from ..index.graph import counterparts
from ..nlp.section_ner import extract_sections


class BM25RAG(RAGBaseline):
    name = "bm25"

    def search(self, query):
        return self.index.bm25_plain.search(query, 30)


class BM25ExpandedRAG(RAGBaseline):
    """Fair, strong competitive baseline: Robertson BM25 with IPC<->BNS statutory query expansion."""
    name = "bm25_expanded"

    def expand_query(self, query: str) -> str:
        terms = [query]
        for ref in extract_sections(query):
            if ref.code and ref.section:
                sid = f"{ref.code}_{ref.section}"
                cps = counterparts(self.res.graph, sid)
                for cp_id, _ in cps:
                    if "_" in cp_id:
                        code, num = cp_id.split("_", 1)
                        terms.append(f"{code} Section {num}")
                        terms.append(f"{code} {num}")
                    st = self.res.store.by_id.get(cp_id)
                    if st and st.title:
                        terms.append(st.title)
        return " ".join(terms)

    def search(self, query: str):
        expanded = self.expand_query(query)
        return self.index.bm25_plain.search(expanded, 30)
