"""
Recherche de marchés/documents similaires par cosinus similarité, fusionnée
depuis deux sources :
- HISTORIQUE_COLLECTION (Chroma) : marches_publics_normalise.json, embeddings BGE-M3
- Corpus PDF (Kaggle) : via faiss_rag_service, embeddings e5 mis en cache mémoire
"""
import numpy as np
import logging
from ..models import Marche
from .vector_store import get_collection, HISTORIQUE_COLLECTION
from .ingestion_service import _marche_to_text
from .embeddings_service import embeddings_service
from .faiss_rag_service import search_faiss

logger = logging.getLogger(__name__)


def _cosine_sim_matrix(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    query_norm = np.linalg.norm(query_vec)
    if query_norm == 0 or matrix.size == 0:
        return np.zeros(matrix.shape[0] if matrix.size else 0)
    matrix_norms = np.linalg.norm(matrix, axis=1)
    matrix_norms[matrix_norms == 0] = 1e-10
    return (matrix @ query_vec) / (matrix_norms * query_norm)


def _search_historique(marche_text: str, exclude_id, top_n: int) -> list:
    collection = get_collection(HISTORIQUE_COLLECTION)
    if collection.count() == 0:
        return []

    query_embedding = np.array(embeddings_service.embed(marche_text))
    data = collection.get(include=["embeddings", "documents"])
    ids = data.get("ids", [])
    embeddings = np.array(data.get("embeddings", []))
    documents = data.get("documents", [])

    if len(ids) == 0:
        return []

    sims = _cosine_sim_matrix(query_embedding, embeddings)
    results = [
        {"id": cid, "score": float(sims[i]), "text": documents[i]}
        for i, cid in enumerate(ids) if cid != str(exclude_id)
    ]
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:top_n]


def _search_corpus(marche_text: str, top_n: int) -> list:
    """
    Utilise faiss_rag_service.search_faiss (cache mémoire, plus rapide que de
    recharger les embeddings à chaque appel via Chroma).
    """
    try:
        # min_score=0.0 : on garde tous les résultats, le tri/troncature top_n suffit ;
        # le seuil par défaut (0.25) de search_faiss est pensé pour le chat, pas pour
        # cette comparaison marché-à-marché où on veut voir le classement complet.
        hits = search_faiss(marche_text, top_k=top_n, min_score=0.0)
    except FileNotFoundError as e:
        logger.warning(f"Corpus PDF (faiss_rag) indisponible: {e}")
        return []
    except Exception as e:
        logger.error(f"Erreur recherche corpus PDF (faiss_rag): {e}")
        return []

    return [
        {"score": h["score"], "text": h["text"], "metadata": h.get("metadata", {}),
         "index": h.get("index")}
        for h in hits
    ]


def _norm_ref(ref: str) -> str:
    """« N° 2026-TEST-009-A/MSHP » et « 2026-test-009-a/mshp » -> même clé."""
    import re
    ref = (ref or "").upper()
    ref = re.sub(r"^\s*N\s*[°ºO]?\s*", "", ref)
    ref = re.sub(r"[\u2010-\u2015\u2212]", "-", ref)
    return re.sub(r"[^A-Z0-9]", "", ref)


def find_similar_marches(marche: Marche, top_n: int = 5) -> list:
    """
    Retourne les documents/marchés les plus similaires (cosinus), fusionnés depuis
    l'historique structuré (Chroma) ET le corpus PDF (faiss_rag_service), triés
    par score décroissant.
    """
    try:
        raw = marche.raw_data or {
            'reference': marche.reference, 'entite': marche.entite, 'objet': marche.objet,
            'type_procedure': marche.type_procedure, 'financement': marche.financement,
        }
        marche_text = _marche_to_text(raw)

        # On demande plus de résultats que nécessaire : certains seront des doublons.
        hist_results = _search_historique(marche_text, marche.id, top_n * 3)
        corpus_results = _search_corpus(marche_text, top_n)

        marche_ids = [r["id"] for r in hist_results]
        marches_by_id = {str(m.id): m for m in Marche.objects.filter(id__in=marche_ids)}

        enriched = []
        for r in hist_results:
            m = marches_by_id.get(r["id"])
            ref = m.reference if m else ""
            if not ref:
                for morceau in (r["text"] or "").split("|"):
                    if morceau.strip().startswith("Référence"):
                        ref = morceau.split(":", 1)[-1].strip()
            enriched.append({
                "source": "Historique des marchés",
                "score_pct": round(r["score"] * 100, 1),
                "marche": m,
                "text": r["text"],
                "ref_key": _norm_ref(ref),
                "lien": {"kind": "historique", "id": r["id"]},
            })
        for r in corpus_results:
            meta = r.get("metadata", {}) or {}
            fichier = meta.get("source_pdf") or meta.get("source") or meta.get("pdf") or ""
            page = meta.get("page", "")
            enriched.append({
                "source": f"Quotidien des marchés publics — {fichier}" + (f", page {page}" if page else ""),
                "score_pct": round(r["score"] * 100, 1),
                "marche": None,
                "text": r["text"],
                "ref_key": "",
                "lien": {"kind": "corpus", "file": fichier, "page": page, "idx": r.get("index")},
            })

        enriched.sort(key=lambda e: e["score_pct"], reverse=True)

        # Dédoublonnage : même référence (avec/sans « N° ») ou marché analysé lui-même
        ref_courante = _norm_ref(marche.reference)
        vus, uniques = set(), []
        for e in enriched:
            k = e["ref_key"]
            if k and (k == ref_courante or k in vus):
                continue
            if k:
                vus.add(k)
            uniques.append(e)
        return uniques[:top_n]

    except Exception as e:
        logger.error(f"Erreur recherche marchés similaires (cosinus): {e}")
        return []