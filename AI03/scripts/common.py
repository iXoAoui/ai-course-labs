from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from lxml import etree
from scipy.sparse import hstack
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import Normalizer, normalize

ROOT = Path(__file__).resolve().parents[1]
WEPS_ROOT = ROOT / "data" / "raw" / "weps" / "weps-1"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
SYSTEMS_DIR = REPORTS_DIR / "systems"
OFFICIAL_EVAL_DIR = REPORTS_DIR / "official_eval"

TEXT_SUFFIXES = {"", ".html", ".htm", ".xhtml", ".txt", ".xml", ".php", ".asp", ".aspx"}
SKIP_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".ico", ".svg", ".css", ".js",
    ".pdf", ".zip", ".gz", ".rar", ".7z", ".mp3", ".mp4", ".avi", ".mov",
    ".woff", ".woff2", ".ttf", ".eot", ".class", ".jar", ".exe", ".dll",
}


def ensure_dirs() -> None:
    for path in [PROCESSED_DIR, REPORTS_DIR, FIGURES_DIR, TABLES_DIR, SYSTEMS_DIR, OFFICIAL_EVAL_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def normalize_name_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def person_key_from_path(path: Path) -> str:
    name = path.name
    if name.endswith(".clust.xml"):
        return name[:-10]
    if name.endswith(".xml"):
        return name[:-4]
    return path.stem


def parse_xml(path: Path) -> etree._Element:
    parser = etree.XMLParser(recover=True, remove_blank_text=True, huge_tree=True)
    return etree.parse(str(path), parser).getroot()


def _node_text(node: etree._Element, names: Iterable[str]) -> str:
    names = {n.lower() for n in names}
    for child in node.iterchildren():
        tag = child.tag.split("}")[-1].lower() if isinstance(child.tag, str) else ""
        if tag in names:
            return normalize_spaces(" ".join(child.itertext()))
    return ""


def parse_description(xml_path: Path) -> tuple[str, list[dict]]:
    """读取 WePS description XML。兼容只有 rank/url 属性以及含 title/snippet 子节点的版本。"""
    root = parse_xml(xml_path)
    person_key = person_key_from_path(xml_path)
    person_name = normalize_spaces(root.get("search_string") or person_key.replace("_", " "))
    docs: list[dict] = []
    for doc in root.xpath(".//*[local-name()='doc']"):
        rank_raw = doc.get("rank")
        if rank_raw is None:
            continue
        try:
            rank = int(rank_raw)
        except ValueError:
            continue
        url = normalize_spaces(doc.get("url") or _node_text(doc, ["url"]))
        title = normalize_spaces(doc.get("title") or _node_text(doc, ["title"]))
        snippet = normalize_spaces(
            doc.get("snippet")
            or doc.get("summary")
            or _node_text(doc, ["snippet", "summary", "description"])
        )
        docs.append(
            {
                "person_key": person_key,
                "person_name": person_name,
                "doc_rank": rank,
                "url": url,
                "description_title": title,
                "description_snippet": snippet,
            }
        )
    docs.sort(key=lambda x: x["doc_rank"])
    return person_name, docs


def locate_person_dir(web_root: Path, person_key: str) -> Path | None:
    if not web_root.is_dir():
        return None
    variants = {
        person_key,
        person_key.replace("_", " "),
        person_key.lower(),
        person_key.replace("_", "-")
    }
    for variant in variants:
        candidate = web_root / variant
        if candidate.is_dir():
            return candidate
    target = normalize_name_key(person_key)
    for child in web_root.iterdir():
        if child.is_dir() and normalize_name_key(child.name) == target:
            return child
    return None


def _file_priority(path: Path) -> tuple[int, int]:
    suffix = path.suffix.lower()
    if suffix in SKIP_SUFFIXES:
        return (-1000, 0)
    if suffix in {".html", ".htm", ".xhtml"}:
        kind = 5
    elif suffix in {".txt", ".xml"}:
        kind = 4
    elif suffix == "":
        kind = 3
    elif suffix in TEXT_SUFFIXES:
        kind = 2
    else:
        kind = 0
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    return kind, size


def index_person_pages(person_dir: Path | None) -> dict[int, Path]:
    """把某个人名目录下的网页文件按搜索 rank 建索引。

    兼容常见结构：person/rank/index.html、person/rank、person/rank.html。
    """
    if person_dir is None or not person_dir.is_dir():
        return {}
    candidates: dict[int, list[Path]] = defaultdict(list)
    for path in person_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() in SKIP_SUFFIXES:
            continue
        try:
            rel = path.relative_to(person_dir)
        except ValueError:
            continue
        rank: int | None = None
        for part in rel.parts[:-1]:
            if part.isdigit():
                rank = int(part)
                break
        if rank is None and path.stem.isdigit():
            rank = int(path.stem)
        if rank is None:
            match = re.match(r"^(\d+)(?:\D|$)", path.name)
            if match:
                rank = int(match.group(1))
        if rank is not None:
            candidates[rank].append(path)

    result: dict[int, Path] = {}
    for rank, files in candidates.items():
        files = sorted(files, key=_file_priority, reverse=True)
        if files and _file_priority(files[0])[0] >= 0:
            result[rank] = files[0]
    return result


def decode_bytes(raw: bytes) -> str:
    for encoding in ["utf-8", "gb18030", "latin-1", "cp1252"]:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def extract_page_fields(path: Path | None) -> tuple[str, str, str]:
    if path is None or not path.is_file():
        return "", "", ""
    try:
        raw = path.read_bytes()
    except OSError:
        return "", "", ""
    if not raw or raw.count(b"\x00") > max(2, len(raw) // 20):
        return "", "", ""
    text = decode_bytes(raw)
    try:
        soup = BeautifulSoup(text, "lxml")
    except Exception:
        soup = BeautifulSoup(text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "canvas", "form", "nav"]):
        tag.decompose()
    title = normalize_spaces(soup.title.get_text(" ", strip=True) if soup.title else "")
    meta_description = ""
    meta = soup.find("meta", attrs={"name": re.compile(r"^description$", re.I)})
    if meta and meta.get("content"):
        meta_description = normalize_spaces(str(meta.get("content")))
    body = normalize_spaces(soup.get_text(" ", strip=True))
    return title[:1500], meta_description[:3000], body[:120000]


def url_features(url: str) -> tuple[str, str]:
    try:
        parsed = urlparse(url)
    except ValueError:
        return "", ""
    domain = (parsed.netloc or "").lower().split("@")[(-1)].split(":")[0]
    if domain.startswith("www."):
        domain = domain[4:]
    path_text = unquote((parsed.path or "") + " " + (parsed.query or ""))
    path_text = normalize_spaces(re.sub(r"[^A-Za-z0-9]+", " ", path_text))
    domain_token = "domain_" + re.sub(r"[^a-z0-9]+", "_", domain) if domain else ""
    return domain, normalize_spaces(f"{domain_token} {path_text}")


def make_final_text(title: str, snippet: str, body: str, url: str) -> tuple[str, str]:
    domain, url_text = url_features(url)
    # 标题、摘要和域名重复，形成简单且可解释的字段权重。
    chunks = [title] * 3 + [snippet] * 2 + [url_text] * 2 + [body]
    return normalize_spaces(" ".join(x for x in chunks if x)), domain


def parse_clustering(path: Path) -> tuple[dict[int, set[str]], set[int]]:
    """返回 rank -> gold entity 集合，以及 discarded rank 集合。"""
    root = parse_xml(path)
    memberships: dict[int, set[str]] = defaultdict(set)
    discarded: set[int] = set()
    for entity in root.xpath(".//*[local-name()='entity']"):
        entity_id = str(entity.get("id") or len(memberships))
        for doc in entity.xpath("./*[local-name()='doc']"):
            try:
                memberships[int(doc.get("rank"))].add(entity_id)
            except (TypeError, ValueError):
                continue
    for doc in root.xpath(".//*[local-name()='discarded']/*[local-name()='doc']"):
        try:
            discarded.add(int(doc.get("rank")))
        except (TypeError, ValueError):
            continue
    return dict(memberships), discarded


def truth_dir_for_split(split: str) -> Path:
    split_dir = WEPS_ROOT / split
    if split == "test":
        official = split_dir / "truth_files" / "official_annotation"
        if official.is_dir():
            return official
    return split_dir / "truth_files"


def write_clustering(output_path: Path, rank_to_label: dict[int, int | str]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    root = etree.Element("clustering")
    label_to_ranks: dict[str, list[int]] = defaultdict(list)
    for rank, label in rank_to_label.items():
        label_to_ranks[str(label)].append(int(rank))
    for new_id, (_, ranks) in enumerate(sorted(label_to_ranks.items(), key=lambda x: min(x[1]))):
        entity = etree.SubElement(root, "entity", id=str(new_id))
        for rank in sorted(ranks):
            etree.SubElement(entity, "doc", rank=str(rank))
    etree.ElementTree(root).write(
        str(output_path), encoding="UTF-8", xml_declaration=True, pretty_print=True
    )


def load_system_dir(system_dir: Path) -> dict[str, dict[int, str]]:
    result: dict[str, dict[int, str]] = {}
    for path in sorted(system_dir.glob("*.clust.xml")):
        memberships, _ = parse_clustering(path)
        rank_to_label: dict[int, str] = {}
        for rank, labels in memberships.items():
            if labels:
                rank_to_label[rank] = sorted(labels)[0]
        result[person_key_from_path(path)] = rank_to_label
    return result


def harmonic_mean(a: float, b: float) -> float:
    return 0.0 if a + b == 0 else 2 * a * b / (a + b)


def evaluate_name(
    gold_memberships: dict[int, set[str]], pred_map: dict[int, str | int]
) -> dict[str, float]:
    """本地单成员近似评价。

    WePS 金标准允许一个网页属于多个实体；这里为了训练集调参，重叠文档取排序后的
    第一个 gold entity。最终报告以官方 Java scorer 的扩展 B-Cubed 为准。
    """
    ranks = sorted(gold_memberships)
    if not ranks:
        return {
            "n_docs": 0, "true_clusters": 0, "pred_clusters": 0, "overlap_docs": 0,
            "purity": 0.0, "inverse_purity": 0.0, "purity_ip_f": 0.0,
            "b3_precision": 0.0, "b3_recall": 0.0, "b3_f": 0.0,
        }
    true = {r: sorted(gold_memberships[r])[0] for r in ranks}
    pred = {r: str(pred_map.get(r, f"__missing_{r}")) for r in ranks}
    true_clusters: dict[str, set[int]] = defaultdict(set)
    pred_clusters: dict[str, set[int]] = defaultdict(set)
    for rank in ranks:
        true_clusters[true[rank]].add(rank)
        pred_clusters[pred[rank]].add(rank)

    n = len(ranks)
    purity = sum(max(len(cluster & t) for t in true_clusters.values()) for cluster in pred_clusters.values()) / n
    inverse_purity = sum(max(len(cluster & p) for p in pred_clusters.values()) for cluster in true_clusters.values()) / n

    b3p_values = []
    b3r_values = []
    for rank in ranks:
        intersection = len(pred_clusters[pred[rank]] & true_clusters[true[rank]])
        b3p_values.append(intersection / len(pred_clusters[pred[rank]]))
        b3r_values.append(intersection / len(true_clusters[true[rank]]))
    b3p = float(np.mean(b3p_values))
    b3r = float(np.mean(b3r_values))
    return {
        "n_docs": n,
        "true_clusters": len(true_clusters),
        "pred_clusters": len(pred_clusters),
        "overlap_docs": sum(1 for labels in gold_memberships.values() if len(labels) > 1),
        "purity": purity,
        "inverse_purity": inverse_purity,
        "purity_ip_f": harmonic_mean(purity, inverse_purity),
        "b3_precision": b3p,
        "b3_recall": b3r,
        "b3_f": harmonic_mean(b3p, b3r),
    }


def remove_query_name(text: str, person_name: str) -> str:
    cleaned = text or ""
    tokens = [t for t in re.findall(r"[A-Za-z]+", person_name) if len(t) > 2]
    phrases = [person_name] + tokens
    for phrase in sorted(set(phrases), key=len, reverse=True):
        cleaned = re.sub(rf"\b{re.escape(phrase)}\b", " ", cleaned, flags=re.I)
    return normalize_spaces(cleaned)


def build_feature_matrix(
    texts: list[str],
    person_name: str,
    use_svd: bool = False,
    svd_dim: int = 50,
    use_char: bool = False,
) -> np.ndarray:
    cleaned = [remove_query_name(t, person_name) for t in texts]
    if not any(cleaned):
        cleaned = [t or "empty_document" for t in texts]

    word_vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        max_df=1.0,
        max_features=18000,
        sublinear_tf=True,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_\-]{1,}\b",
    )
    try:
        x_word = word_vectorizer.fit_transform(cleaned)
    except ValueError:
        # 全部变成停用词时，用字符特征兜底。
        fallback = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
        x_word = fallback.fit_transform([t or f"doc_{i}" for i, t in enumerate(texts)])

    x = x_word
    if use_char:
        char_vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=1, max_features=8000, sublinear_tf=True
        )
        x_char = char_vectorizer.fit_transform(cleaned)
        x = hstack([x_word * 0.8, x_char * 0.2], format="csr")

    if use_svd:
        n_components = min(svd_dim, x.shape[0] - 1, x.shape[1] - 1)
        if n_components >= 2:
            x_dense = TruncatedSVD(n_components=n_components, random_state=42).fit_transform(x)
            x_dense = Normalizer(copy=False).fit_transform(x_dense)
        else:
            x_dense = x.toarray()
    else:
        x_dense = x.toarray()

    # cosine 距离不接受零向量；给零向量附加独立的一维。
    norms = np.linalg.norm(x_dense, axis=1)
    zero_rows = np.flatnonzero(norms == 0)
    if len(zero_rows):
        extra = np.zeros((x_dense.shape[0], len(zero_rows)), dtype=float)
        for j, row in enumerate(zero_rows):
            extra[row, j] = 1.0
        x_dense = np.hstack([x_dense, extra])
    return normalize(x_dense, norm="l2")


def cluster_feature_matrix(x: np.ndarray, threshold: float) -> np.ndarray:
    n_docs = x.shape[0]
    if n_docs == 0:
        return np.array([], dtype=int)
    if n_docs == 1:
        return np.array([0], dtype=int)
    model = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=float(threshold),
        metric="cosine",
        linkage="average",
        compute_full_tree=True,
    )
    raw_labels = model.fit_predict(x)
    # 按该簇最小文档下标重编号，便于复现实验输出。
    order = sorted(set(raw_labels), key=lambda label: int(np.flatnonzero(raw_labels == label)[0]))
    mapping = {label: i for i, label in enumerate(order)}
    return np.array([mapping[label] for label in raw_labels], dtype=int)


def dataframe_to_prediction(group: pd.DataFrame, labels: Iterable[int]) -> dict[int, int]:
    return {int(rank): int(label) for rank, label in zip(group["doc_rank"].tolist(), labels)}


def macro_average(per_name: pd.DataFrame) -> dict[str, float]:
    metric_cols = [
        "purity", "inverse_purity", "purity_ip_f", "b3_precision", "b3_recall", "b3_f",
        "true_clusters", "pred_clusters", "n_docs", "overlap_docs",
    ]
    result: dict[str, float] = {}
    for col in metric_cols:
        if col in per_name:
            result[col] = float(per_name[col].mean())
    return result
