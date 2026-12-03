import json
import logging
import tempfile
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


logger = logging.getLogger(__name__)
PROJECT_DIR = Path(__file__).resolve().parent


class ManualRetriever:
    """维修手册的本地向量检索器。"""

    def __init__(
        self,
        manual_path: str | Path = "manual.txt",
        index_path: str | Path = "data/manual.index",
    ) -> None:
        self.manual_path = Path(manual_path)
        self.index_path = Path(index_path)

        if not self.manual_path.is_absolute():
            self.manual_path = PROJECT_DIR / self.manual_path
        if not self.index_path.is_absolute():
            self.index_path = PROJECT_DIR / self.index_path

        self.chunks: list[str] = []
        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 4),
            lowercase=False,
            norm="l2",
        )
        self.index = None

        self._build_index()

    def _load_manual(self) -> list[str]:
        """读取手册，并按空行拆分为独立知识片段。"""

        if not self.manual_path.exists():
            raise FileNotFoundError(
                f"找不到维修手册：{self.manual_path.resolve()}"
            )

        text = self.manual_path.read_text(
            encoding="utf-8-sig"
        ).strip()

        if not text:
            raise ValueError("维修手册内容为空")

        normalized_text = text.replace("\r\n", "\n")

        chunks = [
            block.strip()
            for block in normalized_text.split("\n\n")
            if block.strip()
        ]

        if not chunks:
            raise ValueError("没有从维修手册中解析出有效内容")

        logger.info("维修手册加载成功，片段数量：%s", len(chunks))
        return chunks

    def _build_index(self) -> None:
        """将手册片段转换成向量并写入 FAISS。"""

        try:
            self.chunks = self._load_manual()

            tfidf_matrix = self.vectorizer.fit_transform(
                self.chunks
            )

            vectors = tfidf_matrix.toarray().astype(
                np.float32
            )

            if vectors.size == 0:
                raise ValueError("TF-IDF 没有生成有效向量")

            # 归一化后，向量内积可作为余弦相似度
            faiss.normalize_L2(vectors)

            dimension = vectors.shape[1]
            self.index = faiss.IndexFlatIP(dimension)
            self.index.add(vectors)

            write_path = self.index_path
            try:
                str(write_path).encode("ascii")
            except UnicodeEncodeError:
                write_path = (
                    Path(tempfile.gettempdir())
                    / "industrial_robot_agent_faiss"
                    / self.index_path.name
                )
            write_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                faiss.write_index(
                    self.index,
                    str(write_path),
                )
            except RuntimeError as exc:
                # 落盘失败时仍保留内存索引，避免中断诊断流程。
                logger.warning("FAISS 索引未落盘，将使用内存索引：%s", exc)

            logger.info(
                "FAISS 索引建立成功：片段=%s，向量维度=%s",
                self.index.ntotal,
                dimension,
            )

        except Exception as exc:
            logger.exception("建立维修手册索引失败")
            raise RuntimeError(
                f"建立维修手册索引失败：{exc}"
            ) from exc

    def search(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.05,
    ) -> list[dict[str, object]]:
        """查询与故障描述最相似的手册片段。"""

        try:
            if not isinstance(query, str):
                raise TypeError("query 必须是字符串")

            query = query.strip()
            if not query:
                raise ValueError("query 不能为空")

            if not isinstance(top_k, int) or top_k <= 0:
                raise ValueError("top_k 必须是正整数")

            if self.index is None:
                raise RuntimeError("FAISS 索引尚未建立")

            query_matrix = self.vectorizer.transform(
                [query]
            )

            query_vector = query_matrix.toarray().astype(
                np.float32
            )

            if np.linalg.norm(query_vector) == 0:
                logger.warning(
                    "查询内容不在当前 TF-IDF 词表中：%s",
                    query,
                )
                return []

            faiss.normalize_L2(query_vector)

            result_count = min(top_k, len(self.chunks))

            scores, indices = self.index.search(
                query_vector,
                result_count,
            )

            matches: list[dict[str, object]] = []

            for rank, (score, chunk_index) in enumerate(
                zip(scores[0], indices[0]),
                start=1,
            ):
                if chunk_index < 0:
                    continue

                score_value = float(score)

                if score_value < min_score:
                    continue

                content = self.chunks[int(chunk_index)]
                title = content.splitlines()[0]

                matches.append(
                    {
                        "rank": rank,
                        "score": round(score_value, 4),
                        "title": title,
                        "content": content,
                    }
                )

            logger.info(
                "手册检索完成：query=%s，结果数=%s",
                query,
                len(matches),
            )

            return matches

        except (TypeError, ValueError) as exc:
            logger.warning("手册检索参数错误：%s", exc)
            raise

        except Exception as exc:
            logger.exception("手册检索失败")
            raise RuntimeError(
                f"手册检索失败：{exc}"
            ) from exc


@lru_cache(maxsize=1)
def get_retriever() -> ManualRetriever:
    """创建一次检索器，后续调用重复使用。"""

    return ManualRetriever()


def search_repair_manual(
    query: str,
    top_k: int = 3,
) -> dict[str, object]:
    """供 Agent 和工具模块调用的统一检索接口。"""

    try:
        retriever = get_retriever()
        matches = retriever.search(
            query=query,
            top_k=top_k,
        )

        if not matches:
            return {
                "ok": False,
                "query": query,
                "matches": [],
                "message": "维修手册中没有找到足够相关的内容",
            }

        return {
            "ok": True,
            "query": query,
            "matches": matches,
        }

    except Exception as exc:
        logger.exception("维修手册接口调用失败")
        return {
            "ok": False,
            "query": query,
            "matches": [],
            "error": str(exc),
        }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    query = "零件表面出现严重划痕应该怎么处理"
    result = search_repair_manual(
        query=query,
        top_k=3,
    )

    print("\n查询内容：")
    print(query)

    print("\n检索结果：")
    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
