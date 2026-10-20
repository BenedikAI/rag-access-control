"""
Ассистент по документам.

Путь вопроса: кеш ответов -> поиск чанков в индексе -> отбор контекста -> модель -> кеш ответов.
"""

import hashlib
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from openai import OpenAI

from answer_cache import AnswerCache
from config import ANSWER_CACHE_DB_PATH, CHROMA_DIR, DATA_DIR, EMBEDDING_CACHE_DB_PATH, access_filter, settings_key
from embedding_cache import EmbeddingCache
from hybrid import merge, promote_codes
from index import ChunkIndex, collection_name_for
from prompts import NO_CONTEXT_ANSWER, SYSTEM_PROMPT, USER_PROMPT, build_messages, split_sources

# Настройки, от которых зависит ответ на вопрос: входят в ключ кеша ответов
ANSWER_SETTINGS = ("model", "temperature", "top_k", "context_budget", "score_threshold", "search_mode",
                   "embedding_model")
# Наибольшая длина ответа модели в токенах
MAX_ANSWER_TOKENS = 500


class Assistant:
    """Ассистент, который отвечает на вопросы по базе документов."""

    def __init__(self, settings: Dict[str, Any], rules: Dict[str, Any], levels: Dict[str, str],
                 own_rows: Dict[str, Tuple[str, ...]], role: str, user_id: str,
                 log: Callable[[str], None] = print):
        """
        Args:
            settings: настройки из config.get_settings
            rules: правила нарезки из config.load_rules
            levels, own_rows: уровни доступа файлов и файлы со своими строками из config.load_levels
            role: роль пользователя (ключ config.ROLES); приходит от входа, из текста вопроса не берётся
            user_id: ID пользователя от входа; по нему находятся его строки
            log: куда писать ход работы; чтобы ассистент молчал, передайте функцию, которая ничего не делает
        """
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY не задан: создайте файл .env по образцу env.example")

        self.settings = settings
        self.log = log
        # Что видит роль: уровни и свои строки. Поиск идёт только среди этого
        self.access = access_filter(role, user_id)
        self.openai = OpenAI(api_key=api_key)

        self.index = ChunkIndex(
            name=collection_name_for(settings),
            directory=CHROMA_DIR,
            embedding_model=settings["embedding_model"],
            api_key=api_key,
            embedding_base_url=settings["embedding_base_url"],
            embedding_cache=EmbeddingCache(str(EMBEDDING_CACHE_DB_PATH)),
            log=log
        )
        # Сведения о сборке базы: сколько чанков, пересобиралась ли, сколько векторов из кеша
        self.build_info = self.index.sync(
            DATA_DIR, rules,
            uniform=settings["chunking_mode"] == "uniform",
            clean=settings["clean_text"],
            levels=levels,
            own_rows=own_rows
        )

        # Область кеша ответов: настройки, текст промпта, отпечаток базы, роль и ID. Ответ, полученный при других
        # настройках, с другим промптом, по другим документам или другим пользователем, в кеше не находится.
        # Без роли и ID кеш отдавал ответ одного пользователя другому: «сколько я заработал» у W-002
        # возвращал цифры W-001 (риск 6)
        prompt_digest = hashlib.sha256(
            f"{SYSTEM_PROMPT}|{USER_PROMPT}|{MAX_ANSWER_TOKENS}".encode("utf-8")
        ).hexdigest()[:16]
        self.answers = AnswerCache(
            str(ANSWER_CACHE_DB_PATH),
            scope=(f"{settings_key(settings, ANSWER_SETTINGS)}|prompt={prompt_digest}"
                   f"|docs={self.build_info['fingerprint']}|role={role}|id={user_id}")
        )

    def select_context(self, found: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Отбор чанков для контекста из найденных поиском.

        Чанки слабее порога схожести отбрасываются. Если задан бюджет контекста,
        лучшие чанки набираются, пока помещаются в бюджет: мелких войдёт больше, крупных меньше.

        Args:
            found: чанки от поиска, от самого похожего к наименее похожему

        Returns:
            чанки, которые пойдут в промпт
        """
        threshold = self.settings["score_threshold"]
        if threshold is not None:
            found = [chunk for chunk in found if chunk["similarity"] >= threshold]

        budget = self.settings["context_budget"]
        if budget is None:
            return found

        selected = []
        used = 0
        for chunk in found:
            # Первый чанк берётся всегда, даже если он один больше бюджета
            if selected and used + len(chunk["text"]) > budget:
                break
            selected.append(chunk)
            used += len(chunk["text"])
        return selected

    def ask(self, question: str, use_cache: bool = True) -> Dict[str, Any]:
        """
        Ответ на вопрос.

        Args:
            question: вопрос пользователя
            use_cache: брать ли готовый ответ из кеша и сохранять ли новый

        Returns:
            словарь: question, answer (без строки источников), cited (файлы, на которые сослалась модель),
            from_cache, context (чанки в промпте), found (все найденные чанки),
            model_called, usage (токены запроса и ответа), timing (секунды: search, generation, total)
        """
        started = time.perf_counter()

        if use_cache:
            cached = self.answers.get(question)
            if cached:
                self.log("Ответ взят из кеша")
                # В кеше лежит ответ модели как есть: строка источников отделяется при чтении
                answer, cited = split_sources(cached["answer"], cached["sources"])
                return {
                    "question": question,
                    "answer": answer,
                    "cited": cited,
                    "from_cache": True,
                    "saved_at": cached["saved_at"],
                    "context": cached["sources"],
                    "found": [],
                    "model_called": False,
                    "usage": None,
                    "timing": {"search": 0.0, "generation": 0.0, "total": time.perf_counter() - started}
                }

        search_started = time.perf_counter()
        if self.settings["search_mode"] == "hybrid":
            # Поиск по смыслу по всем чанкам, затем слияние с поиском по словам (hybrid.py)
            found = merge(question, self.index.search(question, limit=self.index.collection.count(),
                                                      where=self.access),
                          limit=self.settings["top_k"])
        else:
            # Поиск по всем чанкам, чтобы чанк с кодом из вопроса нашёлся, даже если по смыслу он далеко
            found = promote_codes(question, self.index.search(question, limit=self.index.collection.count(),
                                                              where=self.access))
            found = found[:self.settings["top_k"]]
        search_seconds = time.perf_counter() - search_started

        context = self.select_context(found)
        self.log(f"Найдено чанков: {len(found)}, в контекст отобрано: {len(context)}")

        usage: Optional[Dict[str, int]] = None
        generation_seconds = 0.0
        if context:
            generation_started = time.perf_counter()
            answer, usage = self._generate(question, context)
            generation_seconds = time.perf_counter() - generation_started
        else:
            self.log("Ни один чанк не прошёл отбор: модель не вызывается")
            answer = NO_CONTEXT_ANSWER

        if use_cache:
            self.answers.put(
                question, answer,
                [{"source": chunk["source"], "text": chunk["text"]} for chunk in context]
            )

        answer, cited = split_sources(answer, context)

        return {
            "question": question,
            "answer": answer,
            "cited": cited,
            "from_cache": False,
            "context": context,
            "found": found,
            "model_called": bool(context),
            "usage": usage,
            "timing": {
                "search": search_seconds,
                "generation": generation_seconds,
                "total": time.perf_counter() - started
            }
        }

    def _generate(self, question: str, context: List[Dict[str, Any]]):
        """
        Запрос ответа у модели.

        Args:
            question: вопрос пользователя
            context: чанки для промпта

        Returns:
            текст ответа и число токенов запроса и ответа
        """
        response = self.openai.chat.completions.create(
            model=self.settings["model"],
            messages=build_messages(question, context),
            temperature=self.settings["temperature"],
            max_tokens=MAX_ANSWER_TOKENS
        )

        usage = None
        if response.usage:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens
            }
        return (response.choices[0].message.content or "").strip(), usage

    def stats(self) -> Dict[str, Any]:
        """Сведения об индексе, кеше ответов, кеше эмбеддингов и настройках."""
        return {
            "index": self.index.stats(),
            "answers": self.answers.stats(),
            "embeddings": self.index.embedding_cache.count(),
            "settings": self.settings
        }
