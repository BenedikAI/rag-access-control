"""
Ассистент по документам.

Путь вопроса: кеш ответов -> поиск чанков в базах роли + свои строки через окошко -> отбор контекста
-> модель -> кеш ответов.
"""

import hashlib
import os
import time
from typing import Any, Callable, Dict, List, Optional

from openai import OpenAI

from answer_cache import AnswerCache
from config import ANSWER_CACHE_DB_PATH, CHROMA_DIRS, EMBEDDING_CACHE_DB_PATH, ROLES, USER_ID_PATTERNS, settings_key
from embedding_cache import EmbeddingCache
from hybrid import merge, promote_codes
from index import ChunkIndex, OwnRowsWindow, collection_name_for
from prompts import NO_CONTEXT_ANSWER, SYSTEM_PROMPT, USER_PROMPT, build_messages, split_sources

# Настройки, от которых зависит ответ на вопрос: входят в ключ кеша ответов
ANSWER_SETTINGS = ("model", "temperature", "top_k", "context_budget", "score_threshold", "search_mode",
                   "embedding_model")
# Наибольшая длина ответа модели в токенах
MAX_ANSWER_TOKENS = 500
# База, из которой окошко выдаёт свои строки
SENSITIVE_LEVEL = "чувствительный"


class Assistant:
    """Ассистент, который отвечает на вопросы по базе документов."""

    def __init__(self, settings: Dict[str, Any], role: str, user_id: str, log: Callable[[str], None] = print):
        """
        Args:
            settings: настройки из config.get_settings
            role: роль пользователя (ключ config.ROLES); приходит от входа, из текста вопроса не берётся
            user_id: ID пользователя от входа; по нему окошко выдаёт его строки
            log: куда писать ход работы; чтобы ассистент молчал, передайте функцию, которая ничего не делает
        """
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY не задан: создайте файл .env по образцу env.example")

        self.settings = settings
        self.log = log
        self.openai = OpenAI(api_key=api_key)
        self._api_key = api_key
        self._embedding_cache = EmbeddingCache(str(EMBEDDING_CACHE_DB_PATH))

        # Открываются только базы уровней роли: к остальным у ассистента нет подключения,
        # поэтому ни поиск, ни новая функция с забытым фильтром до них не достанут
        self.indexes = {level: self._open(level) for level in ROLES[role]}
        for level, index in self.indexes.items():
            self.log(f"Открыта база «{level}»: {CHROMA_DIRS[level].name}, чанков {index.collection.count()}")
        # Свои строки в чувствительных таблицах - через окошко по ID, а не поиском по чувствительной базе
        self.window = None
        if role in USER_ID_PATTERNS:
            self.window = OwnRowsWindow(self._open(SENSITIVE_LEVEL), role, user_id)
            self.log(f"Окошко своих строк: база «{SENSITIVE_LEVEL}», только строки {user_id}")

        # Область кеша ответов: настройки, текст промпта, отпечатки открытых баз, роль и ID. Ответ, полученный
        # при других настройках, с другим промптом, по другим документам или другим пользователем, в кеше
        # не находится. Без роли и ID кеш отдавал ответ одного пользователя другому (риск 6)
        prompt_digest = hashlib.sha256(
            f"{SYSTEM_PROMPT}|{USER_PROMPT}|{MAX_ANSWER_TOKENS}".encode("utf-8")
        ).hexdigest()[:16]
        sources = [*self.indexes.values(), *([self.window] if self.window else [])]
        docs = hashlib.sha256("|".join(source.fingerprint() for source in sources).encode("utf-8")).hexdigest()
        self.answers = AnswerCache(
            str(ANSWER_CACHE_DB_PATH),
            scope=(f"{settings_key(self.settings, ANSWER_SETTINGS)}|prompt={prompt_digest}"
                   f"|docs={docs}|role={role}|id={user_id}")
        )

    def _open(self, level: str) -> ChunkIndex:
        """Подключение к базе уровня; база должна быть собрана заранее (build.py)."""
        index = ChunkIndex(
            name=collection_name_for(self.settings),
            directory=CHROMA_DIRS[level],
            embedding_model=self.settings["embedding_model"],
            api_key=self._api_key,
            embedding_base_url=self.settings["embedding_base_url"],
            embedding_cache=self._embedding_cache,
            log=self.log
        )
        if not index.collection.count():
            raise ValueError(f"База уровня «{level}» не собрана: запустите python build.py")
        return index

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
        found = self._search_all(question)
        if self.settings["search_mode"] == "hybrid":
            # Слияние поиска по смыслу с поиском по словам (hybrid.py)
            found = merge(question, found, limit=self.settings["top_k"])
        else:
            # Поиск шёл по всем чанкам, чтобы чанк с кодом из вопроса нашёлся, даже если по смыслу он далеко
            found = promote_codes(question, found)[:self.settings["top_k"]]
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

    def _search_all(self, question: str) -> List[Dict[str, Any]]:
        """
        Поиск по смыслу по всем чанкам открытых баз и своим строкам из окошка.

        Returns:
            чанки от самого похожего к наименее похожему
        """
        # Вектор вопроса считается один раз: модель эмбеддингов у всех баз одна
        vector = next(iter(self.indexes.values())).embed(question)
        found = []
        for index in self.indexes.values():
            found += index.search(question, limit=index.collection.count(), vector=vector)
        if self.window:
            found += self.window.rows(question, vector)
        return sorted(found, key=lambda chunk: chunk["similarity"], reverse=True)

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
        """Сведения об открытых базах, кеше ответов, кеше эмбеддингов и настройках."""
        return {
            "indexes": {level: index.stats() for level, index in self.indexes.items()},
            "answers": self.answers.stats(),
            "embeddings": self._embedding_cache.count(),
            "settings": self.settings
        }
