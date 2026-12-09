# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from openviking.config.embedding import AccountEmbeddingProvider
from openviking.config.vector import VectorRuntimeSettings
from openviking.models.embedder.base import EmbedResult
from openviking.models.model_error import ModelError, ModelErrorKind
from openviking.service.task_domain import WorkState
from openviking.storage.collection_schemas import TextEmbeddingHandler
from openviking.storage.queuefs.embedding_msg import EmbeddingMsg
from openviking.storage.queuefs.queue_manager import QueueManager
from openviking.utils.model_aimd import offline_model_scope
from openviking_cli.utils.config.embedding_config import EmbeddingConfig
from openviking_cli.utils.config.vectordb_config import VectorDBBackendConfig


@pytest.fixture
async def provider(monkeypatch):
    attempts = {}

    class Embedder:
        def prepare_embedding_input(self, content):
            return content

        async def embed_async(self, content, is_query=False):
            attempts[content] = attempts.get(content, 0) + 1
            if content == "retry" and attempts[content] == 1:
                raise ModelError(ModelErrorKind.RATE_LIMIT_ERROR, "429")
            return EmbedResult(dense_vector=[1.0, 0.0])

        def close(self):
            pass

    monkeypatch.setattr(EmbeddingConfig, "get_embedder", lambda _: Embedder())
    settings = {}
    for account, model in (("a", "model-a"), ("b", "model-b"), ("c", "model-a")):
        config = EmbeddingConfig(
            dense={"provider": "openai", "model": model, "api_key": "test", "dimension": 2},
            max_concurrent=2,
        )
        settings[account] = VectorRuntimeSettings(
            config, VectorDBBackendConfig(dimension=2), "test", False
        )
    result = AccountEmbeddingProvider(
        SimpleNamespace(resolve=AsyncMock(side_effect=lambda account: settings[account])),
        SimpleNamespace(add_update_consumer=lambda **kwargs: None),
    )
    yield result, attempts
    await result.close()


async def test_embedding_queue_scope_and_effective_model_identity(provider):
    embedding_provider, _ = provider

    await embedding_provider.embed("a", "query", is_query=True)
    assert embedding_provider._cache["a"].offline_queue is None

    with offline_model_scope():
        await embedding_provider.embed("a", "a")
        await embedding_provider.embed("b", "b")
        await embedding_provider.embed("c", "c")

    first = embedding_provider._cache["a"].offline_queue
    assert first is embedding_provider._cache["c"].offline_queue
    assert first is not embedding_provider._cache["b"].offline_queue


async def test_queuefs_work_retries_429_in_model_queue_without_redelivery(provider, monkeypatch):
    import ragfs_python

    from openviking.service.task_store import PersistentTaskStore
    from openviking.service.task_tracker import TaskTracker
    from openviking.service.task_work_index import bind_task_context
    from tests.test_task_tracker import _FakeAgfs

    embedding_provider, attempts = provider
    monkeypatch.setattr("openviking.utils.model_aimd.MODEL_RATE_LIMIT_COOLDOWN_SECONDS", 0)
    monkeypatch.setattr("openviking.utils.model_aimd.MODEL_RATE_LIMIT_PROBE_SECONDS", 0)

    class Backend:
        is_closing = False
        has_queue_manager = True

        async def account_uses_content_field(self, account_id):
            return False

        async def upsert(self, data, **kwargs):
            return data["id"]

    tracker = TaskTracker(PersistentTaskStore(_FakeAgfs()))
    monkeypatch.setattr("openviking.service.task_tracker._instance", tracker)
    start_work = AsyncMock(wraps=tracker.start_work)
    monkeypatch.setattr(tracker, "start_work", start_work)
    owner = {"account_id": "a", "user_id": "alice"}
    task = await tracker.create("add_resource", **owner)
    await tracker.start(task.task_id, **owner)

    client = ragfs_python.RAGFSBindingClient()
    client.mount("queuefs", "/queue", {"backend": "memory"})
    manager = QueueManager(client)
    queue = manager.get_queue(
        manager.EMBEDDING,
        dequeue_handler=TextEmbeddingHandler(Backend(), embedding_provider),
        allow_create=True,
    )
    retry = AsyncMock(wraps=queue.retry)
    monkeypatch.setattr(queue, "retry", retry)
    try:
        with bind_task_context(task.task_id, **owner):
            receipt = await queue.enqueue(
                EmbeddingMsg(
                    "retry",
                    {"account_id": "a", "uri": "viking://resources/a", "level": 2},
                )
            )

        delivery = await queue.dequeue_raw()
        result = await queue.process_dequeued(delivery)
        await queue.settle_dequeued(delivery, result)

        work = await tracker._store.get_work(task.task_id, receipt.work_id, **owner)
        assert attempts["retry"] == 2
        assert start_work.await_count == 1
        assert work.state is WorkState.DONE
        assert work.requeue_count == 0
        retry.assert_not_awaited()
        assert await queue.size() == 0
    finally:
        client.close()
