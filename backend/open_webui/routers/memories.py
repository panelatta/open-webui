from __future__ import annotations

import asyncio
import logging
import os
from collections import Counter
from typing import Annotated
from typing import Optional
from typing import Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse
from open_webui.constants import ERROR_MESSAGES
from open_webui.env import AUDIT_LOG_LEVEL
from open_webui.events import EVENTS, publish_event
from open_webui.internal.db import get_async_session
from open_webui.models.config import Config
from open_webui.models.memories import Memories, MemoryConflict, MemoryModel
from open_webui.models.users import User, Users
from open_webui.retrieval.vector.async_client import ASYNC_VECTOR_DB_CLIENT
from open_webui.utils.access_control import has_permission
from open_webui.utils.audit import log_model_usage
from open_webui.utils.auth import get_admin_user, get_verified_user
from open_webui.utils.json_codec import JSONCodec
from open_webui.utils.memory import (
    clean_memory_content,
    clean_memory_path,
    list_memory_path_groups,
    memory_vector_text,
    read_memory_path_rows,
    search_memory_rows,
    validate_memory_operations,
)
from open_webui.utils.memory_system.context import personal_context_config, personal_context_enabled
from open_webui.utils.memory_system import dreaming
from open_webui.utils.memory_system.settings import DREAM_KEYS, ENABLE_KEY, SYSTEM_KEYS, SCOPE_PATTERN, system_config_updates
from open_webui.utils.response import convert_responses_stream_to_chat_completions, get_response_usage
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

log = logging.getLogger(__name__)

router = APIRouter()


DEFAULT_QWEN3_MEMORY_QUERY_PROMPT = (
    'Instruct: Given a user message, retrieve relevant user memory entries.\n'
    'Query: '
)


async def get_memory_query_embedding_prompt(request: Request) -> Optional[str]:
    prompt = os.getenv('MEMORY_QUERY_EMBEDDING_PROMPT')
    if prompt is not None:
        return prompt or None

    embedding_model = await Config.get('rag.embedding_model', '')
    if 'Qwen3-Embedding' in embedding_model:
        return DEFAULT_QWEN3_MEMORY_QUERY_PROMPT

    return None


def get_memory_content_embedding_prompt() -> Optional[str]:
    return os.getenv('MEMORY_CONTENT_EMBEDDING_PROMPT') or None


async def embed_memory_content(request: Request, content: str | list[str], user) -> list[float] | list[list[float]]:
    embedding_function = getattr(request.app.state, 'MEMORY_EMBEDDING_FUNCTION', None)
    if embedding_function is None:
        raise HTTPException(status_code=503, detail='Memory embedding function is not configured')

    return await embedding_function(
        content,
        prefix=get_memory_content_embedding_prompt(),
        user=user,
    )


async def embed_memory_query(request: Request, content: str, user) -> list[float]:
    embedding_function = getattr(request.app.state, 'MEMORY_EMBEDDING_FUNCTION', None)
    if embedding_function is None:
        raise HTTPException(status_code=503, detail='Memory embedding function is not configured')

    return await embedding_function(
        content,
        prefix=await get_memory_query_embedding_prompt(request),
        user=user,
    )


async def check_memories_permission(user):
    config = await Config.get_many('memories.enable', 'user.permissions')
    if not config.get('memories.enable'):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=ERROR_MESSAGES.NOT_FOUND,
        )

    if user.role != 'admin' and not await has_permission(user.id, 'features.memories', config.get('user.permissions')):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=ERROR_MESSAGES.ACCESS_PROHIBITED,
        )


async def memory_system_config() -> dict:
    values = await personal_context_config()
    values[ENABLE_KEY] = await personal_context_enabled()
    return {**{field: values[key] for field, key in SYSTEM_KEYS.items() if field not in DREAM_KEYS},
            **await dreaming.configuration()}


@router.get('/system/config')
async def get_memory_system_config(user=Depends(get_admin_user)):
    return await memory_system_config()


@router.post('/system/config')
async def update_memory_system_config(fields: dict, user=Depends(get_admin_user)):
    try:
        updates = system_config_updates(fields)
        owner = updates.get(DREAM_KEYS['schedule_user_id'])
        if owner:
            scheduled_user = await Users.get_user_by_id(owner)
            if not scheduled_user or scheduled_user.role != 'admin':
                raise ValueError('The scheduled user must be an existing admin')
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    await Config.upsert(updates)
    return await memory_system_config()


class DreamRunForm(BaseModel):
    model_config = ConfigDict(extra='forbid')
    command: Literal['profile', 'consolidate']
    scope: str = Field(pattern=f'^{SCOPE_PATTERN}$')
    memory_type: Literal['context', 'user'] = 'context'
    since_days: int | None = Field(default=None, gt=0)
    max_calls: int | None = Field(default=None, gt=0)


async def dream_result(call):
    try:
        return await call
    except BlockingIOError as exc:
        raise HTTPException(409, 'Another run is in progress.') from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, 'Dreaming artifact not found') from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get('/system/dream/status')
async def dream_status(request: Request, since_days: int | None = None, user=Depends(get_admin_user)):
    return await dream_result(request.app.state.dreaming.status(user.id, since_days))


@router.post('/system/dream/run', status_code=202)
async def dream_run(request: Request, form: DreamRunForm, user=Depends(get_admin_user)):
    jobs = [(form.command, form.scope, form.model_dump(exclude={'command', 'scope'}))]
    return await dream_result(request.app.state.dreaming.start(user.id, jobs, await dreaming.configuration()))


@router.post('/system/dream/stop', status_code=202)
async def dream_stop(request: Request, user=Depends(get_admin_user)):
    return await dream_result(asyncio.to_thread(request.app.state.dreaming.stop, user.id))


@router.get('/system/dream/proposals')
async def dream_proposals(request: Request, user=Depends(get_admin_user)):
    return await dream_result(asyncio.to_thread(request.app.state.dreaming.artifacts, user.id, 'proposals'))


@router.get('/system/dream/proposals/{name}')
async def dream_proposal(request: Request, name: str, user=Depends(get_admin_user)):
    return await dream_result(asyncio.to_thread(request.app.state.dreaming.artifacts, user.id, 'proposals', name))


@router.post('/system/dream/proposals/{name}/apply', status_code=202)
async def dream_apply(request: Request, name: str, user=Depends(get_admin_user)):
    jobs = [('apply', None, {'name': name})]
    return await dream_result(request.app.state.dreaming.start(user.id, jobs, await dreaming.configuration()))


@router.delete('/system/dream/proposals/{name}')
async def dream_discard(request: Request, name: str, user=Depends(get_admin_user)):
    return await dream_result(asyncio.to_thread(request.app.state.dreaming.discard, user.id, name))


# Fork: `user_id` lets an admin list and roll back what the daily run applied to another account.
# Without it both routes work on the admin's own account, as before.
@router.get('/system/dream/archives')
async def dream_archives(request: Request, user_id: str | None = None, user=Depends(get_admin_user)):
    return await dream_result(asyncio.to_thread(request.app.state.dreaming.artifacts, user_id or user.id, 'archive'))


@router.post('/system/dream/archives/{name}/rollback', status_code=202)
async def dream_rollback(request: Request, name: str, user_id: str | None = None, user=Depends(get_admin_user)):
    jobs = [('rollback', None, {'name': name})]
    owner = user.id if user_id and user_id != user.id else None
    return await dream_result(
        request.app.state.dreaming.start(user_id or user.id, jobs, await dreaming.configuration(), owner=owner)
    )


@router.get('/system/dream/schedule')
async def dream_schedule(request: Request, user=Depends(get_admin_user)):
    return await asyncio.to_thread(request.app.state.dreaming.schedule_record)


# Get Memories
# Let what is remembered here spare someone the cost
# of learning it twice.


@router.get('/', response_model=list[MemoryModel])
async def get_memories(
    request: Request,
    user=Depends(get_verified_user),
    db: AsyncSession = Depends(get_async_session),
):
    await check_memories_permission(user)

    return await Memories.get_memories_by_user_id(user.id, db=db)


# Add Memory


class AddMemoryForm(BaseModel):
    content: str
    type: Literal['user', 'context'] = 'context'
    path: str | None = None


class MemoryUpdateModel(BaseModel):
    content: str | None = None
    type: Literal['user', 'context'] | None = None
    path: str | None = None


class MemoryOperationModel(BaseModel):
    action: Literal['add', 'replace', 'remove', 'move']
    id: str | None = None
    content: str | None = None
    type: Literal['user', 'context'] | None = None
    path: str | None = None


class MemoryProfileExpectation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    scope: str = Field(pattern=f'^{SCOPE_PATTERN}$')
    hash: str = Field(pattern='^[0-9a-f]{16}$')


MemoryIdText = Annotated[str, Field(min_length=1, max_length=64)]
MemoryFingerprint = Annotated[str, Field(pattern='^[0-9a-f]{16}$')]


class MemoryExpectation(BaseModel):
    """Fork: the state a write was built on (dream.state_matches). The write happens only if the
    account's memories are still in it, checked in the transaction that writes. ``v`` names the
    fingerprints: 2 covers kind, path and text of a row, and is the only one accepted here."""

    model_config = ConfigDict(extra='forbid')
    v: Literal[2]
    profile: MemoryProfileExpectation | None = None
    rows: dict[MemoryIdText, MemoryFingerprint] | None = Field(default=None, max_length=5000)
    gone: list[MemoryIdText] | None = Field(default=None, max_length=5000)


class UpdateMemoriesForm(BaseModel):
    operations: list[MemoryOperationModel]
    source: Literal['tool', 'background_review', 'bio', 'post_chat_extractor', 'dreaming'] | None = None
    expect: MemoryExpectation | None = None


class SearchMemoriesForm(BaseModel):
    query: str | None = None
    type: Literal['user', 'context', 'all'] = 'all'
    path: str | None = None
    memory_id: str | None = None
    limit: int = 20


class ListMemoryPathsForm(BaseModel):
    query: str | None = None
    type: Literal['user', 'context', 'all'] = 'all'
    limit: int = 100


class ReadMemoryPathForm(BaseModel):
    path: str
    type: Literal['user', 'context', 'all'] = 'all'
    include_children: bool = True
    limit: int = 50


def _memory_metadata(memory: MemoryModel) -> dict:
    return {
        'created_at': memory.created_at,
        'updated_at': memory.updated_at,
        'type': memory.type,
        'path': memory.path,
    }


async def reindex_memory_vectors_for_user(
    request: Request,
    user_id: str,
    memories: list[MemoryModel] | None = None,
    user=None,
) -> int:
    collection_name = f'user-memory-{user_id}'
    try:
        await ASYNC_VECTOR_DB_CLIENT.delete_collection(collection_name)
    except Exception as e:
        log.debug(e)

    memories = memories if memories is not None else await Memories.get_memories_by_user_id(user_id)
    memories = memories or []
    if not memories:
        return 0

    # Preserve upstream batching/concurrency limits through the memory-only function.
    vectors = await embed_memory_content(
        request,
        [memory_vector_text(memory.content, memory.path) for memory in memories],
        user=user,
    )

    await ASYNC_VECTOR_DB_CLIENT.upsert(
        collection_name=collection_name,
        items=[
            {
                'id': memory.id,
                'text': memory_vector_text(memory.content, memory.path),
                'vector': vectors[idx],
                'metadata': _memory_metadata(memory),
            }
            for idx, memory in enumerate(memories)
        ],
    )
    return len(memories)


async def upsert_memory_vectors_or_reindex(request: Request, user, items: list[dict]) -> None:
    try:
        await ASYNC_VECTOR_DB_CLIENT.upsert(collection_name=f'user-memory-{user.id}', items=items)
    except Exception as e:
        message = str(e).lower()
        if 'dimension' not in message or 'embedding' not in message:
            raise

        log.warning('Memory vector dimension mismatch for user %s; reindexing memory vectors.', user.id)
        await reindex_memory_vectors_for_user(request, user.id, user=user)


@router.post('/add', response_model=MemoryModel | None)
async def add_memory(
    request: Request,
    form_data: AddMemoryForm,
    user=Depends(get_verified_user),
):
    """Persist a new memory and embed it into the user's vector collection.

    Does NOT use ``Depends(get_async_session)`` — database operations manage their
    own short-lived sessions so a connection is not held during the external
    embedding API call (``EMBEDDING_FUNCTION``), which can take 1-5+ seconds.
    """
    await check_memories_permission(user)

    content = clean_memory_content(form_data.content)
    path = clean_memory_path(form_data.path)
    memory = await Memories.insert_new_memory(
        user.id,
        content,
        memory_type=form_data.type,
        path=path,
        meta={'created_by': 'manual'},
    )

    vector = await embed_memory_content(request, memory_vector_text(memory.content, memory.path), user)

    await upsert_memory_vectors_or_reindex(
        request,
        user,
        [
            {
                'id': memory.id,
                'text': memory_vector_text(memory.content, memory.path),
                'vector': vector,
                'metadata': _memory_metadata(memory),
            }
        ],
    )

    await publish_event(
        request,
        EVENTS.MEMORY_CREATED,
        actor=user,
        subject_id=memory.id,
        data={'content_preview': memory.content[:300], 'type': memory.type, 'path': memory.path},
    )
    return memory


class DreamAccountChanged(MemoryConflict):
    """Fork: the account of a dreaming task stopped being one that may be worked on."""


def memory_state_check(expect: dict | None, *, account: str | None = None, rollback: bool = False):
    """Fork: what a write looks at inside its own transaction, before it changes anything.

    ``expect`` is the state the caller built the write on. ``account`` (the routes of a dreaming
    task) has the account's row read again there, so that a write cannot land on an account that
    was deleted, set to pending or switched memory off a moment ago.
    """

    async def check(db, rows):
        if account is not None and not dreaming.account_active(await db.get(User, account), rollback=rollback):
            raise DreamAccountChanged('The account can no longer be worked on')
        if expect and not dreaming.dream.state_matches([row.model_dump() for row in rows], expect):
            raise MemoryConflict('The memories have changed')

    return check


@router.post('/update', response_model=list[dict])
async def update_memories(
    request: Request,
    form_data: UpdateMemoriesForm,
    user=Depends(get_verified_user),
):
    check = memory_state_check(form_data.expect.model_dump(exclude_none=True)) if form_data.expect else None
    # Fork: the ids of added rows may be chosen by the admin's own dreaming run, which comes through
    # this route with the admin's API key, and by nobody else here. `source` alone is anyone's to
    # claim; a memory id is a key of the whole table, not of one account.
    own_ids = user.role == 'admin' and form_data.source == 'dreaming'
    try:
        return await write_memories(request, form_data, user, check=check, own_ids=own_ids)
    except MemoryConflict as e:
        # Fork: the write named the state it was built on and the memories have moved on. Nothing was written.
        raise HTTPException(status_code=409, detail=str(e))


async def write_memories(
    request: Request, form_data: UpdateMemoriesForm, user, *, check=None, previews=True, own_ids=False
):
    """The body of POST /update. Fork: ``check`` runs in the transaction of the write (see
    memory_state_check); without ``previews`` one event with counts is published instead of one per
    memory with the start of its text; with ``own_ids`` an add may name the id of its row."""
    await check_memories_permission(user)

    operations = validate_memory_operations(form_data)
    metadata = getattr(request.state, 'metadata', {}) or {}
    model = metadata.get('model')
    source = form_data.source or 'tool'
    for operation in operations:
        if operation.get('action') in {'add', 'replace', 'move'}:
            operation['meta'] = {
                'created_by': source,
                'chat_id': metadata.get('chat_id'),
                'message_id': metadata.get('message_id'),
                'model': model.get('id') if isinstance(model, dict) else None,
            }
        if own_ids and operation.get('action') == 'add' and operation.get('id'):
            # Fork: a dreaming run chooses the ids of the rows it adds, so that the archive it wrote
            # before this request can undo it. Any other caller's id on an add is ignored, as before.
            try:
                valid = str(UUID(operation['id'])) == operation['id']
            except ValueError:
                valid = False
            if not valid:
                raise HTTPException(status_code=400, detail='Invalid memory id')
            operation['new_id'] = operation['id']

    try:
        results = await Memories.apply_memory_operations(user.id, operations, check=check)
    except MemoryConflict:
        raise
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    upsert_items = []
    delete_ids = []
    response = []

    content_prefix = await Config.get('rag.embedding_content_prefix')
    for result in results:
        memory = result.get('memory')
        if isinstance(memory, MemoryModel):
            result = {**result, 'memory': memory.model_dump(exclude={'meta'})}
            if result.get('status') in {'created', 'updated'}:
                vector = await embed_memory_content(request, memory_vector_text(memory.content, memory.path), user)
                upsert_items.append(
                    {
                        'id': memory.id,
                        'text': memory_vector_text(memory.content, memory.path),
                        'vector': vector,
                        'metadata': _memory_metadata(memory),
                    }
                )
        if result.get('status') == 'deleted' and result.get('id'):
            delete_ids.append(result['id'])
        response.append(result)

    if upsert_items:
        await upsert_memory_vectors_or_reindex(request, user, upsert_items)

    if delete_ids:
        await ASYNC_VECTOR_DB_CLIENT.delete(collection_name=f'user-memory-{user.id}', ids=delete_ids)

    if not previews:
        counts = Counter(result.get('status') for result in response)
        await publish_event(
            request,
            EVENTS.MEMORY_UPDATED,
            actor=user,
            subject_id=user.id,
            subject_type='user',
            data={'source': source, 'created': counts['created'], 'updated': counts['updated'], 'deleted': counts['deleted']},
        )
        return response

    for result in response:
        status_value = result.get('status')
        memory = result.get('memory') or {}
        memory_id = memory.get('id') or result.get('id')

        if status_value == 'created':
            event = EVENTS.MEMORY_CREATED
        elif status_value == 'updated':
            event = EVENTS.MEMORY_UPDATED
        elif status_value == 'deleted':
            event = EVENTS.MEMORY_DELETED
        else:
            continue

        await publish_event(
            request,
            event,
            actor=user,
            subject_id=memory_id,
            data={
                'content_preview': (memory.get('content') or '')[:300],
                'type': memory.get('type'),
                'path': memory.get('path'),
                'operation': result.get('action'),
            },
        )

    return response


# Query Memory


class QueryMemoryForm(BaseModel):
    content: str
    k: int | None = 1


@router.post('/query')
async def query_memory(
    request: Request,
    form_data: QueryMemoryForm,
    user=Depends(get_verified_user),
):
    # Let DB helpers own short-lived sessions so remote calls and streams do not hold pool connections.
    await check_memories_permission(user)

    memories = await Memories.get_memories_by_user_id(user.id)
    if not memories:
        raise HTTPException(status_code=404, detail='No memories found for user')

    vector = await embed_memory_query(request, form_data.content, user)

    results = await ASYNC_VECTOR_DB_CLIENT.search(
        collection_name=f'user-memory-{user.id}',
        vectors=[vector],
        limit=form_data.k,
    )

    # Apply the RAG relevance threshold; top-K results can include unrelated memories.
    relevance_threshold = await Config.get('rag.relevance_threshold', 0.0)
    if results and relevance_threshold > 0.0 and results.distances and results.distances[0]:
        from open_webui.retrieval.vector.main import SearchResult

        filtered_ids = []
        filtered_docs = []
        filtered_metas = []
        filtered_dists = []

        for idx, score in enumerate(results.distances[0]):
            if score >= relevance_threshold:
                if results.ids and results.ids[0]:
                    filtered_ids.append(results.ids[0][idx])
                if results.documents and results.documents[0]:
                    filtered_docs.append(results.documents[0][idx])
                if results.metadatas and results.metadatas[0]:
                    filtered_metas.append(results.metadatas[0][idx])
                filtered_dists.append(score)

        results = SearchResult(
            ids=[filtered_ids] if filtered_ids else [[]],
            documents=[filtered_docs] if filtered_docs else [[]],
            metadatas=[filtered_metas] if filtered_metas else [[]],
            distances=[filtered_dists] if filtered_dists else [[]],
        )

    return results


@router.post('/search', response_model=list[MemoryModel])
async def search_memories(
    form_data: SearchMemoriesForm,
    user=Depends(get_verified_user),
):
    await check_memories_permission(user)

    memories = await Memories.get_memories_by_user_id(user.id)
    return search_memory_rows(
        memories,
        query=form_data.query,
        path=form_data.path,
        memory_id=form_data.memory_id,
        memory_type=form_data.type,
        limit=form_data.limit,
    )


@router.post('/paths')
async def list_memory_paths(
    form_data: ListMemoryPathsForm,
    user=Depends(get_verified_user),
):
    await check_memories_permission(user)

    memories = await Memories.get_memories_by_user_id(user.id)
    return list_memory_path_groups(
        memories,
        query=form_data.query or '',
        memory_type=form_data.type,
        limit=form_data.limit,
    )


@router.post('/path')
async def read_memory_path(
    form_data: ReadMemoryPathForm,
    user=Depends(get_verified_user),
):
    await check_memories_permission(user)

    memories = await Memories.get_memories_by_user_id(user.id)
    result = read_memory_path_rows(
        memories,
        path=form_data.path,
        memory_type=form_data.type,
        include_children=form_data.include_children,
        limit=form_data.limit,
    )
    return {
        **result,
        'memories': [memory.model_dump(exclude={'meta'}) for memory in result['memories']],
    }


# Reindex Memory Vector DB
@router.post('/reindex')
async def reindex_memories_from_vector_db(
    request: Request,
    user=Depends(get_admin_user),
):
    memories = await Memories.get_memories()
    memories = memories or []
    memories_by_user_id = {}
    for memory in memories:
        memories_by_user_id.setdefault(memory.user_id, []).append(memory)

    users_result = await Users.get_users()
    users = users_result.get('users', []) if users_result else []
    total_memories = 0

    for memory_user in users:
        total_memories += await reindex_memory_vectors_for_user(
            request,
            memory_user.id,
            memories=memories_by_user_id.get(memory_user.id, []),
            user=memory_user,
        )

    await publish_event(
        request,
        EVENTS.MEMORY_RESET,
        actor=user,
        subject_id='all',
        subject_type='user',
        data={'count': total_memories, 'user_count': len(users), 'reindex': True},
    )
    return {'status': True, 'total_users': len(users), 'total_memories': total_memories}


@router.post('/reset', response_model=bool)
async def reset_memory_from_vector_db(
    request: Request,
    user=Depends(get_verified_user),
):
    """Reset user's memory vector embeddings.

    CRITICAL: We intentionally do NOT use Depends(get_async_session) here.
    This endpoint generates embeddings for ALL user memories. With a session
    held, this could block a connection for MINUTES, completely exhausting the
    connection pool.
    """
    await check_memories_permission(user)

    count = await reindex_memory_vectors_for_user(request, user.id, user=user)

    await publish_event(
        request,
        EVENTS.MEMORY_RESET,
        actor=user,
        subject_id=user.id,
        subject_type='user',
        data={'count': count, 'reindex': True},
    )
    return True


# Fork: the routes a dreaming run on another account comes through. The caller is the server's own
# child process. It has no session and no API key; it shows the token the server made for this one
# run, and the server decides from its own record of that token whose account this is, which models
# may be called and how often. Nothing in a request can name another account.


class DreamTaskMessage(BaseModel):
    model_config = ConfigDict(extra='forbid')
    role: Literal['user']
    content: str


class DreamTaskCompletionForm(BaseModel):
    model_config = ConfigDict(extra='forbid')
    model: str
    messages: list[DreamTaskMessage] = Field(min_length=1, max_length=4)
    reasoning_effort: str | None = Field(default=None, pattern='^[a-z]{1,16}$')
    purpose: Literal['digest', 'fold']


class DreamTaskMemoriesForm(BaseModel):
    model_config = ConfigDict(extra='forbid')
    operations: list[MemoryOperationModel]
    expect: MemoryExpectation

    @model_validator(mode='after')
    def expects_something(self):
        # A write through a task always says what it was built on; an empty expectation says nothing.
        if not (self.expect.profile or self.expect.rows or self.expect.gone):
            raise ValueError('expect must name a state')
        return self


def dream_task_refusal(reason: str, code: int = status.HTTP_403_FORBIDDEN) -> HTTPException:
    return HTTPException(code, detail=f'dream_task_{reason}', headers={dreaming.TASK_HEADER: reason})


async def dream_task(request: Request, action: str):
    """The task behind the request's token and its account, checked again on every call."""
    # What this request carries is an account's conversations or profile: provider errors are
    # logged and published without their text, and event functions do not get the request (events.py).
    request.state.content_private = True
    service = request.app.state.dreaming
    # The child calls 127.0.0.1; nothing that arrives from elsewhere is a dreaming run.
    local = request.client is not None and request.client.host in ('127.0.0.1', '::1')
    task = service.task_for(request.headers.get(dreaming.TASK_HEADER)) if local else None
    if task is None or action not in task.actions:
        raise dream_task_refusal('refused')
    user = await dreaming.eligible_user(task.user_id, rollback=task.rollback)
    if user is None:
        # Deleted, pending, without the memory permission, or memory switched off: the run is over.
        service.revoke(task)
        raise dream_task_refusal('refused')
    return task, user


async def dream_task_stream(request: Request, user, model_id: str, response: StreamingResponse):
    usage = None
    try:
        async for line in convert_responses_stream_to_chat_completions(response.body_iterator):
            if getattr(request.state, 'audit_request_id', None):
                text = line.decode('utf-8', 'replace') if isinstance(line, bytes) else line
                if isinstance(text, str) and text.startswith('data:') and '"usage"' in text:
                    try:
                        usage = get_response_usage(JSONCodec.loads(text.removeprefix('data:').strip())) or usage
                    except Exception:
                        pass
            if (b'"error"' if isinstance(line, bytes) else '"error"') in line:
                # A provider's error inside the stream may quote the request. The child, whose log is
                # a file, is told that there was one and nothing else.
                text = line.decode('utf-8', 'replace') if isinstance(line, bytes) else line
                try:
                    failed = text.startswith('data:') and JSONCodec.loads(text.removeprefix('data:').strip()).get('error')
                except Exception:
                    failed = False
                if failed:
                    line = 'data: {"error": {"type": "upstream_error"}}\n\n'
            yield line
    finally:
        log_model_usage(request, user, model_id, usage, task='dreaming')


@router.post('/system/dream/task/completions')
async def dream_task_completion(request: Request, form: DreamTaskCompletionForm):
    """One model call of a dreaming run, made by the server as the task's account.

    The call has no chat, no tools, no memory or personal context and no model system prompt, and
    it starts no title, tag or memory extraction. Nothing is stored for it but usage. It goes
    straight to the provider route: not through the chat dispatcher, which logs the whole request
    at debug level and can hand it to a router, a pipe or an agent.
    """
    from open_webui.routers.openai import generate_chat_completion
    from open_webui.utils.models import get_all_models

    task, user = await dream_task(request, 'model')
    if form.model not in task.models.get(form.purpose, ()):
        raise dream_task_refusal('model_not_allowed')
    if not request.app.state.MODELS:
        await get_all_models(request, user=user)
    model = request.app.state.MODELS.get(form.model)
    if model is None:
        # Only a model of the shared list: never a connection the account itself brought along.
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail='Model not found')
    if not dreaming.direct_model(model):
        raise dream_task_refusal('model_not_direct')
    # Every request that goes to a provider is charged here, whatever made the child send it: a first
    # try, a retry, half of a split batch, the fallback model.
    if not task.spend(form.purpose):
        raise dream_task_refusal('budget_spent', status.HTTP_429_TOO_MANY_REQUESTS)

    if AUDIT_LOG_LEVEL != 'NONE' and not getattr(request.state, 'audit_request_id', None):
        # The audit log skips this route (no session). Usage is still written, under the account.
        request.state.audit_request_id = str(uuid4())
        request.state.audit_level = AUDIT_LOG_LEVEL
    payload = {
        'model': form.model,
        'messages': [message.model_dump() for message in form.messages],
        'stream': True,
        'metadata': {'task': 'dreaming'},
    }
    if form.reasoning_effort:
        payload['reasoning_effort'] = form.reasoning_effort
    if (((model.get('info') or {}).get('meta') or {}).get('capabilities') or {}).get('usage'):
        payload['stream_options'] = {'include_usage': True}
    # What utils.chat sets for the provider routes when the server itself is the caller: the model is
    # the admin's choice, not one the account must have access to, and its system prompt stays out.
    request.state.bypass_filter = True
    request.state.bypass_system_prompt = True
    request.state.internal_chat_dispatch = True
    try:
        response = await generate_chat_completion(request=request, form_data=payload, user=user)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=type(exc).__name__) from exc
    if isinstance(response, StreamingResponse):
        return StreamingResponse(
            dream_task_stream(request, user, form.model, response),
            status_code=response.status_code,
            media_type='text/event-stream',
            background=response.background,
        )
    if isinstance(response, dict):
        log_model_usage(request, user, form.model, get_response_usage(response), task='dreaming')
        return response
    # Anything else is the provider's answer to a call that failed. Its text may quote the request,
    # and the child writes what it is told into its log: it gets the status and that it failed.
    code = getattr(response, 'status_code', 0)
    code = code if isinstance(code, int) and code >= 400 else status.HTTP_502_BAD_GATEWAY
    retry = {key: value for key, value in (getattr(response, 'headers', None) or {}).items() if key.lower() == 'retry-after'}
    return JSONResponse(status_code=code, content={'detail': 'upstream_error', 'status': code}, headers=retry)


@router.post('/system/dream/task/memories/update', response_model=list[dict])
async def dream_task_update_memories(request: Request, form: DreamTaskMemoriesForm):
    """What POST /update does with source 'dreaming', for the task's account and no other.

    The write says what state of the memories it was built on. That, and a second look at the
    account, are checked in the transaction that writes: if either fails nothing is written.
    Only counts are published; no text of a memory leaves through an event.
    """
    task, user = await dream_task(request, 'update')
    check = memory_state_check(form.expect.model_dump(exclude_none=True), account=user.id)
    try:
        return await write_memories(
            request,
            UpdateMemoriesForm(operations=form.operations, source='dreaming'),
            user,
            check=check,
            previews=False,
            own_ids=True,
        )
    except DreamAccountChanged:
        request.app.state.dreaming.revoke(task)
        raise dream_task_refusal('refused')
    except MemoryConflict:
        raise dream_task_refusal('stale', status.HTTP_409_CONFLICT)


@router.post('/system/dream/task/memories/rollback')
async def dream_task_rollback(request: Request):
    """Undo the apply whose archive this task was made for, on the task's account.

    The server reads the archive itself; the request carries nothing. One transaction looks at
    the account again, makes sure the memories are still in the state that apply left (kind, path
    and text of every row it wrote, and for a profile the whole set of the scope), and puts the
    archived rows back. A rollback of memories that have changed since is refused. The vector
    index is rebuilt by the reset route afterwards.

    The archive follows the steps: ``restoring`` is noted before the transaction, ``restored``
    after it. If the server stops in between, the next call finds the intent and the rows already
    in the state the rollback leaves, writes nothing and goes on from there.
    """
    task, user = await dream_task(request, 'rollback')
    service = request.app.state.dreaming
    try:
        record = await asyncio.to_thread(service.archive_record, task.user_id, task.archive)
    except (FileNotFoundError, ValueError, TypeError):
        raise dream_task_refusal('refused')
    earlier = record.get('rollback')
    if (record.get('after') or {}).get('v') != 2 or earlier == 'done':
        # No record of the state the apply left that covers more than the text (an older archive),
        # or rolled back already.
        raise dream_task_refusal('stale', status.HTTP_409_CONFLICT)
    rows = record.get('rows') or []
    created = [value for value in record.get('created_ids') or [] if value]
    counts = {'restored': len(rows), 'removed': len(created)}
    if earlier == 'restored':
        return counts
    await asyncio.to_thread(service.mark_archive, task.archive, rollback='restoring')

    async def check(db, current):
        if not dreaming.account_active(await db.get(User, user.id), rollback=True):
            raise DreamAccountChanged('The account can no longer be worked on')
        step = dreaming.dream.rollback_step([row.model_dump() for row in current], record, resumed=earlier == 'restoring')
        if step == 'stale':
            raise MemoryConflict('The memories have changed')
        return step == 'restore'

    try:
        written = await Memories.restore_memories(user.id, rows, created, check=check)
    except MemoryConflict as refused:
        # Nothing was written: the intent noted above is taken back.
        await asyncio.to_thread(service.mark_archive, task.archive, rollback=earlier)
        if isinstance(refused, DreamAccountChanged):
            service.revoke(task)
            raise dream_task_refusal('refused')
        raise dream_task_refusal('stale', status.HTTP_409_CONFLICT)
    await asyncio.to_thread(service.mark_archive, task.archive, rollback='restored')
    if written:
        await publish_event(
            request,
            EVENTS.MEMORY_UPDATED,
            actor=user,
            subject_id=user.id,
            subject_type='user',
            data={'source': 'dreaming', 'operation': 'rollback', 'restored': len(rows), 'deleted': len(created)},
        )
    return counts


@router.post('/system/dream/task/memories/reset', response_model=bool)
async def dream_task_reset_memories(request: Request):
    """Rebuild the vector index of the task's account after a rollback wrote its memory rows back."""
    _, user = await dream_task(request, 'reset')
    count = await reindex_memory_vectors_for_user(request, user.id, user=user)
    await publish_event(
        request,
        EVENTS.MEMORY_RESET,
        actor=user,
        subject_id=user.id,
        subject_type='user',
        data={'count': count, 'reindex': True},
    )
    return True


# Delete Memories By User Id


@router.delete('/delete/user', response_model=bool)
async def delete_memory_by_user_id(
    request: Request,
    user=Depends(get_verified_user),
    db: AsyncSession = Depends(get_async_session),
):
    await check_memories_permission(user)

    result = await Memories.delete_memories_by_user_id(user.id, db=db)

    if result:
        try:
            await ASYNC_VECTOR_DB_CLIENT.delete_collection(f'user-memory-{user.id}')
        except Exception as e:
            log.error(e)
        await publish_event(
            request,
            EVENTS.MEMORY_DELETED,
            actor=user,
            subject_id=user.id,
            subject_type='user',
        )
        return True

    return False


# Update Memory By Id


@router.post('/{memory_id}/update', response_model=MemoryModel | None)
async def update_memory_by_id(
    memory_id: str,
    request: Request,
    form_data: MemoryUpdateModel,
    user=Depends(get_verified_user),
):
    # Let DB helpers own short-lived sessions so remote calls and streams do not hold pool connections.
    await check_memories_permission(user)

    content = clean_memory_content(form_data.content) if form_data.content is not None else None
    path = clean_memory_path(form_data.path)
    if content is None and form_data.type is None and form_data.path is None:
        raise HTTPException(status_code=400, detail='No memory update provided')
    memory = await Memories.update_memory_by_id_and_user_id(
        memory_id,
        user.id,
        content,
        memory_type=form_data.type,
        path=path,
        update_path=form_data.path is not None,
        meta={'created_by': 'manual'},
    )
    if memory is None:
        raise HTTPException(status_code=404, detail=ERROR_MESSAGES.NOT_FOUND)

    if form_data.content is not None or form_data.path is not None:
        vector = await embed_memory_content(request, memory_vector_text(memory.content, memory.path), user)

        await upsert_memory_vectors_or_reindex(
            request,
            user,
            [
                {
                    'id': memory.id,
                    'text': memory_vector_text(memory.content, memory.path),
                    'vector': vector,
                    'metadata': _memory_metadata(memory),
                }
            ],
        )

    await publish_event(
        request,
        EVENTS.MEMORY_UPDATED,
        actor=user,
        subject_id=memory.id,
        data={'content_preview': memory.content[:300], 'type': memory.type, 'path': memory.path},
    )
    return memory


# Delete Memory By Id


@router.delete('/{memory_id}', response_model=bool)
async def delete_memory_by_id(
    memory_id: str,
    request: Request,
    user=Depends(get_verified_user),
    db: AsyncSession = Depends(get_async_session),
):
    await check_memories_permission(user)

    result = await Memories.delete_memory_by_id_and_user_id(memory_id, user.id, db=db)

    if result:
        await ASYNC_VECTOR_DB_CLIENT.delete(collection_name=f'user-memory-{user.id}', ids=[memory_id])
        await publish_event(
            request,
            EVENTS.MEMORY_DELETED,
            actor=user,
            subject_id=memory_id,
        )
        return True

    return False
