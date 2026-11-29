"""Personal context layer for this fork.

Layers, modelled on how ChatGPT's chat memory is put together:

- saved memories (``bio`` tool, ``type=user`` rows)            -> ``tools.py``
- user profile distilled offline from past conversations         -> ``dream.py``
- recent conversation content                                    -> ``history.py``
- on-demand search over past conversations                       -> ``history.py`` / ``tools.py``
- post-chat extractor for scoped persona models                  -> ``utils/post_chat_memory.py``

Every layer honours memory scopes (``scope.py``): a model sees the global scope plus
its own private scope and never another model's.
"""
