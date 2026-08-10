"""Training-side machinery: checkpoint schema, save/load, rotation.

Note that the storage adapter lives at ``lrfr.storage`` (package root), NOT
here. Both ``train`` and ``eval`` need it -- embeddings and results are
mirrorable artifact kinds -- and ``eval`` importing ``train`` is forbidden, so
placing it here would force the eval side to either trip that boundary or
bypass the adapter entirely. Bypassing it would lose both the atomic write and
the egress allowlist.
"""
