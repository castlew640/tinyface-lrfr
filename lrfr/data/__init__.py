"""Dataset acquisition, manifest, and native-resolution cache (Phase 2).

Modules: ``acquire`` (download/persist/verify/extract the archive), ``manifest``
(protocol-file inspection and the row order everything indexes into),
``cache`` (decode-once ragged uint8 cache, audit grids), ``toolkit`` (fetch and
inspect the CVLface evaluation toolkit before extraction), ``report`` (the
per-session JSON report). Alignment (DATA-05/06) is added once the real data
has been inspected.

May import ``lrfr.eval.protocol`` for role names and label parsing; must not
import ``lrfr.train``.
"""
