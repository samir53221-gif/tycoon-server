"""bankassist: US-first governed banking assistant (Telegram channel) built on the Tycoon loan engine.

Adapted from Roka's Tiqon Telegram agent (comms/tiqon-*-202610xx in samir53221-gif/Tamara-):
fail-closed allowlist auth, SQLite session/consent store, pre-model guards (emergency, secrets),
output contract, and governed tool routing through Tycoon's scoped gateway + hash-chained audit log.
Region-specific rules live in bankassist/regions/ (US enabled; EG derived as a disabled draft).
Branding lives ONLY in bankassist/branding.py.
"""
__version__ = "0.1.0-us"
