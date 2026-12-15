"""Data files of the phone coach, copied from the repository at build time.

``models/``   value-net weights (``rummikub.coach.default_model`` picks one per player count)
``profiles/`` the official app's screen profile and glyph templates

Chaquopy extracts this package's files to the filesystem when it is first imported, so
``os.path.dirname(rummikub_assets.__file__)`` is a real directory.
"""
