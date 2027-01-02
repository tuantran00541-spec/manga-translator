"""Project mode: a workspace separate from the default AI mode.

A project groups chapters of one series with shared settings (provider,
model, target language, story notes, series memory) and a lean task list.
It deliberately does not reuse the default AI-mode job queue, budget or
advanced options; starting a chapter still goes through the native AI-mode
job so pipeline behaviour stays identical.
"""
