"""Streaming (bounded-RAM) versions of the Trit pipeline for models that do not fit in RAM as float32 (Qwen3-8B).

Modules: stream_io (lazy GGUF read + streaming GGUF write), rotate_stream, had_any, calib_stream, convert_big, eval_big.
Nothing here modifies converter/pipeline/*; the math is imported from there where possible.
"""
