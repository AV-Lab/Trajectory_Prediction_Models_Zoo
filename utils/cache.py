#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Small helpers for bounded least-recently-used dataset caches."""


def get_lru(cache, key):
    """Return and refresh one cached value, or ``None`` when absent.

    Args:
        cache: Ordered dictionary storing cached values.
        key: Cache key to retrieve.

    Returns:
        Cached value, or ``None`` when ``key`` is absent.
    """
    if key not in cache:
        return None
    cache.move_to_end(key)
    return cache[key]


def put_lru(cache, key, value, max_size):
    """Insert one value and evict the least-recently-used entries.

    Args:
        cache: Ordered dictionary storing cached values.
        key: Cache key to insert.
        value: Value associated with ``key``.
        max_size (int): Maximum retained entries. Zero disables retention.

    Returns:
        None.
    """
    if max_size <= 0:
        return
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > max_size:
        cache.popitem(last=False)
