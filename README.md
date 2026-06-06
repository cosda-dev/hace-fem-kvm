# KVM FEM - Key-Value Memory Cache

## Overview

KVM provides KV-cache management for Hacedle inference engine with PagedAttention support and LoRA delta fusion.

## Architecture

### Core Components

- **KvSessionCache** - Main KV cache with lazy type insertion
- **PageManager** - PagedAttention with 4MB pages
- **CacheFusion** - Base + Delta KV combination for LoRA

### Features

- Pre-allocated flat buffer for K/V tensors
- Lazy insertion at pointer position
- RollOver policy for cache overflow
- Session reset without memory deallocation

## API

```rust
let mut cache = KvSessionCache::new(layers, batch, heads, head_dim, max_seq_len);

cache.append_kv_slice(layer, batch, head, &k, &v)?;
cache.increment_position();
```

## Status

- **Phase**: Production ready
- **Features**: Basic KV cache + Cache Fusion