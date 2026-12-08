#pragma once
// Byte-order conversion of tensor payloads.
//
// GGUF tensor data is little-endian: plain tensors are arrays of LE scalars,
// and quantization blocks mix byte arrays with LE fp16/uint16 fields. The CPU
// kernels read those multi-byte fields in host order, so on a host whose byte
// order differs from the file's, the loader converts the data once at load
// time with byteswap_tensor_data(). Byte arrays inside blocks are left as-is;
// kernels that view them as wider words do so through forge/byteorder.h.

#include <cstddef>

#include "forge/types.h"

namespace forge {

// Reverse the byte order of every multi-byte field in `nbytes` bytes of tensor
// data of type `dtype`, in place. The operation is its own inverse. Returns
// false (leaving the data untouched) for a dtype without a known layout, or if
// `nbytes` is not a whole number of elements/blocks.
bool byteswap_tensor_data(DataType dtype, void* data, size_t nbytes);

// The element/block size byteswap_tensor_data works in for `dtype` (a split of
// a tensor at multiples of it converts identically), or 0 if unsupported.
size_t byteswap_block_bytes(DataType dtype);

}  // namespace forge
