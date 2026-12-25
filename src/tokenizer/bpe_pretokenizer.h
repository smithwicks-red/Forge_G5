#pragma once

// Splits text into the words byte-level BPE runs on. The split is part of the
// model: each vocabulary was trained behind one particular regex, named by the
// GGUF key tokenizer.ggml.pre. std::regex has no \p{..} classes, so the regexes
// of llama.cpp's llama-vocab.cpp are matched by hand here.

#include <string>
#include <vector>

namespace forge {

// Nothing is dropped: the pieces concatenate to text. An unknown or empty name
// gets llama.cpp's default split.
std::vector<std::string> bpe_pretokenize(const std::string& text, const std::string& pre);

// False if pre names a split this file does not have.
bool bpe_pretokenizer_known(const std::string& pre);

// True if a word that is itself in the vocabulary becomes that token without
// running the merges (llama.cpp ignore_merges).
bool bpe_whole_word_tokens(const std::string& pre);

}  // namespace forge
