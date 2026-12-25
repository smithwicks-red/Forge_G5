#include "bpe_pretokenizer.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <utility>

namespace forge {
namespace {

enum CharClass : uint8_t { kOther, kUpper, kLower, kLetter, kMark, kNumber, kPunct, kSymbol };

constexpr uint32_t kCategories[] = {
#include "unicode_categories.inc"
};

uint8_t char_class(uint32_t c) {
    const uint32_t* end = kCategories + sizeof(kCategories) / sizeof(kCategories[0]);
    return static_cast<uint8_t>(*(std::upper_bound(kCategories, end, c << 3 | 7u) - 1) & 7u);
}

bool in(uint32_t c, std::initializer_list<std::pair<uint32_t, uint32_t>> ranges) {
    for (const auto& r : ranges)
        if (c >= r.first && c <= r.second)
            return true;
    return false;
}

struct Char {
    uint32_t c;
    uint8_t cls;
    bool space;

    bool L() const { return cls >= kUpper && cls <= kLetter; }
    bool M() const { return cls == kMark; }
    bool N() const { return cls == kNumber; }
    bool PS() const { return cls == kPunct || cls == kSymbol; }
    bool crlf() const { return c == '\r' || c == '\n'; }
    bool alpha() const { return (c | 32) >= 'a' && (c | 32) <= 'z'; }
    bool ascii_punct() const { return c > ' ' && c < 127 && !alpha() && !(c >= '0' && c <= '9'); }
    bool cjk() const { return in(c, {{0x4E00, 0x9FA5}, {0x3040, 0x30FF}}); }  // 一-龥 ぀-ヿ
};

// A run of characters no rule has claimed yet. Rules cannot look past its ends.
struct Span {
    const Char* p;
    int n;

    template <typename Pred>
    int run(int i, Pred pred, int max = 1 << 30) const {
        int j = i;
        while (j < n && j - i < max && pred(p[j]))
            ++j;
        return j;
    }
};

// A rule returns the end of its match at i, or i if there is none.
using Rule = int (*)(const Span&, int i);

// ---- pieces shared by the regexes ----

// 's|'t|'re|'ve|'m|'ll|'d
int contraction(const Span& s, int i, bool any_case) {
    if (s.p[i].c != '\'')
        return i;
    for (const char* w : {"s", "t", "re", "ve", "m", "ll", "d"}) {
        const int len = static_cast<int>(std::strlen(w));
        int j = 0;
        while (j < len && i + 1 + j < s.n) {
            uint32_t c = s.p[i + 1 + j].c;
            if (any_case && c >= 'A' && c <= 'Z')
                c |= 32;
            if (c != static_cast<uint32_t>(w[j]))
                break;
            ++j;
        }
        if (j == len)
            return i + 1 + len;
    }
    return i;
}

// \s*[\r\n]+|\s+(?!\S)|\s+
int spaces(const Span& s, int i) {
    const int j = s.run(i, [](const Char& c) { return c.space; });
    for (int k = j; k > i; --k)
        if (s.p[k - 1].crlf())
            return k;
    return j == s.n || j - i < 2 ? j : j - 1;
}

// \s+(?!\S)|\s+
int spaces_plain(const Span& s, int i) {
    const int j = s.run(i, [](const Char& c) { return c.space; });
    return j == s.n || j - i < 2 ? j : j - 1;
}

//  ?<body>+<tail>*
template <typename Body, typename Tail>
int spaced(const Span& s, int i, Body body, Tail tail) {
    const int from = i + (s.p[i].c == ' ');
    const int j = s.run(from, body);
    return j == from ? i : s.run(j, tail);
}

bool not_word(const Char& c) {
    return !c.space && !c.L() && !c.N();
}
bool is_crlf(const Char& c) {
    return c.crlf();
}
bool is_crlf_slash(const Char& c) {
    return c.crlf() || c.c == '/';
}
bool is_letter(const Char& c) {
    return c.L();
}
bool is_letter_mark(const Char& c) {
    return c.L() || c.M();
}
bool is_number(const Char& c) {
    return c.N();
}
bool nothing(const Char&) {
    return false;
}

// [^\r\n\p{L}\p{N}]?<body>+
template <typename Body>
int prefixed(const Span& s, int i, Body body) {
    const int from = i + (!s.p[i].crlf() && !s.p[i].L() && !s.p[i].N());
    const int j = s.run(from, body);
    return j > from ? j : s.run(i, body);
}

// [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
// or the same with + and * swapped.
int cased_word(const Span& s, int i) {
    const auto up = [](const Char& c) { return c.cls == kUpper || c.cls == kLetter || c.M(); };
    const auto low = [](const Char& c) { return c.cls == kLower || c.cls == kLetter || c.M(); };
    const bool prefix = !s.p[i].crlf() && !s.p[i].L() && !s.p[i].N();
    for (int from = i + prefix; from >= i; --from) {
        const int u = s.run(from, up);
        // Lm, Lo and M are in both sets: give them back from the end of u.
        for (int k = u; k >= from; --k)
            if (k < s.n && low(s.p[k]))
                return s.run(k, low);
    }
    for (int from = i + prefix; from >= i; --from) {
        const int u = s.run(from, up);
        if (u > from)
            return s.run(u, low);
    }
    return i;
}

// ---- the regexes ----

int digit1(const Span& s, int i) {
    return s.run(i, is_number, 1);
}
int digit3(const Span& s, int i) {
    return s.run(i, is_number, 3);
}
int digits(const Span& s, int i) {
    return s.run(i, is_number);
}
int ascii_digit3(const Span& s, int i) {
    const int j = s.run(i, [](const Char& c) { return c.c >= '0' && c.c <= '9'; }, 3);
    return j - i == 3 ? j : i;
}
int crlf1(const Span& s, int i) {
    return s.run(i, is_crlf, 1);
}
int cjk_run(const Span& s, int i) {
    return s.run(i, [](const Char& c) { return c.cjk(); });
}

int gpt2(const Span& s, int i) {
    int j = contraction(s, i, false);
    if (j == i)
        j = spaced(s, i, is_letter, nothing);
    if (j == i)
        j = spaced(s, i, is_number, nothing);
    if (j == i)
        j = spaced(s, i, not_word, nothing);
    return j > i ? j : spaces_plain(s, i);
}

template <int kDigits>
int llama3(const Span& s, int i) {  // 3 digits; qwen2 is the same with 1
    int j = contraction(s, i, true);
    if (j == i)
        j = prefixed(s, i, is_letter);
    if (j == i)
        j = s.run(i, is_number, kDigits);
    if (j == i)
        j = spaced(s, i, not_word, is_crlf);
    return j > i ? j : spaces(s, i);
}

int qwen35(const Span& s, int i) {
    int j = contraction(s, i, true);
    if (j == i)
        j = prefixed(s, i, is_letter_mark);
    if (j == i)
        j = s.run(i, is_number, 1);
    if (j == i)
        j = spaced(s, i, [](const Char& c) { return not_word(c) && !c.M(); }, is_crlf);
    return j > i ? j : spaces(s, i);
}

int gpt4o(const Span& s, int i) {
    int j = cased_word(s, i);
    if (j > i)
        return j < s.n ? contraction(s, j, true) : j;
    j = s.run(i, is_number, 3);
    if (j == i)
        j = spaced(s, i, not_word, is_crlf_slash);
    return j > i ? j : spaces(s, i);
}

int tekken(const Span& s, int i) {
    int j = cased_word(s, i);
    if (j == i)
        j = s.run(i, is_number, 1);
    if (j == i)
        j = spaced(s, i, not_word, is_crlf_slash);
    return j > i ? j : spaces(s, i);
}

int seed_coder(const Span& s, int i) {
    int j = contraction(s, i, true);
    if (j == i)
        j = prefixed(s, i, is_letter);
    if (j == i)
        j = s.run(i, is_number, 1);
    if (j == i)
        j = spaced(s, i, not_word, nothing);
    return j > i ? j : spaces(s, i);
}

int bailingmoe(const Span& s, int i) {
    int j = contraction(s, i, true);
    if (j == i)
        j = prefixed(s, i, is_letter);
    if (j == i)
        j = s.run(i, is_number, 1);
    if (j == i)
        j = spaced(s, i, not_word, is_crlf);
    if (j > i)
        return j;
    return spaces(s, i);  // \s*[\r\n] takes the same: greedy up to the last line break
}

// Runs of Hangul, CJK punctuation, bopomofo, Han and kana.
int youtu_script(const Span& s, int i) {
    static const std::initializer_list<std::pair<uint32_t, uint32_t>> kScripts[] = {
        {{0x1100, 0x11FF},
         {0x302E, 0x302F},
         {0x3131, 0x318E},
         {0x3200, 0x321E},
         {0x3260, 0x327E},
         {0xA960, 0xA97C},
         {0xAC00, 0xD7A3},
         {0xD7B0, 0xD7C6},
         {0xD7CB, 0xD7FB},
         {0xFFA0, 0xFFBE},
         {0xFFC2, 0xFFC7},
         {0xFFCA, 0xFFCF},
         {0xFFD2, 0xFFD7},
         {0xFFDA, 0xFFDC}},
        {{0xFF01, 0xFF01},
         {0x2026, 0x2026},
         {0x201C, 0x201C},
         {0x201D, 0x201D},
         {0x2018, 0x2018},
         {0x2019, 0x2019},
         {0x2014, 0x2014},
         {0xFF1A, 0xFF1A},
         {0xFF1B, 0xFF1B},
         {0xFF0C, 0xFF0C},
         {0x3001, 0x303F},
         {0xFE30, 0xFE4F}},
        {{0x3105, 0x312F}},
        {{0x4E00, 0x9FA5}, {0x3040, 0x30FF}}};
    for (const auto& ranges : kScripts) {
        const int j = s.run(i, [&](const Char& c) { return in(c.c, ranges); });
        if (j > i)
            return j;
    }
    return i;
}

// [!-/:-~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
int deepseek3_word(const Span& s, int i) {
    if (s.p[i].ascii_punct()) {
        const int j = s.run(i + 1, [](const Char& c) { return c.alpha(); });
        if (j > i + 1)
            return j;
    }
    const int from = i + (!s.p[i].crlf() && !s.p[i].L() && !s.p[i].PS());
    const int j = s.run(from, is_letter_mark);
    return j > from ? j : s.run(i, is_letter_mark);
}
int deepseek3(const Span& s, int i) {
    int j = deepseek3_word(s, i);
    if (j == i)
        j = spaced(s, i, [](const Char& c) { return c.PS(); }, is_crlf);
    return j > i ? j : spaces(s, i);
}
int spark25(const Span& s, int i) {
    int j = deepseek3_word(s, i);
    if (j == i)
        j = spaced(s, i, [](const Char& c) { return c.PS(); }, nothing);
    if (j == i)
        j = crlf1(s, i);
    return j > i ? j : spaces_plain(s, i);
}

// \s?<body>+
template <typename Body>
int after_space(const Span& s, int i, Body body) {
    const int from = i + s.p[i].space;
    const int j = s.run(from, body);
    return j == from ? i : j;
}
int deepseek_llm_word(const Span& s, int i) {  // the cased letters
    return after_space(s, i, [](const Char& c) { return c.cls == kUpper || c.cls == kLower; });
}
int deepseek_llm_punct(const Span& s, int i) {  // [!-/:-~！-／：-～‘-‟　-。]
    return after_space(s, i, [](const Char& c) {
        return in(c.c, {{'!', '/'},
                        {':', '~'},
                        {0xFF01, 0xFF0F},
                        {0xFF1A, 0xFF5E},
                        {0x2018, 0x201F},
                        {0x3000, 0x3002}});
    });
}
int deepseek_coder_word(const Span& s, int i) {
    return after_space(s, i, is_letter);
}
int deepseek_coder_punct(const Span& s, int i) {
    return after_space(s, i, [](const Char& c) { return c.cls == kPunct; });
}
int trailing_space(const Span& s, int i) {  // \s+$
    return s.run(i, [](const Char& c) { return c.space; }) == s.n ? s.n : i;
}
int deepseek_cjk(const Span& s, int i) {  // [一-龥ࠀ-一가-퟿]+
    return s.run(i, [](const Char& c) { return in(c.c, {{0x0800, 0x9FA5}, {0xAC00, 0xD7FF}}); });
}

bool one_of(uint32_t c, const char* set) {
    return c > 0 && c < 128 && std::strchr(set, static_cast<int>(c)) != nullptr;
}
int default_punct(const Span& s, int i) {
    return s.run(i, [](const Char& c) { return c.cls == kPunct || one_of(c.c, "$+<=>^~|"); });
}
int falcon_punct(const Span& s, int i) {
    return s.run(i, [](const Char& c) { return c.cls == kPunct || one_of(c.c, "$+<=>^~|`"); });
}

// Applied in turn, each to what the ones before left unmatched.
std::vector<Rule> rules_for(const std::string& pre, bool& known) {
    known = true;
    const auto is = [&](std::initializer_list<const char*> names) {
        return std::any_of(names.begin(), names.end(), [&](const char* n) { return pre == n; });
    };
    if (is({"llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "midm-2.0", "jina-v5-nano",
            "lfm2", "dbrx", "smaug-bpe", "chatglm-bpe", "glm4", "glm5"}))
        return {llama3<3>};
    if (is({"qwen2", "deepseek-r1-qwen", "kormo", "f2llmv2", "domyn-edge", "megrez", "stablelm2",
            "hunyuan", "solar-open", "grok-2"}))
        return {llama3<1>};
    if (is({"qwen35", "qwen4"}))
        return {qwen35};
    if (is({"gpt-4o", "llama4", "kanana2", "talkie", "inkling2", "minimax-m2",
            "granite-embed-multi-97m"}))
        return {gpt4o};
    if (is({"tekken", "pixtral"}))
        return {tekken};
    if (is({"seed-coder"}))
        return {seed_coder};
    if (is({"bailingmoe", "bailingmoe2", "llada-moe"}))
        return {bailingmoe};
    if (is({"minicpm5"}))
        return {digit3, llama3<1 << 30>};
    if (is({"youtu"}))
        return {youtu_script, tekken};
    if (is({"deepseek-v3", "hunyuan-dense", "joyai-llm", "hy_v4"}))
        return {digit3, cjk_run, deepseek3};
    if (is({"spark2_5"}))
        return {digit3, cjk_run, spark25, digit1};
    if (is({"deepseek-llm"}))
        return {crlf1, deepseek_llm_word, deepseek_llm_punct, trailing_space, deepseek_cjk, digit1};
    if (is({"deepseek-coder"}))
        return {crlf1, deepseek_coder_word, deepseek_coder_punct, deepseek_cjk, digit1};
    if (is({"gpt-2", "phi-2", "jina-es", "jina-de", "gigachat", "jina-v2-es", "jina-v2-de",
            "a.x-4.0", "mellum", "modern-bert", "jina-v1-en", "jina-v2-code", "roberta-bpe", "mpt",
            "olmo", "jais", "trillion", "granite-docling", "exaone4"}))
        return {gpt2};
    if (is({"starcoder", "refact", "command-r", "smollm", "codeshell", "exaone", "minerva-7b",
            "mellum2"}))
        return {digit1, gpt2};
    if (is({"falcon"}))
        return {falcon_punct, gpt2, ascii_digit3};
    known = is({"default", ""});
    return {default_punct, gpt2, digits, ascii_digit3};
}

// One code point at text[i]; a malformed byte stands for itself.
uint32_t decode(const std::string& text, size_t i, int& len) {
    const auto b = [&](size_t k) { return static_cast<uint8_t>(text[k]); };
    const uint8_t c = b(i);
    len = c < 0x80 ? 1 : c >= 0xF0 && c < 0xF8 ? 4 : c >= 0xE0 ? 3 : c >= 0xC2 ? 2 : 1;
    if (len == 1 || c >= 0xF8 || i + len > text.size()) {
        len = 1;
        return c < 0x80 ? c : 0xFFFD;
    }
    uint32_t v = c & (0xFF >> (len + 1));
    for (int k = 1; k < len; ++k) {
        if ((b(i + k) & 0xC0) != 0x80) {
            len = 1;
            return 0xFFFD;
        }
        v = v << 6 | (b(i + k) & 0x3Fu);
    }
    return v;
}

}  // namespace

std::vector<std::string> bpe_pretokenize(const std::string& text, const std::string& pre) {
    std::vector<Char> chars;
    std::vector<size_t> at;  // byte offset of each char, then the end
    chars.reserve(text.size());
    at.reserve(text.size() + 1);
    for (size_t i = 0; i < text.size();) {
        int len;
        const uint32_t c = decode(text, i, len);
        const bool space = in(c, {{9, 13},
                                  {' ', ' '},
                                  {0x85, 0x85},
                                  {0xA0, 0xA0},
                                  {0x1680, 0x1680},
                                  {0x2000, 0x200A},
                                  {0x2028, 0x2029},
                                  {0x202F, 0x202F},
                                  {0x205F, 0x205F},
                                  {0x3000, 0x3000}});
        chars.push_back({c, char_class(c), space});
        at.push_back(i);
        i += static_cast<size_t>(len);
    }
    at.push_back(text.size());

    // Lengths of the pieces so far. Each rule splits every piece, those already
    // matched by an earlier rule included, into its matches and what lies between.
    std::vector<int> pieces, next;
    if (!chars.empty())
        pieces.push_back(static_cast<int>(chars.size()));
    bool known;
    for (const Rule rule : rules_for(pre, known)) {
        next.clear();
        const Char* p = chars.data();
        for (const int n : pieces) {
            const Span span{p, n};
            int gap = 0;
            for (int i = 0; i < n;) {
                const int j = rule(span, i);
                if (j == i) {
                    ++i;
                    continue;
                }
                if (i > gap)
                    next.push_back(i - gap);
                next.push_back(j - i);
                gap = i = j;
            }
            if (n > gap)
                next.push_back(n - gap);
            p += n;
        }
        pieces.swap(next);
    }

    std::vector<std::string> out;
    out.reserve(pieces.size());
    size_t i = 0;
    for (const int n : pieces) {
        out.push_back(text.substr(at[i], at[i + n] - at[i]));
        i += static_cast<size_t>(n);
    }
    return out;
}

bool bpe_pretokenizer_known(const std::string& pre) {
    bool known;
    rules_for(pre, known);
    return known;
}

bool bpe_whole_word_tokens(const std::string& pre) {
    for (const char* name : {"llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "midm-2.0",
                             "jina-v5-nano", "lfm2", "glm4", "glm5", "tekken", "pixtral", "qwen4",
                             "inkling2", "granite-embed-multi-97m", "minicpm5", "youtu"})
        if (pre == name)
            return true;
    return false;
}

}  // namespace forge
