#pragma once

#include "nano.h"
#include "nano-vocab-regex.h"

#include <string>
#include <string_view>
#include <vector>
#include <memory>

// pre-tokenization types
enum nano_vocab_pre_type {
    NANO_VOCAB_PRE_TYPE_DEFAULT           = 0,
    NANO_VOCAB_PRE_TYPE_NANO3            = 1,
    NANO_VOCAB_PRE_TYPE_DEEPSEEK_LLM      = 2,
    NANO_VOCAB_PRE_TYPE_DEEPSEEK_CODER    = 3,
    NANO_VOCAB_PRE_TYPE_FALCON            = 4,
    NANO_VOCAB_PRE_TYPE_MPT               = 5,
    NANO_VOCAB_PRE_TYPE_STARCODER         = 6,
    NANO_VOCAB_PRE_TYPE_GPT2              = 7,
    NANO_VOCAB_PRE_TYPE_REFACT            = 8,
    NANO_VOCAB_PRE_TYPE_COMMAND_R         = 9,
    NANO_VOCAB_PRE_TYPE_STABLELM2         = 10,
    NANO_VOCAB_PRE_TYPE_QWEN2             = 11,
    NANO_VOCAB_PRE_TYPE_OLMO              = 12,
    NANO_VOCAB_PRE_TYPE_DBRX              = 13,
    NANO_VOCAB_PRE_TYPE_SMAUG             = 14,
    NANO_VOCAB_PRE_TYPE_PORO              = 15,
    NANO_VOCAB_PRE_TYPE_CHATGLM3          = 16,
    NANO_VOCAB_PRE_TYPE_CHATGLM4          = 17,
    NANO_VOCAB_PRE_TYPE_VIKING            = 18,
    NANO_VOCAB_PRE_TYPE_JAIS              = 19,
    NANO_VOCAB_PRE_TYPE_TEKKEN            = 20,
    NANO_VOCAB_PRE_TYPE_SMOLLM            = 21,
    NANO_VOCAB_PRE_TYPE_CODESHELL         = 22,
    NANO_VOCAB_PRE_TYPE_BLOOM             = 23,
    NANO_VOCAB_PRE_TYPE_GPT3_FINNISH      = 24,
    NANO_VOCAB_PRE_TYPE_EXAONE            = 25,
    NANO_VOCAB_PRE_TYPE_CHAMELEON         = 26,
    NANO_VOCAB_PRE_TYPE_MINERVA           = 27,
    NANO_VOCAB_PRE_TYPE_DEEPSEEK3_LLM     = 28,
    NANO_VOCAB_PRE_TYPE_GPT4O             = 29,
    NANO_VOCAB_PRE_TYPE_SUPERBPE          = 30,
    NANO_VOCAB_PRE_TYPE_TRILLION          = 31,
    NANO_VOCAB_PRE_TYPE_BAILINGMOE        = 32,
    NANO_VOCAB_PRE_TYPE_NANO4            = 33,
    NANO_VOCAB_PRE_TYPE_PIXTRAL           = 34,
    NANO_VOCAB_PRE_TYPE_SEED_CODER        = 35,
    NANO_VOCAB_PRE_TYPE_HUNYUAN           = 36,
    NANO_VOCAB_PRE_TYPE_KIMI_K2           = 37,
    NANO_VOCAB_PRE_TYPE_HUNYUAN_DENSE     = 38,
    NANO_VOCAB_PRE_TYPE_GROK_2            = 39,
    NANO_VOCAB_PRE_TYPE_GRANITE_DOCLING   = 40,
    NANO_VOCAB_PRE_TYPE_MINIMAX_M2        = 41,
    NANO_VOCAB_PRE_TYPE_AFMOE             = 42,
    NANO_VOCAB_PRE_TYPE_SOLAR_OPEN        = 43,
    NANO_VOCAB_PRE_TYPE_YOUTU             = 44,
    NANO_VOCAB_PRE_TYPE_EXAONE_MOE        = 45,
    NANO_VOCAB_PRE_TYPE_QWEN35            = 46,
    NANO_VOCAB_PRE_TYPE_TINY_AYA          = 47,
    NANO_VOCAB_PRE_TYPE_JOYAI_LLM         = 48,
    NANO_VOCAB_PRE_TYPE_JAIS2             = 49,
    NANO_VOCAB_PRE_TYPE_GEMMA4            = 50,
    NANO_VOCAB_PRE_TYPE_SARVAM_MOE        = 51,
    NANO_VOCAB_PRE_TYPE_MINICPM5          = 52,
    NANO_VOCAB_PRE_TYPE_WHITESPACE        = 53,
    NANO_VOCAB_PRE_TYPE_GRANITE_EMB_MULTI = 54,
    NANO_VOCAB_PRE_TYPE_MELLUM2           = 55,
    NANO_VOCAB_PRE_TYPE_LAGUNA            = 56,
    NANO_VOCAB_PRE_TYPE_HY_V4             = 57,
    NANO_VOCAB_PRE_TYPE_SPARK2_5          = 58,
    NANO_VOCAB_PRE_TYPE_UFAKZEKA          = 59,
    NANO_VOCAB_PRE_TYPE_MMBERT            = 60,
    NANO_VOCAB_PRE_TYPE_K2_HORIZON        = 61,
    NANO_VOCAB_PRE_TYPE_FLINT             = 62,
    NANO_VOCAB_PRE_TYPE_DOMYN_SMALL       = 63,
    NANO_VOCAB_PRE_TYPE_NEMOTRON_3_5_EMBD = 64,
    NANO_VOCAB_PRE_TYPE_SOPRANO           = 65,
    NANO_VOCAB_PRE_TYPE_TEKKEN_NUM3       = 66,
    NANO_VOCAB_PRE_TYPE_ZONOS3            = 67,
    NANO_VOCAB_PRE_TYPE_RAON              = 68,
    NANO_VOCAB_PRE_TYPE_BILGE             = 69,
};

// HF Metaspace pre-tokenizer prepend_scheme
enum nano_metaspace_prepend_scheme {
    NANO_METASPACE_PREPEND_SCHEME_NEVER  = 0,
    NANO_METASPACE_PREPEND_SCHEME_FIRST  = 1,
    NANO_METASPACE_PREPEND_SCHEME_ALWAYS = 2,
};

// pre-tokenizer of a BPE vocab
struct nano_vocab_bpe_pre {
    std::vector<nano_vocab_regex> regexes; // applied in order
    bool byte_encode = true;            // GPT-2 byte encoding; false for SPM-style BPE (raw UTF-8)
};

nano_vocab_bpe_pre nano_vocab_get_bpe_pre(enum nano_vocab_pre_type type);

struct LLM_KV;
struct nano_model_loader;

struct nano_vocab {
    struct token_data {
        std::string      text;
        float            score;
        nano_token_attr attr;
    };

    struct normalizer_options {
        bool nfc           = false;
        bool lowercase     = true;
        bool strip_accents = true;
        // TODO: clean_text, handle_chinese_chars
    };

    nano_vocab();
    ~nano_vocab();

    void load(nano_model_loader & ml, const LLM_KV & kv);

    std::string get_tokenizer_model() const;
    std::string get_tokenizer_pre() const;

    enum nano_vocab_type     get_type()     const;
    enum nano_vocab_pre_type get_pre_type() const;

    uint32_t n_tokens() const;
    uint32_t n_token_types() const;

    std::string type_name() const;

    bool is_normal      (nano_token id) const;
    bool is_unknown     (nano_token id) const;
    bool is_control     (nano_token id) const;
    bool is_byte        (nano_token id) const;
    bool is_user_defined(nano_token id) const;
    bool is_unused      (nano_token id) const;
    bool is_eog         (nano_token id) const;

    uint8_t     token_to_byte(nano_token id) const;
    nano_token byte_to_token(uint8_t ch)     const;

    nano_token text_to_token(const std::string & text) const;

    const token_data & get_token_data(nano_token id) const;

    const char *     token_get_text (nano_token id) const;
    float            token_get_score(nano_token id) const;
    nano_token_attr token_get_attr (nano_token id) const;

    nano_token token_bos() const;
    nano_token token_eos() const;
    nano_token token_eot() const;
    nano_token token_eom() const;
    nano_token token_unk() const;
    nano_token token_sep() const;
    nano_token token_nl () const;
    nano_token token_pad() const;
    nano_token token_mask() const;

    nano_token token_prefix() const;
    nano_token token_middle() const;
    nano_token token_suffix() const;

    nano_token token_fim_pre() const;
    nano_token token_fim_suf() const;
    nano_token token_fim_mid() const;
    nano_token token_fim_pad() const;
    nano_token token_fim_rep() const;
    nano_token token_fim_sep() const;

    bool get_add_space_prefix          () const;
    bool get_add_bos                   () const;
    bool get_add_eos                   () const;
    bool get_add_sep                   () const;
    bool get_dna_auto_tags             () const;
    bool get_ignore_merges             () const;
    bool get_clean_spaces              () const;
    bool get_remove_extra_whitespaces  () const;
    bool get_escape_whitespaces        () const;
    bool get_treat_whitespace_as_suffix() const;
    enum nano_metaspace_prepend_scheme get_metaspace_prepend_scheme() const;
    const normalizer_options & get_normalizer_opts() const;

    const std::vector<nano_token> & get_suppress_tokens() const;

    int max_token_len() const;

    int find_bpe_rank(std::string_view token_left, std::string_view token_right) const;
    std::vector<std::string> get_bpe_merges() const;

    std::vector<char> get_precompiled_charsmap() const;

    int32_t tokenize(
                   const char * text,
                      int32_t   text_len,
                  nano_token * tokens,
                      int32_t   n_tokens_max,
                         bool   add_special,
                         bool   parse_special) const;

    std::vector<nano_token> tokenize(
            const std::string & raw_text,
                         bool   add_special,
                         bool   parse_special = false) const;

    // does not write null-terminator to buf
    int32_t token_to_piece(
                  nano_token   token,
                         char * buf,
                      int32_t   length,
                      int32_t   lstrip,
                         bool   special) const;

    // use cached data
    const std::string & token_to_piece(nano_token token) const;

    int32_t detokenize(
            const nano_token * tokens,
                      int32_t   n_tokens,
                         char * text,
                      int32_t   text_len_max,
                         bool   remove_special,
                         bool   unparse_special) const;

    std::string detokenize(
            const std::vector<nano_token> & tokens,
                                      bool   special) const;

    void print_info() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
