"""Single source of truth for every extracted feature.

The registry is intentionally declarative: extraction, reports, redundancy
filtering, and the exported feature dictionary all read from it.  Keeping the
definitions in one place makes the experiment auditable and prevents silent
drift between code and documentation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

GROUP_ORDER: tuple[str, ...] = (
    "lexical",
    "probabilistic",
    "sentence",
    "syntax",
    "punctuation",
    "readability",
)


@dataclass(frozen=True)
class FeatureDefinition:
    """One documented statistical feature."""

    name: str
    group: str
    definition: str
    formula: str = ""
    unit: str = "ratio"
    min_tokens: int = 0
    requires_parser: bool = False
    length_mechanical: bool = False
    notes: str = ""


_DEFS: tuple[FeatureDefinition, ...] = (
    # ------------------------------------------------------------------ lexical
    FeatureDefinition(
        "word_count",
        "lexical",
        "Number of alphabetic tokens after spaCy tokenization.",
        "N = |{t in doc : t.is_alpha}|",
        unit="tokens",
        length_mechanical=True,
        notes="Basic sample-size carrier; not a style feature on its own.",
    ),
    FeatureDefinition(
        "type_count",
        "lexical",
        "Number of distinct lowercased word forms.",
        "V = |{lower(t) : t in doc, t.is_alpha}|",
        unit="types",
        length_mechanical=True,
    ),
    FeatureDefinition(
        "ttr",
        "lexical",
        "Type-token ratio.",
        "TTR = V / N",
        min_tokens=1,
        notes="Strongly length-dependent; use MATTR/MTLD/HD-D for comparisons.",
    ),
    FeatureDefinition(
        "mattr_50",
        "lexical",
        "Mean type-token ratio over sliding windows of 50 tokens.",
        "MATTR = mean_i(V_i / 50) over all windows i",
        min_tokens=1,
        notes="Falls back to TTR when N < 50.",
    ),
    FeatureDefinition(
        "mtld",
        "lexical",
        "Measure of Textual Lexical Diversity: mean length of sequential token "
        "strings that keep TTR at or above 0.72 (forward/backward average).",
        "MTLD = N / factors, threshold = 0.72",
        min_tokens=50,
        notes="Relatively robust to text length; undefined below 50 tokens.",
    ),
    FeatureDefinition(
        "hdd_42",
        "lexical",
        "Hypergeometric distribution D: expected distinct types in a random "
        "sample of 42 tokens, divided by 42.",
        "HD-D = (1/42) * sum_i[1 - C(N-f_i,42)/C(N,42)]",
        min_tokens=42,
    ),
    FeatureDefinition(
        "hapax_ratio",
        "lexical",
        "Proportion of word types that occur exactly once.",
        "hapax_ratio = |{w : f_w = 1}| / V",
        min_tokens=1,
    ),
    FeatureDefinition(
        "mean_word_length",
        "lexical",
        "Mean word length in characters for alphabetic tokens.",
        "mean_i(len(t_i))",
        unit="characters",
        min_tokens=1,
    ),
    FeatureDefinition(
        "function_word_ratio",
        "lexical",
        "Proportion of tokens in a fixed closed-class function-word list.",
        "|{t : lower(t) in F}| / N",
        min_tokens=1,
        notes="The list is bundled in features.py; it is not spaCy stop words.",
    ),
    FeatureDefinition(
        "rare_word_token_ratio",
        "lexical",
        "Proportion of tokens whose word type occurs at most twice in the sample.",
        "|{t : f_type(t) <= 2}| / N",
        min_tokens=1,
        notes="Document-internal rarity; not a corpus-frequency measure.",
    ),
    FeatureDefinition(
        "unigram_entropy_bits",
        "probabilistic",
        "Shannon entropy of the empirical unigram distribution.",
        "H = -sum_w p(w) log2 p(w)",
        unit="bits",
        min_tokens=1,
        notes="Empirical frequency entropy, not language-model conditional entropy.",
    ),
    # ------------------------------------------------------------ probabilistic
    FeatureDefinition(
        "bigram_entropy_bits",
        "probabilistic",
        "Shannon entropy of the empirical adjacent-bigram distribution.",
        "H = -sum_(a,b) p(a,b) log2 p(a,b)",
        unit="bits",
        min_tokens=2,
    ),
    FeatureDefinition(
        "trigram_repetition_ratio",
        "probabilistic",
        "Share of trigram occurrences that repeat an already-seen trigram.",
        "1 - |unique trigrams| / |trigrams|",
        min_tokens=3,
    ),
    FeatureDefinition(
        "token_frequency_skewness",
        "probabilistic",
        "Bias-corrected sample skewness of word-type frequency counts.",
        "skew(f_w, bias=False)",
        min_tokens=3,
    ),
    FeatureDefinition(
        "vocab_growth_25pct",
        "probabilistic",
        "Type-token ratio of the first 25% of tokens.",
        "V(first ceil(0.25N)) / ceil(0.25N)",
        min_tokens=4,
        notes="Length-sensitive by construction.",
    ),
    FeatureDefinition(
        "vocab_growth_50pct",
        "probabilistic",
        "Type-token ratio of the first 50% of tokens.",
        "V(first ceil(0.50N)) / ceil(0.50N)",
        min_tokens=4,
        notes="Length-sensitive by construction.",
    ),
    FeatureDefinition(
        "vocab_growth_75pct",
        "probabilistic",
        "Type-token ratio of the first 75% of tokens.",
        "V(first ceil(0.75N)) / ceil(0.75N)",
        min_tokens=4,
        notes="Length-sensitive by construction.",
    ),
    # ---------------------------------------------------------------- sentence
    FeatureDefinition(
        "sentence_count",
        "sentence",
        "Number of sentences containing at least one alphabetic token.",
        unit="sentences",
        length_mechanical=True,
    ),
    FeatureDefinition(
        "sentence_length_mean",
        "sentence",
        "Mean number of alphabetic tokens per sentence.",
        "mean(L)",
        unit="tokens/sentence",
        min_tokens=1,
    ),
    FeatureDefinition(
        "sentence_length_median",
        "sentence",
        "Median sentence length in alphabetic tokens.",
        "median(L)",
        unit="tokens/sentence",
        min_tokens=1,
    ),
    FeatureDefinition(
        "sentence_length_sd",
        "sentence",
        "Sample standard deviation of sentence lengths (ddof=1).",
        "sd(L)",
        unit="tokens/sentence",
        min_tokens=1,
    ),
    FeatureDefinition(
        "sentence_length_cv",
        "sentence",
        "Coefficient of variation of sentence lengths.",
        "sd(L) / mean(L)",
        min_tokens=2,
        notes="Relative burstiness; not a measure of human-likeness.",
    ),
    FeatureDefinition(
        "sentence_length_min",
        "sentence",
        "Shortest sentence length.",
        "min(L)",
        unit="tokens/sentence",
        min_tokens=1,
    ),
    FeatureDefinition(
        "sentence_length_max",
        "sentence",
        "Longest sentence length.",
        "max(L)",
        unit="tokens/sentence",
        min_tokens=1,
    ),
    FeatureDefinition(
        "sentence_length_p10",
        "sentence",
        "10th percentile of sentence lengths.",
        "Q_0.10(L)",
        unit="tokens/sentence",
        min_tokens=1,
    ),
    FeatureDefinition(
        "sentence_length_p25",
        "sentence",
        "25th percentile of sentence lengths.",
        "Q_0.25(L)",
        unit="tokens/sentence",
        min_tokens=1,
    ),
    FeatureDefinition(
        "sentence_length_p75",
        "sentence",
        "75th percentile of sentence lengths.",
        "Q_0.75(L)",
        unit="tokens/sentence",
        min_tokens=1,
    ),
    FeatureDefinition(
        "sentence_length_p90",
        "sentence",
        "90th percentile of sentence lengths.",
        "Q_0.90(L)",
        unit="tokens/sentence",
        min_tokens=1,
    ),
    FeatureDefinition(
        "sentence_length_skew",
        "sentence",
        "Bias-corrected skewness of the sentence-length distribution.",
        "skew(L, bias=False)",
        min_tokens=3,
    ),
    FeatureDefinition(
        "sentence_length_kurtosis",
        "sentence",
        "Bias-corrected excess kurtosis of sentence-length distribution.",
        "kurtosis(L, fisher=True, bias=False)",
        min_tokens=4,
    ),
    # ------------------------------------------------------------------ syntax
    FeatureDefinition(
        "mean_dependency_distance",
        "syntax",
        "Mean absolute linear distance between a token and its syntactic head.",
        "mean(|i - head_i|), excluding root",
        unit="tokens",
        requires_parser=True,
    ),
    FeatureDefinition(
        "mean_dependency_depth",
        "syntax",
        "Mean number of dependency edges from a token to the sentence root.",
        "mean(depth(t))",
        unit="edges",
        requires_parser=True,
    ),
    FeatureDefinition(
        "max_dependency_depth",
        "syntax",
        "Maximum dependency-tree depth observed in the sample.",
        "max(depth(t))",
        unit="edges",
        requires_parser=True,
    ),
    FeatureDefinition(
        "subordination_ratio",
        "syntax",
        "Proportion of parsed tokens heading or depending on a clause relation.",
        "|{t : dep(t) in SUBORDINATE}| / |parsed|",
        requires_parser=True,
        notes="Clause labels: advcl, ccomp, xcomp, acl, relcl, csubj.",
    ),
    FeatureDefinition(
        "passive_voice_ratio",
        "syntax",
        "Proportion of parsed tokens carrying a passive dependency label.",
        "|{t : dep(t) in PASSIVE}| / |parsed|",
        requires_parser=True,
        notes="Labels: nsubjpass, auxpass, nsubj:pass, aux:pass.",
    ),
    FeatureDefinition(
        "pos_noun_ratio",
        "syntax",
        "Share of alphabetic tokens tagged NOUN.",
        "count(POS=NOUN) / N",
        requires_parser=True,
    ),
    FeatureDefinition(
        "pos_verb_ratio",
        "syntax",
        "Share of alphabetic tokens tagged VERB.",
        "count(POS=VERB) / N",
        requires_parser=True,
    ),
    FeatureDefinition(
        "pos_adj_ratio",
        "syntax",
        "Share of alphabetic tokens tagged ADJ.",
        "count(POS=ADJ) / N",
        requires_parser=True,
    ),
    FeatureDefinition(
        "pos_adv_ratio",
        "syntax",
        "Share of alphabetic tokens tagged ADV.",
        "count(POS=ADV) / N",
        requires_parser=True,
    ),
    FeatureDefinition(
        "pos_adp_ratio",
        "syntax",
        "Share of alphabetic tokens tagged ADP (prepositions).",
        "count(POS=ADP) / N",
        requires_parser=True,
    ),
    FeatureDefinition(
        "pos_det_ratio",
        "syntax",
        "Share of alphabetic tokens tagged DET.",
        "count(POS=DET) / N",
        requires_parser=True,
    ),
    FeatureDefinition(
        "pos_pron_ratio",
        "syntax",
        "Share of alphabetic tokens tagged PRON.",
        "count(POS=PRON) / N",
        requires_parser=True,
    ),
    FeatureDefinition(
        "pos_aux_ratio",
        "syntax",
        "Share of alphabetic tokens tagged AUX.",
        "count(POS=AUX) / N",
        requires_parser=True,
    ),
    FeatureDefinition(
        "pos_sconj_ratio",
        "syntax",
        "Share of alphabetic tokens tagged SCONJ.",
        "count(POS=SCONJ) / N",
        requires_parser=True,
    ),
    FeatureDefinition(
        "pos_cconj_ratio",
        "syntax",
        "Share of alphabetic tokens tagged CCONJ.",
        "count(POS=CCONJ) / N",
        requires_parser=True,
    ),
    # ------------------------------------------------------------- punctuation
    FeatureDefinition(
        "comma_per_1k",
        "punctuation",
        "Commas per 1,000 words.",
        "1000 * count(',') / N",
        unit="per 1k words",
    ),
    FeatureDefinition(
        "semicolon_per_1k",
        "punctuation",
        "Semicolons per 1,000 words.",
        "1000 * count(';') / N",
        unit="per 1k words",
    ),
    FeatureDefinition(
        "colon_per_1k",
        "punctuation",
        "Colons per 1,000 words.",
        "1000 * count(':') / N",
        unit="per 1k words",
    ),
    FeatureDefinition(
        "dash_per_1k",
        "punctuation",
        "Hyphens and en/em dashes per 1,000 words.",
        "1000 * count('-', '–', '—') / N",
        unit="per 1k words",
    ),
    FeatureDefinition(
        "parentheses_per_1k",
        "punctuation",
        "Opening plus closing parentheses per 1,000 words.",
        "1000 * (count('(') + count(')')) / N",
        unit="per 1k words",
    ),
    FeatureDefinition(
        "punctuation_diversity",
        "punctuation",
        "Share of the 13 tracked punctuation marks that appear at least once.",
        "|{p in P : count(p) > 0}| / 13",
        notes="P = , ; : . ! ? - – — ( ) [ ]",
    ),
    # -------------------------------------------------------------- readability
    FeatureDefinition(
        "flesch_reading_ease",
        "readability",
        "Flesch Reading Ease (higher is easier).",
        "206.835 - 1.015*(N/S) - 84.6*(SYL/N)",
        unit="score",
        min_tokens=1,
        notes="Auxiliary metric; not evidence of authorship or text origin.",
    ),
    FeatureDefinition(
        "flesch_kincaid_grade",
        "readability",
        "Flesch-Kincaid grade level.",
        "0.39*(N/S) + 11.8*(SYL/N) - 15.59",
        unit="grade",
        min_tokens=1,
    ),
    FeatureDefinition(
        "gunning_fog",
        "readability",
        "Gunning Fog index.",
        "0.4*((N/S) + 100*(complex/N))",
        unit="index",
        min_tokens=1,
        notes="Complex word = heuristic syllable count >= 3.",
    ),
    FeatureDefinition(
        "syllables_per_word",
        "readability",
        "Mean heuristic syllables per word.",
        "SYL / N",
        unit="syllables/word",
        min_tokens=1,
        notes="Rule-based syllable counter; see syllables.py.",
    ),
)

FEATURE_DEFINITIONS: tuple[FeatureDefinition, ...] = _DEFS
FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in _DEFS)
FEATURE_BY_NAME: dict[str, FeatureDefinition] = {f.name: f for f in _DEFS}
FEATURE_GROUP_COUNTS: dict[str, int] = {
    group: sum(1 for f in _DEFS if f.group == group) for group in GROUP_ORDER
}


def feature_table() -> list[dict[str, Any]]:
    """Return the registry as plain dictionaries for CSV/JSON export."""

    rows: list[dict[str, Any]] = []
    for feature in _DEFS:
        row = asdict(feature)
        row["group_order"] = GROUP_ORDER.index(feature.group)
        rows.append(row)
    return rows


def features_in_group(group: str) -> tuple[str, ...]:
    """Feature names belonging to one group, in registry order."""

    if group not in FEATURE_GROUP_COUNTS:
        raise ValueError(f"Unknown feature group: {group!r}")
    return tuple(f.name for f in _DEFS if f.group == group)
