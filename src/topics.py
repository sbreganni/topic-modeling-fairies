"""Functions for the LDA notebooks.

Follows Session 6 (topic models) and Lab 6 (LSA and LDiA): scikit-learn's CountVectorizer and
LatentDirichletAllocation, NPMI coherence as in gensim's CoherenceModel(coherence="c_npmi"),
and Lab 6's helper functions for top terms and plots.

Functions here compute and return results; they do not read or save files and do not decide
anything. Reading, choosing and naming happen in the notebooks.
"""
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

# ---------------------------------------------------------------- settings used by every notebook
MIN_DF = 3                       # words in fewer tales are dropped (the name removal assumed 3)
MAX_DF = 0.9                     # words in more than 90% of tales are dropped (come, say)
MAX_ITER = 100                   # scikit-learn's default of 10 passes is too few
SEEDS = list(range(10))          # every setting is fitted with these 10 seeds
K_RANGE = list(range(5, 21))     # numbers of topics in the sweep
TOP_N = 10                       # top words per topic for coherence and diversity
WINDOW = 10                      # sliding window for NPMI, gensim's default for c_npmi


# ---------------------------------------------------------------- step 1: document-term matrix
def build_matrix(token_strings, min_df=MIN_DF, max_df=MAX_DF, stop_words=None):
    """Bag-of-words counts (Lab 6: LDiA expects counts, not TF-IDF).

    The tokens are already lemmatised and filtered, so the vectorizer only splits on spaces.
    token_pattern is used rather than analyzer=str.split, because with an analyzer
    scikit-learn ignores stop_words, which the religious-words check needs.
    """
    vectorizer = CountVectorizer(token_pattern=r"\S+", lowercase=False,
                                 min_df=min_df, max_df=max_df, stop_words=stop_words)
    X = vectorizer.fit_transform(token_strings)
    return X, vectorizer


def dropped_by_max_df(token_strings, max_df_values=(0.5, 0.7, 0.8, 0.9)):
    """Which words each max_df would drop: the share of tales a word appears in, per value."""
    n_tales = len(token_strings)
    doc_freq = pd.Series([w for s in token_strings for w in set(s.split())]).value_counts() / n_tales
    return {m: sorted(doc_freq.index[doc_freq > m]) for m in max_df_values}


# ---------------------------------------------------------------- step 2: fitting
def fit_lda(X, k, seed, alpha=None, eta=None, max_iter=MAX_ITER):
    """One LDA fit (Lab 6 settings, with batch learning and more passes).

    alpha = doc_topic_prior, eta = topic_word_prior; None means 1/K (Session 6, slide 17).
    Returns the model, theta (tales x topics, rows sum to 1) and beta (topics x words, rows sum to 1).
    """
    model = LatentDirichletAllocation(n_components=k, doc_topic_prior=alpha, topic_word_prior=eta,
                                      learning_method="batch", max_iter=max_iter, random_state=seed)
    theta = model.fit_transform(X)
    beta = model.components_ / model.components_.sum(axis=1)[:, None]   # Lab 6: normalise rows
    return model, theta, beta


def perplexity_by_iterations(X, k, seed=0, iterations=(10, 25, 50, 100, 200)):
    """Training perplexity after different numbers of passes, to check that MAX_ITER is enough."""
    rows = []
    for n in iterations:
        model, _, _ = fit_lda(X, k, seed, max_iter=n)
        rows.append({"max_iter": n, "perplexity": model.perplexity(X)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- reading topics (Lab 6 helpers)
def top_words(beta, vocab, n=TOP_N):
    """The n most probable words of each topic, as lists."""
    return [[vocab[i] for i in row.argsort()[::-1][:n]] for row in beta]


def create_df_rows_topcols(row_col_matrix, rows_i, cols_i, col_type, topcol_n):
    """Lab 6: top constituent columns (terms or topics) and their scores for each row."""
    list_df_rows = []
    for idx, row in enumerate(row_col_matrix):
        row_scores = [{col_type: cols_i[i], "score": row[i]} for i in row.argsort()[:-topcol_n - 1:-1]]
        df_row = pd.DataFrame(row_scores)
        df_row.columns = pd.MultiIndex.from_product([[rows_i[idx]], df_row.columns])
        list_df_rows.append(df_row)
    return pd.concat(list_df_rows, axis=1)


def topics_table(beta, vocab, n=TOP_N, names=None):
    """One row per topic with its top words, easier to read than Lab 6's wide table."""
    names = names or [f"topic_{i}" for i in range(len(beta))]
    return pd.DataFrame({"top_words": [", ".join(ws) for ws in top_words(beta, vocab, n)]}, index=names)


# ---------------------------------------------------------------- step 3: evaluation measures
class NPMICoherence:
    """NPMI coherence (Session 6, slide 27 and A3), computed as gensim's c_npmi in Lab 6.

    Gensim's c_npmi: a boolean sliding window of 10 tokens over each text, P(w) and P(w1, w2)
    = share of windows containing them, NPMI = log((P12 + eps) / (P1 P2)) / -log(P12 + eps),
    averaged over all pairs of a topic's top words, then over topics. Gensim 4 does not install
    on Python 3.14, so this reimplements it.

    One difference: gensim updates its window as it slides and drops a word when its first copy
    leaves the window, even if a second copy is still inside, so it slightly undercounts repeated
    words. Here every window is counted exactly. On the tales' tokens the two agree closely:
    topic scores correlate 0.99 (mean difference 0.004), model rankings 0.96.

    The window counts for a set of words are computed once, so scoring many models is fast.
    """
    EPS = 1e-12

    def __init__(self, token_lists, window=WINDOW):
        self.texts = [list(t) for t in token_lists]
        self.window = window
        self._words, self._counts, self._pairs, self._n_windows = [], None, None, 0

    def _count(self, words):
        """Windows containing each word, and each pair of words, for the given words."""
        index = {w: i for i, w in enumerate(words)}
        rows, cols, n_windows = [], [], 0
        for text in self.texts:
            ids = np.array([index.get(w, -1) for w in text])
            n_win = max(len(ids) - self.window + 1, 1)          # a short text is one window
            for offset in range(min(self.window, len(ids))):
                win = np.arange(n_win)
                pos = win + offset
                keep = (pos < len(ids))
                win, pos = win[keep], pos[keep]
                keep = ids[pos] >= 0
                rows.append(win[keep] + n_windows)
                cols.append(ids[pos][keep])
            n_windows += n_win
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        member = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_windows, len(words)))
        member.data[:] = 1                                       # a word counts once per window
        self._words, self._index = list(words), index
        self._counts = np.asarray(member.sum(axis=0)).ravel()
        self._pairs = (member.T @ member).toarray()
        self._n_windows = n_windows

    def prepare(self, topic_lists):
        """Count windows once for every word in these topic lists (call before scoring many models)."""
        words = sorted({w for topics in topic_lists for topic in topics for w in topic})
        self._count(words)

    def per_topic(self, topics):
        """NPMI of each topic (a list of word lists)."""
        needed = {w for topic in topics for w in topic}
        if not needed.issubset(self._words):
            self._count(sorted(needed | set(self._words)))
        n, scores = self._n_windows, []
        for topic in topics:
            values = []
            for w1, w2 in combinations(topic, 2):
                i, j = self._index[w1], self._index[w2]
                p12 = self._pairs[i, j] / n
                p1, p2 = self._counts[i] / n, self._counts[j] / n
                values.append(np.log((p12 + self.EPS) / (p1 * p2)) / -np.log(p12 + self.EPS))
            scores.append(np.mean(values))
        return np.array(scores)

    def score(self, topics):
        """Mean NPMI over topics: the model's coherence."""
        return float(self.per_topic(topics).mean())


def diversity(topics):
    """Topic diversity (Session 6, A3): unique words in all top lists / (K x n). 1 = no repeats."""
    words = [w for topic in topics for w in topic]
    return len(set(words)) / len(words)


def match_topics(beta_a, beta_b):
    """Pair each topic of model A with one of model B by cosine similarity of their word
    probabilities (Hungarian matching). Returns a DataFrame: topic_a, topic_b, similarity."""
    a = beta_a / np.linalg.norm(beta_a, axis=1, keepdims=True)
    b = beta_b / np.linalg.norm(beta_b, axis=1, keepdims=True)
    sim = a @ b.T
    rows, cols = linear_sum_assignment(-sim)
    return pd.DataFrame({"topic_a": rows, "topic_b": cols, "similarity": sim[rows, cols]})


def stability(betas):
    """Session 6, slide 27: do the same topics reappear with another seed?

    For every pair of runs, the mean similarity of their matched topics. Returns one value per
    run: its mean over all the other runs (1 = the same topics every time)."""
    n = len(betas)
    pair_sim = np.full((n, n), np.nan)
    for i, j in combinations(range(n), 2):
        pair_sim[i, j] = pair_sim[j, i] = match_topics(betas[i], betas[j])["similarity"].mean()
    return np.nanmean(pair_sim, axis=1)


# ---------------------------------------------------------------- step 3-4: the sweep
def sweep(X, vocab, coherence, k_values, seeds=SEEDS, alphas=(None,), max_iter=MAX_ITER, verbose=True):
    """Fit every (K, alpha, seed) and record coherence, diversity, perplexity and stability.

    coherence: an NPMICoherence built on the token lists. Returns one row per fit.
    alpha None is reported as "1/K".
    """
    rows, start = [], perf_counter()
    for k in k_values:
        for alpha in alphas:
            betas, fits = [], []
            for seed in seeds:
                model, _, beta = fit_lda(X, k, seed, alpha=alpha, max_iter=max_iter)
                topics = top_words(beta, vocab)
                betas.append(beta)
                fits.append({"k": k, "alpha": "1/K" if alpha is None else alpha, "seed": seed,
                             "coherence": coherence.score(topics), "diversity": diversity(topics),
                             "perplexity": model.perplexity(X)})
            for fit, stab in zip(fits, stability(betas)):
                fit["stability"] = stab
            rows.extend(fits)
            if verbose:
                print(f"K={k:2d} alpha={fits[0]['alpha']}: done ({perf_counter() - start:.0f}s)")
    return pd.DataFrame(rows)


def summarise_sweep(results, by=("k",)):
    """Mean and standard deviation over seeds of each measure."""
    measures = ["coherence", "diversity", "stability", "perplexity"]
    summary = results.groupby(list(by))[measures].agg(["mean", "std"])
    summary.columns = [f"{measure}_{stat}" for measure, stat in summary.columns]
    return summary.round(3)


# ---------------------------------------------------------------- step 5: reading the final model
COLLECTION_SHARE = 0.8     # a topic with more than this share of its words in one collection is a collection topic
SINGLE_TALE_SHARE = 0.5    # a topic with more than this share of its words in one tale is a single-tale topic


def topic_profile(theta, beta, vocab, tales, n_words=8, n_tales=3):
    """Per topic: top words, where its words come from, and what kind of topic it is.

    tales needs the columns title, source, religion and n_tokens. The words of a tale in a topic
    are estimated as theta x the tale's number of tokens.
      kind = "single tale" if one tale holds more than SINGLE_TALE_SHARE of the topic's words,
             "collection" if one collection holds more than COLLECTION_SHARE, otherwise "theme".
    """
    weight = theta * tales["n_tokens"].to_numpy()[:, None]
    by_source = pd.DataFrame(weight).groupby(tales["source"].to_numpy()).sum()
    source_share = by_source / by_source.sum()
    by_religion = pd.DataFrame(weight).groupby(tales["religion"].to_numpy()).sum()
    top_tale_share = weight.max(axis=0) / weight.sum(axis=0)
    profile = pd.DataFrame({
        "top_words": [", ".join(ws) for ws in top_words(beta, vocab, n_words)],
        "main_source": source_share.idxmax().to_numpy(),
        "main_source_share": source_share.max().to_numpy().round(2),
        "muslim_share": ((by_religion.loc["muslim"] / by_religion.sum()).to_numpy().round(2)
                    if "muslim" in by_religion.index else 0.0),
        "top_tale_share": top_tale_share.round(2),
        "top_tales": [" | ".join(tales["title"].iloc[np.argsort(-theta[:, t])[:n_tales]])
                      for t in range(theta.shape[1])],
    })
    profile["kind"] = np.where(profile["top_tale_share"] > SINGLE_TALE_SHARE, "single tale",
                      np.where(profile["main_source_share"] > COLLECTION_SHARE, "collection", "theme"))
    return profile


def typical_tales(theta, tales, topic, n=15):
    """The n tales that use a topic most: the ones to read before naming it (Lab 6)."""
    order = np.argsort(-theta[:, topic])[:n]
    return tales.iloc[order][["tale_id", "title", "source"]].assign(share=theta[order, topic].round(2))


# ---------------------------------------------------------------- step 6: comparing religions
TRADITIONS = {"christian": ["english", "german", "italian"], "muslim": ["arabic", "turkish"]}


def compare_religions(values, tales, names, n_boot=1000, seed=0):
    """Compare a tale-level measure between religions: topic shares (theta) or keyword shares.

    values: tales x measures. For each measure:
      - the mean per tradition, and per religion as the mean of its traditions (each tradition
        weighs the same, whatever its number of tales);
      - a bootstrap 95% CI of muslim - christian: tales are resampled within each tradition;
      - a bootstrap 95% CI for each of the 6 pairs of a Christian and a Muslim tradition
        (english-arabic, english-turkish, german-arabic, ...), from the same resamples;
      - the verdict:
          "muslim" / "christian": the religion CI excludes zero AND all 6 pair CIs exclude zero
                                  in the same direction: every tradition of that religion is
                                  clearly above every tradition of the other;
          "not every tradition":  the religion CI excludes zero, but at least one pair does not
                                  differ clearly (e.g. a difference carried by Lane alone);
          "shared":               the religion CI includes zero.
      - pairs_clear: how many of the 6 pairs differ clearly in the direction of the religion
        difference (6/6 is needed for "muslim" or "christian").
    Returns the table (one row per measure) and the per-tradition CIs (for the figure).
    """
    values = np.asarray(values, dtype=float)
    traditions = TRADITIONS["christian"] + TRADITIONS["muslim"]
    rows = {t: np.flatnonzero(tales["tradition"].to_numpy() == t) for t in traditions}
    chris = [traditions.index(t) for t in TRADITIONS["christian"]]
    musl = [traditions.index(t) for t in TRADITIONS["muslim"]]

    point = np.array([values[rows[t]].mean(axis=0) for t in traditions])          # traditions x measures
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, len(traditions), values.shape[1]))
    for b in range(n_boot):
        for i, t in enumerate(traditions):
            boot[b, i] = values[rng.choice(rows[t], size=len(rows[t]), replace=True)].mean(axis=0)

    diff = point[musl].mean(axis=0) - point[chris].mean(axis=0)
    diff_boot = boot[:, musl].mean(axis=1) - boot[:, chris].mean(axis=1)
    low, high = np.percentile(diff_boot, [2.5, 97.5], axis=0)

    # every Christian-Muslim pair of traditions: muslim minus christian, with its own CI
    pair_low, pair_high = [], []
    for m in musl:
        for c in chris:
            pl, ph = np.percentile(boot[:, m] - boot[:, c], [2.5, 97.5], axis=0)
            pair_low.append(pl)
            pair_high.append(ph)
    pair_low, pair_high = np.array(pair_low), np.array(pair_high)                 # pairs x measures
    n_pairs = len(pair_low)
    muslim_pairs = (pair_low > 0).sum(axis=0)
    christian_pairs = (pair_high < 0).sum(axis=0)
    pairs_clear = np.where(diff >= 0, muslim_pairs, christian_pairs)

    verdict = np.where((low > 0) & (muslim_pairs == n_pairs), "muslim",
              np.where((high < 0) & (christian_pairs == n_pairs), "christian",
              np.where((low > 0) | (high < 0), "not every tradition", "shared")))
    table = pd.DataFrame(point.T, index=names, columns=traditions)
    table["christian"] = point[chris].mean(axis=0)
    table["muslim"] = point[musl].mean(axis=0)
    table["difference"] = diff
    table["ci_low"], table["ci_high"] = low, high
    table["pairs_clear"] = [f"{p}/{n_pairs}" for p in pairs_clear]
    table["verdict"] = verdict

    t_low, t_high = np.percentile(boot, [2.5, 97.5], axis=0)
    by_tradition = pd.DataFrame([
        {"name": n, "tradition": t, "mean": point[i, j], "low": t_low[i, j], "high": t_high[i, j]}
        for j, n in enumerate(names) for i, t in enumerate(traditions)])
    return table, by_tradition


# ---------------------------------------------------------------- figures (static, for the notebooks)
INK, INK_2, ACCENT = "#191919", "#666666", "#257de0"


def plot_difference(table, title, unit="share of a tale", scale=100):
    """Muslim - Christian difference with its bootstrap 95% CI, one row per measure.
    The verdict is written next to each row, so the reading does not rely on colour."""
    import matplotlib.pyplot as plt
    t = table.iloc[::-1]
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(t) + 1.2))
    ax.axvline(0, color=INK_2, lw=1)
    ax.hlines(y, t["ci_low"] * scale, t["ci_high"] * scale, color=ACCENT, lw=2)
    ax.plot(t["difference"] * scale, y, "o", color=ACCENT, ms=8, mec="white", mew=2)
    ax.set_yticks(y, t.index, color=INK)
    for yi, v in zip(y, t["verdict"]):
        ax.annotate(v, (1.01, yi), xycoords=("axes fraction", "data"), va="center", fontsize=9, color=INK_2)
    ax.set_xlabel(f"Muslim − Christian ({unit}{', %' if scale == 100 else ''})", color=INK)
    ax.set_title(title, color=INK, loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_traditions(table, title, scale=100):
    """Mean per tradition as a heatmap (one hue, light to dark), values written in each cell:
    shows at a glance whether a difference holds in every tradition. The colour is relative within
    each row (darkest = the tradition where that measure is highest), so rows of different sizes
    can be read the same way; the numbers give the actual values."""
    import matplotlib.pyplot as plt
    cols = TRADITIONS["christian"] + TRADITIONS["muslim"]
    data = table[cols].to_numpy() * scale
    shade = data / np.maximum(data.max(axis=1, keepdims=True), 1e-12)    # colour is relative within each row
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(table) + 1.4))
    ax.imshow(shade, cmap="Blues", vmin=0, vmax=1.3, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.1f}", ha="center", va="center", fontsize=9,
                    color="white" if shade[i, j] > 0.6 else INK)
    ax.set_xticks(range(len(cols)), cols, color=INK)
    ax.set_yticks(range(len(table)), table.index, color=INK)
    ax.axvline(2.5, color="white", lw=4)
    ax.set_title(title, color=INK, loc="left")
    ax.grid(False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- step 9: keyword measures (lda_03_themes)
def keyword_shares(token_strings, word_lists, per=1000):
    """For each tale, how many of its tokens (per 1,000) are on each word list."""
    lists = {name: set(words) for name, words in word_lists.items()}
    rows = []
    for s in token_strings:
        words = s.split()
        rows.append({name: per * sum(w in ws for w in words) / max(len(words), 1) for name, ws in lists.items()})
    return pd.DataFrame(rows)


def keyword_check(token_strings, word_lists):
    """Each list word's uses and tales in the whole corpus (not split by religion): catches typos
    and words that are not lemmas, without showing which side uses them."""
    counts, tales = {}, {}
    for s in token_strings:
        words = s.split()
        for w in set(words):
            tales[w] = tales.get(w, 0) + 1
        for w in words:
            counts[w] = counts.get(w, 0) + 1
    return pd.DataFrame([{"list": name, "word": w, "uses": counts.get(w, 0), "tales": tales.get(w, 0)}
                         for name, ws in word_lists.items() for w in ws])


def main_word_share(token_strings, word_lists):
    """Per list: its most used word and that word's share of all the list's hits. A list carried
    by one word may be measuring one translator's habit rather than a theme."""
    rows = []
    for name, ws in word_lists.items():
        ws = set(ws)
        hits = pd.Series([w for s in token_strings for w in s.split() if w in ws]).value_counts()
        rows.append({"list": name, "hits": int(hits.sum()),
                     "main_word": hits.index[0] if len(hits) else "",
                     "main_word_share": round(hits.iloc[0] / hits.sum(), 2) if len(hits) else np.nan})
    return pd.DataFrame(rows).set_index("list")

# ---------------------------------------------------------------- step 7: checks
MATCH_MIN = 0.5   # a check's topic counts as the same topic as the main model's only above this similarity


def align_beta(beta, vocab_from, vocab_to):
    """Put a beta on another vocabulary (words it lacks get 0), so topics fitted on different
    vocabularies can be compared word by word."""
    index = {w: i for i, w in enumerate(vocab_from)}
    out = np.zeros((beta.shape[0], len(vocab_to)))
    for j, w in enumerate(vocab_to):
        if w in index:
            out[:, j] = beta[:, index[w]]
    return out


def match_to_main(beta_main, beta_check):
    """For each main topic: the check topic matched to it (Hungarian matching on cosine
    similarity) and their similarity. Main topics left without a match get -1 and 0."""
    pairs = match_topics(beta_main, beta_check)
    matched = np.full(len(beta_main), -1)
    similarity = np.zeros(len(beta_main))
    matched[pairs["topic_a"].to_numpy()] = pairs["topic_b"].to_numpy()
    similarity[pairs["topic_a"].to_numpy()] = pairs["similarity"].to_numpy()
    return matched, similarity


def check_verdicts(theta_check, beta_check, vocab_check, beta_main, vocab_main, tales, names, kinds,
                   min_similarity=MATCH_MIN, seed=0):
    """The verdict of every main topic in one check run.

    The check's topics are matched to the main topics on the main vocabulary; each main topic takes
    the tale shares of its matched check topic, and the comparison of step 6 is run on them.
    A main topic whose best match is below min_similarity is "not found" in this run.
    Collection and single-tale topics keep their kind, as in the main model.
    """
    beta_check = align_beta(beta_check, vocab_check, vocab_main)
    matched, similarity = match_to_main(beta_main, beta_check)
    shares = np.column_stack([theta_check[:, m] if m >= 0 else np.zeros(len(tales)) for m in matched])
    table, _ = compare_religions(shares, tales, names, seed=seed)
    kinds = np.asarray(kinds)
    verdict = np.where(kinds != "theme", kinds,
              np.where(similarity < min_similarity, "not found", table["verdict"].to_numpy()))
    return pd.DataFrame({"verdict": verdict, "similarity": similarity.round(2),
                         "difference": table["difference"].to_numpy()}, index=names)


def chunk_tales(tales, max_len=2000, size=1000):
    """Cut tales longer than max_len tokens into chunks of about size tokens (equal parts).
    Returns one row per chunk with the tale's id, religion and tradition."""
    rows = []
    for _, tale in tales.iterrows():
        words = tale["tokens"].split()
        n_parts = 1 if len(words) <= max_len else int(np.ceil(len(words) / size))
        for part in np.array_split(np.array(words, dtype=object), n_parts):
            rows.append({"tale_id": tale["tale_id"], "religion": tale["religion"],
                         "tradition": tale["tradition"], "tokens": " ".join(part), "n_tokens": len(part)})
    return pd.DataFrame(rows)


def balance_chunks(chunks, seed=0):
    """Drop random Muslim chunks until the Muslim chunks hold no more tokens than the Christian ones."""
    rng = np.random.default_rng(seed)
    christian_tokens = chunks.loc[chunks["religion"] == "christian", "n_tokens"].sum()
    muslim = chunks[chunks["religion"] == "muslim"].iloc[rng.permutation((chunks["religion"] == "muslim").sum())]
    keep = muslim[muslim["n_tokens"].cumsum() <= christian_tokens]
    return pd.concat([chunks[chunks["religion"] == "christian"], keep])

# ---------------------------------------------------------------- step 8: separate models per religion
def centered_similarity(beta_a, beta_b, background):
    """Cosine similarity of every topic of A with every topic of B, after subtracting the corpus-wide
    word distribution (background) from each topic. Frequent words (king, man, little) appear in
    every topic and make plain cosine similarity high for unrelated topics; centred, only what makes
    a topic different from the average tale counts. From -1 to 1; 0 = unrelated."""
    a, b = beta_a - background, beta_b - background
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return a @ b.T


def seed_reference(best_beta, other_betas, background):
    """Centred similarity of each topic of the kept run with its matched topic in every other seed's
    run: how close "the same topic" is across random starts. Returns all these values."""
    values = []
    for beta in other_betas:
        sim = centered_similarity(best_beta, beta, background)
        rows, cols = linear_sum_assignment(-sim)
        values.extend(sim[rows, cols])
    return np.array(values)


def plot_similarity(sim, rows, cols, title, threshold):
    """Heatmap of topic similarities (one hue, light to dark; negative values are shown as 0),
    values written in each cell; cells at or above the threshold are written in bold."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(0.75 * len(cols) + 3.5, 0.45 * len(rows) + 1.8))
    ax.imshow(np.clip(sim, 0, None), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(sim.shape[0]):
        for j in range(sim.shape[1]):
            ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if sim[i, j] > 0.6 else INK,
                    fontweight="bold" if sim[i, j] >= threshold else "normal")
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right", color=INK)
    ax.set_yticks(range(len(rows)), rows, color=INK)
    ax.set_title(title, color=INK, loc="left")
    ax.grid(False)
    fig.tight_layout()
    return fig