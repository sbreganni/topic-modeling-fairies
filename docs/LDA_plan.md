# Plan: building the LDA model

Rewritten Dec 21, 2026. Based on Session 6 (topic models) and Lab 6 (LSA and LDiA). It does not depend on the research outline.

## The design in one paragraph

One LDA model is fitted on all tales together, so every topic exists for both religions and its share can be measured in each. That joint model answers the two questions: **how much** the religions share a theme, and **whether a difference is religious** (it must hold in every tradition and survive the checks). Afterwards, one model per religion is fitted as a descriptive second view, as in Werzinsky et al. (2022), and its topics are matched against the joint model's.

## Where we start

- `tokens.csv`: Preprocessing is done.
- Words per side: Muslim 68%, Christian 32%. The Arabic tales are long (median 947 tokens, longest 6,309), the English short (median 382).
- One fit (K = 12, 100 iterations) takes about 5 seconds, so many fits are cheap.

## Step 1. Document-term matrix

Raw counts, not TF-IDF (Session 6, slide 8; Lab 6). The tokens are already clean, so the vectorizer only splits and filters:

```python
vectorizer = CountVectorizer(token_pattern=r"\S+", min_df=3, max_df=0.9)
X = vectorizer.fit_transform(tokens["tokens"])
```

- `token_pattern=r"\S+"`, not `analyzer=str.split`: with `analyzer`, scikit-learn ignores `stop_words`, which step 7 needs.
- `min_df=3`: the name removal assumed it.
- `max_df=0.9` drops only *come, say*. At 0.5 it would drop 81 words, including *king, palace, daughter, wife*. If generic verbs fill the topics, add a short custom stop list rather than lowering `max_df`, and report it.
- Lab 6's check: scan the vocabulary and the most frequent terms before fitting.

## Step 2. Fit settings

```python
LatentDirichletAllocation(
    n_components=K,
    learning_method="batch",
    max_iter=100,              # the default 10 is too few; check perplexity has levelled off
    doc_topic_prior=None,      # α = 1/K (Session 6, slide 17)
    topic_word_prior=None,     # η = 1/K
    random_state=seed,
)
```

β = `components_` normalised by row (Lab 6); θ = `fit_transform(X)`, one row per tale, summing to 1.

## Step 3. Choose K

Fit K = 5 to 20, **10 seeds each**, and record:

| Measure | How |
| --- | --- |
| NPMI coherence | gensim `CoherenceModel(coherence="c_npmi")`, top 10 words, `texts` = token lists from `tokens.csv` (Lab 6's function re-tokenises the raw text; pass the tokens instead) |
| Diversity | unique words in all top-10 lists / (K × 10) |
| Stability | match topics of two seeds by cosine similarity of β (`scipy.optimize.linear_sum_assignment`); mean similarity of matched pairs |
| Perplexity | convergence only, not for choosing K |

Plot mean and spread over seeds against K. Keep 2–3 candidates, read their topics (step 5), choose the one whose topics can be named. "There is no true K" (slide 26): report the choice and show the conclusions hold at the neighbouring K.

## Step 4. Priors, after K

Compare α = 1/K, 0.1 and 0.5 at the chosen K on coherence, stability and readability; keep η at the default. Tales mix several themes, so state which α you keep and why (slide 17).

## Step 5. Final model, reading and naming

- **Which run:** of the 10 seeds, the one most similar to the others (highest mean matched similarity), not the best-scoring one. Save θ, β, vocabulary, seed.
- **Per topic:** top 15 words and the 10–20 tales with the highest θ. Read those tales before naming it.
- **Translator or cycle topics:** each topic's share of tokens by collection. Over 80% from one collection means one translator's style or one tale cycle: name it so, and leave it out of the religion comparison.
- **Word intrusion:** someone spots an intruder among a topic's top 5 words plus 1 (Chang et al., 2009). Working alone, ask a friend for 10 minutes.

## Step 6. Compare religions

1. θ per tale → mean per tradition → religion = mean of its traditions (each tradition weighs the same).
2. **Bootstrap:** resample tales with replacement within each tradition, 1,000 times; 95% CI of Muslim − Christian for each topic.
3. A topic is **religion-specific** when the CI excludes zero **and** every tradition of one religion is above every tradition of the other (English, German, Italian vs Arabic, Turkish). Otherwise it is **shared** (both sides use it) or **mixed** (the difference comes from one or two traditions, e.g. Lane alone).
4. Figure: each topic's share per tradition with its CI.

## Step 7. Checks: is it religion, or size and wording?

Each check refits, then recomputes step 6 for its topics matched to the main model by β. Report which religion-specific topics survive each.

- **Seeds:** step 6 on all 10 seeds; in how many does each difference hold?
- **Neighbouring K:** K − 2 and K + 2.
- **Long tales:** cut tales over 2,000 tokens into chunks of about 1,000, fit on the chunks, then `transform` the whole tales to get one θ per tale.
- **Token-balanced:** from the chunks, randomly drop Muslim chunks until both religions have the same number of tokens; fit; `transform` all tales. Tests whether the larger side shaped the topics. If a Christian theme only appears here, report it.
- **Religious words removed:** refit with `stop_words=sorted(RELIGIOUS)`. A difference counts as religious *in the stories* only if it survives this. The list is in lemma form:
  - core: *god, allah, church, mosque, prayer, pray, saint, priest, imam, dervish, mohammed, devil, satan, suleyman, adam, john, paradise, providence, koran, muslim, christian, prophet* (*christ* never occurs);
  - to decide: *lord* (often "my lord" = master), *heaven, bless, blessing, faith, angel, sin, hell*.

## Step 8. Separate models per religion (second view)

- Use the **same vectorizer vocabulary** as the main model, so topics can be compared word by word; fit one model on the Christian tales and one on the Muslim tales, K chosen as in step 3.
- **Match topics:** cosine similarity of β between every Christian and every Muslim topic. Pairs above a threshold are shared themes; unmatched topics are candidate religion-specific themes. Use the seed-to-seed similarity from step 3 as the reference: a match should be about as close as the same topic across two seeds.
- **Cross-apply:** `transform` the Muslim tales with the Christian model and the reverse: how much does each side use the other side's topics?
- **Compare with step 6:** a topic the joint model calls Muslim-specific should appear in the Muslim model and have no good match in the Christian one. Where the two views disagree, read the tales.

## Step 9. Optional: keyword baseline

For a few themes you expect (fate, hospitality, sin, the devil…), write a keyword list in lemma form **before** seeing the topics, compute its share of tokens per tale, and compare like θ. Shows what LDA adds beyond counting words.

## What the notebook produces

- Table: coherence, diversity and stability by K (and by α).
- Per topic: name, top words, 2–3 typical tales, share by collection, intrusion result.
- Figure: topic shares by tradition with bootstrap CIs, topics labelled shared / religion-specific / mixed.
- Table: each religion-specific topic and the checks it survives.
- Table: joint topics matched to the separate Christian and Muslim models.
- The headline: how many themes are shared, how many religion-specific, and how many of those survive every check.

## References

- Werzinsky, Zhong & Zou (2022), *Analyzing Folktales of Different Regions Using Topic Modeling and Clustering*, arXiv:2206.04221. Separate LDA per region, compared by a table of dominant topics; no topic shares or uncertainty. Our step 8 is their design; steps 6–7 add the measurement they lack.
- Session 6 slides and Lab 6 notebook; Chang et al. (2009) for word intrusion.