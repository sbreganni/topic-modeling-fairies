# Fate, Sin and Hospitality: Recurring Themes in Christian and Muslim Folk Tales

Dec 9, 2026 · @fabrizio

## Working idea and motivation

**Working idea:** extract topics from folk tales of Christian (European) and Muslim (Arabic and Turkish) traditions, and compare them to find which themes the two share and which are specific to each.

**Motivation:** folk tales are among the oldest stories cultures tell, and they often carry what a society considered worth teaching: who is rewarded, who is punished, and what the world is made of. Many tale types are older than both Christianity and Islam, and religion was often layered onto them later by tellers and collectors. Comparing the two traditions shows whether religion leaves a measurable trace in shared story material, and where it does.

## Research question and expectations

**Research question:** what recurring themes appear in folk tales from Christian and Muslim traditions, how much do they overlap, and are the differences religious in character?

**Expectations:** tales from both traditions share a common core of themes, but differ in themes grounded in each religion's teachings.

| Expected in both | Expected more in Christian tales | Expected more in Muslim tales |
| --- | --- | --- |
| Quests, love/marriage, magic objects, clever animals, kings and royalty, family conflict | Sin and temptation, the devil as adversary, humility rewarded (the poor, the youngest son), miracles and saints, forgiveness and redemption | Fate and destiny ("it was written"), hospitality and generosity to strangers, the just or unjust ruler, jinn as part of the created world |

We report which expectations the topics support, which they contradict, and which themes appear that we did not expect. Optionally, the religion-specific expectations are grounded in scripture (see the scripture-vocabulary step under Method) rather than intuition alone. Each expectation is judged by these rules, fixed in advance:

- An expectation is rejected if the predicted theme does not emerge, or if its share does not differ between the two groups. A theme counts as group-specific when the bootstrap 95% confidence interval of the difference in topic share excludes zero.
- A difference is attributed to religion only if it holds in every tradition of that religion (German, Italian and English; Arabic and Turkish).

## Data

The corpus is public-domain folk tale collections in English translation, mostly from [Project Gutenberg](https://www.gutenberg.org/). Christianity is represented by three traditions (German, Italian, English) and Islam by two (Arabic, Turkish), so that a theme shared by every tradition of one religion, and absent from the other, points to religion rather than region. Hanauer's Palestinian collection adds Muslim and Christian tales from the same region.

| Religion | Tradition | Collection | Compiler / translator | Published | Source | Tales |
| --- | --- | --- | --- | --- | --- | --- |
| Christian | German (Protestant) | *Grimms' Fairy Tales* | J. & W. Grimm, tr. E. Taylor & M. Edwardes | 1812–57; tr. 1823, rev. 1912 | [Gutenberg 2591](https://www.gutenberg.org/ebooks/2591) | to count |
| Christian | Italian (Catholic) | *Italian Popular Tales* | T. F. Crane (selected and translated) | 1885 | [Gutenberg 23634](https://www.gutenberg.org/ebooks/23634) | to count |
| Christian | English (Protestant) | *English Fairy Tales* and *More English Fairy Tales* | Joseph Jacobs | 1890; 1894 | [Gutenberg 7439](https://www.gutenberg.org/ebooks/7439), [14241](https://www.gutenberg.org/ebooks/14241) | to count |
| Muslim | Arabic | *The Arabian Nights Entertainments* | Andrew Lang (children's edition) | 1898 | [Gutenberg 128](https://www.gutenberg.org/ebooks/128) | 26 |
| Muslim | Arabic | *The Thousand and One Nights* | tr. E. W. Lane | 1838–41 | [Gutenberg 34206](https://gutenberg.org/ebooks/34206) (vol. I) | to count |
| Muslim | Turkish | *Turkish Fairy Tales and Folk Tales* | I. Kúnos, tr. R. Nisbet Bain | 1889; tr. 1901 edition | [Gutenberg 64807](https://www.gutenberg.org/ebooks/64807) | 17 (excluding the 4 Romanian tales) |
| Muslim | Turkish | *Forty-Four Turkish Fairy Tales* | I. Kúnos | 1913 | [sacred-texts.com](https://sacred-texts.com/asia/ftft/index.htm) | 44 |
| Muslim | Arabic (mixed "Oriental") | *Folk-Lore and Legends: Oriental* | C. J. Tibbitts | 1889 | [World of Tales](https://worldoftales.com/Arabic_folktales.html) | 13 |
| Muslim and Christian | Palestinian Arab | *Folk-lore of the Holy Land: Moslem, Christian and Jewish* | J. E. Hanauer | 1907 | [sacred-texts.com](https://archive.sacred-texts.com/asia/flhl/index.htm) | to count, tagged by religion |

Target: about 100–150 tales per religion. Two cautions from checking the sources:

- The Kúnos/Bain volume ends with four Romanian tales. Romania is Orthodox Christian, so these must be dropped.
- Lang and Lane overlap heavily. Each tale is kept once, from one translation, and the choice is documented.
- Crane's book has a section of "Stories of Oriental Origin" (Italian versions of tales such as *Aladdin*). These blur the line between the two sides, so they are dropped or tagged and tested separately.
- World of Tales lists three Arabic books (54 tales). Lang duplicates the row above, and Hauff's *Oriental Story Book* is a German author's literary imitation, not Arab folklore, so only Tibbitts is used.
- Hanauer mixes tales with legends, customs and lore. Only narrative items are kept, each tagged Moslem, Christian or Jewish; Jewish items are dropped.

## Preprocessing and corpus

**Preprocessing:**

1. Strip Gutenberg boilerplate, introductions, notes and footnotes (Lane's notes are long and would form their own topics).
2. Split each book into tales with regex on the title headings; drop the Romanian tales and duplicate tales.
3. Keep each whole tale as one document; only very long tales (some Arabian Nights stories) are split at their natural sub-story boundaries.
4. Lowercase and remove stop words and character names.
5. Normalise variant transliterations with regex (e.g. *genie/genius/jinn/djinn*, *vizier/vizir*, *padishah/sultan* kept apart but spelled one way), so one concept is one token.

**Corpus:** the expected size is around 250 tales (approximately 100–150 per religion).

Each **document** is one whole tale, so topics are learned from complete stories, and the tale is also the unit of comparison. Tale lengths per tradition are reported, since very long tales weigh more in the model.

## Known biases and limitations of the data

- **Translation:** all tales passed through 19th- and early-20th-century English translators, who chose the vocabulary the models read. The Turkish tales passed through two languages (Turkish to Hungarian to English), while the English tales need no translation at all, which gives a check on translation effects.
- **Adaptation:** Lang's *Arabian Nights* is a children's edition, and Lane is known for leaving out passages he found improper. Jacobs also retold his English tales for children. All three remove material, possibly unevenly across themes.
- **Genre:** *The Arabian Nights* is a literary frame collection, largely urban (merchants, caliphs, cities), and many of its stories have Persian or Indian origins. Grimm, Crane, Jacobs and Kúnos drew on rural, oral tales. The Turkish tales are therefore the cleaner comparison with the Christian side; the Arabic tales test whether the pattern also holds for a literary tradition.
- **Collector selection:** the tales that reached print are the ones collectors chose to write down, and the Muslim tales were all collected or translated by Europeans, so selection reflects their interests as well as the culture.
- **Religion within Christianity:** Grimm and Jacobs are Protestant (German and English), Crane Catholic (Italian). Differences among the three Christian traditions show how much variation exists within one religion, including between Catholic and Protestant tales.

## Method choice and justification

**Approach: confirmatory.** The expectations and the rules for judging them are fixed before the model is run; the topic model then shows which expectations are met. Topics that match no expectation are reported separately, as discoveries, not as confirmations.

- Model: LDA. Tales are long and mix several themes, the case LDA suits, so each whole tale is one document. One model is fitted on all traditions together, so topics are comparable. K is swept from 8 to 15, and the final K is chosen on coherence, stability and whether the topics can be named. BERTopic is not used: it gives each document a single topic, and its embedding model reads only the first few hundred words of a tale.
- Baseline: a keyword dictionary for each expected theme (e.g. *sin, devil, repent*; *fate, decreed, guest*). The share of dictionary words per tale is compared between religions exactly like the topic shares, which shows what LDA adds beyond counting words.
- Comparison: each topic's average share per tale, aggregated to traditions and then religions; each expectation is judged by the rules in the research question.
- Output: for each topic, its top words, two or three of its most typical tales, and its share by tradition and religion.
- Is a difference religion-driven? Three checks, set in advance:
  1. It holds in every tradition of each religion, not just one.
  2. It survives a refit with explicit religious words removed (*God, Allah, church, mosque, prayer, saint, devil, priest, imam, dervish, Mohammed, Christ*), so it lies in the stories, not only the vocabulary.
  3. It also appears between Muslim and Christian tales in Hanauer, where region, language, collector and era are the same.
- Result: "X of the Y differences between the religions pass all three checks", plus which expectations were met.

**Optional (to be decided): scripture-derived vocabulary.** Download the New Testament (World English Bible, a public-domain modern translation) and an English Qur'an, and compute the words most distinctive of each with TF-IDF or log-odds ratios. This feeds three parts of the design:

- Expectations: each religion-specific theme is backed by the distinctive vocabulary and a few cited passages.
- Baseline and robustness check: the keyword dictionary and the list of explicitly religious words to remove come from data instead of being hand-picked.
- Topic labelling: each folk-tale topic is scored on how close its top words are to each scripture's distinctive vocabulary.

The New Testament is used rather than the whole Bible, because the Old Testament is shared with Judaism and much of it (Adam, Noah, Abraham) also appears in the Qur'an. Archaic function words (*thee, thou, hath*) are stripped. The scriptures themselves are not topic-modelled: their genres (law, genealogy, poetry) would not line up with folk-tale topics.

## Validation

Validation covers topic quality first, then the test of the expectations.

- Coherence and diversity: NPMI coherence and topic diversity, reported across K = 8–15.
- Stability: refit with several random seeds and on 90% subsamples. Topics that recur are trusted; topics that reshuffle are not. This also tests whether the corpus is large enough.
- Human reading: read the 10–20 tales most typical of each topic before naming it; a word-intrusion test on a sample of topics.
- Uncertainty around topic shares: bootstrap 95% confidence intervals for each topic's share by religion and by tradition, shown in one figure. A difference between religions is accepted only if it appears in every tradition of each religion.
- Baseline comparison: for each expected theme, the dictionary share and the topic share are shown side by side; where they disagree, the tales behind the difference are read.

## Expected results and interpretation

- **Expected result:** a large shared core of themes plus a smaller set of religion-specific themes, most visible in framing (oaths, blessings, morals, who resolves the plot) rather than in plot itself. Fate and hospitality should be strongest in the Muslim tales, sin and redemption in the Christian ones.
- **Interpretation:** each pattern is tied back to the expectations and read against possible mechanisms: religious teaching, shared tale types that predate both religions, collector and translator choices, and genre (oral peasant tales vs. a literary collection). Patterns no mechanism explains are framed as questions for future research.
- **Confounding:** religion moves together with region, language, era, translator and genre, so passing the checks shows a robust association, not proof that religion causes it. Mitigation: a difference counts as religion-driven only if it passes the three checks under Method, including holding in every tradition of each religion, and the Turkish tales give a genre-matched comparison.
- **Validation without labels:** topics are proxies, not ground truth. Mitigation: coherence, stability and human reading are reported together.
- **Corpus size:** about 100–150 tales per religion is modest. Mitigation: LDA on about 250 whole tales is workable with a small K (8–15), and the stability check tests whether this is enough.

## Open questions to discuss

- [x] Exploratory or confirmatory? Decided: confirmatory, with unexpected topics reported separately.
- [ ] Arabic side: Lang (short, children's edition) or Lane (fuller, heavy notes), or both with deduplication? (Only if the Nights are used at all, see below.)
- [ ] 1001 Nights: first count the tales from the oral Muslim sources (Kúnos, Hanauer, Tibbitts). If there are enough, skip the Nights entirely, because of the genre confound; if not, use them as a secondary comparison only.
- [ ] Count the Grimm, Crane and Jacobs tales after splitting, and decide whether to subsample so each tradition has a similar number of tales.
- [ ] Final list of religious words for the robustness check.
- [ ] Include the optional scripture-vocabulary step, and if so, which English Qur'an translation (copyright status)?

## References

- Blei, D. M., Ng, A. Y., & Jordan, M. I. (2003). Latent Dirichlet Allocation. *Journal of Machine Learning Research*, 3, 993–1022.
- Chang, J., Boyd-Graber, J., Gerrish, S., Wang, C., & Blei, D. M. (2009). Reading tea leaves: How humans interpret topic models. *NeurIPS*.
- *Analyzing Folktales of Different Regions Using Topic Modeling and Clustering* (2022). [arXiv:2206.04221](https://arxiv.org/abs/2206.04221).
- Sources of the tales: see the Data table.
