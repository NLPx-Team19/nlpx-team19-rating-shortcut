# Error analysis: DistilBERT condition A, seed 1, vs word TF-IDF condition A (rating-free test set)

DistilBERT categories: proposed by Claude, one primary category per review with a reason; all 40 checked and confirmed by Çağla Şener on 2026-12-23. Word-A categories: Claude's first pass from mid-project, checked by Muhsin Lütfü Duysak.

DistilBERT makes 1455 errors, Word-A 2090. Both are wrong on 759; DistilBERT fixes 1331 Word-A errors and makes 696 new ones.
Of the 40 sampled Word-A errors, DistilBERT gets 26 right.

| category | Word-A (40) | DistilBERT-A (40) | example from DistilBERT |
|---|---|---|---|
| Mixed review: praise and criticism of parts, overall verdict lost | 9 | 16 | test_08732, gold neg: lists good performances in 'one bad movie' |
| Plot/content description dominates (sentiment words describe the story) | 6 | 5 | test_22397, gold pos: graphic death scenes described at length by a fan; same review as in the Word-A sample |
| Text contradicts gold label (likely borderline rating or label noise) | 3 | 5 | test_03784, gold neg: text only recommends the film; gold neg |
| Sarcasm / ironic humour | 2 | 4 | test_00344, gold neg: 'Imagine a world where...'; 'I liked it. :)' after calling it excrement |
| Sentiment aimed at a non-film target (real person, TV channel, other reviewer, extra) | 6 | 3 | test_21498, gold pos: argues with people who are offended |
| 'So bad it's good': negative words used as praise | 3 | 3 | test_20703, gold pos: 'It may be crap, but is definitely good crap' |
| Hedged / understated sentiment, few polar words | 3 | 3 | test_14154, gold pos: 'Enjoyable because of my upbringing, not sure it'd work for most people' |
| Comparison to other films/episodes | 4 | 1 | test_06860, gold neg: long praise of the 1973 original; the 1997 remake is criticised point by point |
| Contrast turn: long praise, then negative verdict ('Well, bad.', 'However') | 3 | 0 | - |
| Negation ('a good horror flick this is not') | 1 | 0 | - |

Both are random samples of 40, so differences of a few reviews between the columns can be chance.
Ratings the regexes missed in this sample: test_23120 ('Overall: B-'), test_02181 (score change told in prose).

| # | id | gold | p(pos) | words | Word-A also wrong | category | note |
|---|---|---|---|---|---|---|---|
| 1 | test_00032 | neg | 0.52 | 390 | yes | mixed | 'kinda enjoyable', 'it was OK tho', but 'Don't WATCH IT' near the end |
| 2 | test_00344 | neg | 0.98 | 151 | yes | sarcasm | 'Imagine a world where...'; 'I liked it. :)' after calling it excrement |
| 3 | test_00540 | neg | 0.69 | 172 | no | mixed | praises the actors, criticises directing and editing |
| 4 | test_00736 | neg | 0.88 | 150 | no | mixed | praises Ustinov, 'reasonably good epic' if the book is forgotten; verdict 'no way to say much good in this film' |
| 5 | test_00887 | neg | 0.99 | 135 | yes | sarcasm | joking post by the co-composer: 'It still bombed. Bring it on.' |
| 6 | test_01769 | neg | 0.95 | 252 | no | mixed | liked seasons 1-3, long list of complaints about later ones, ends on praise |
| 7 | test_02005 | neg | 0.51 | 139 | no | sarcasm | 'taking off my fingernails with sandpaper' more useful than watching |
| 8 | test_02181 | neg | 0.75 | 677 | no | mixed | 677 words; hedged ('can't say that H.O.T.S. is a total failure'), one shot praised; own score in prose (2 to 4) |
| 9 | test_03784 | neg | 1.00 | 189 | yes | contradicts | text only recommends the film; gold neg |
| 10 | test_03885 | neg | 0.98 | 138 | yes | contradicts | 'pretty good', 'still interesting enough to watch'; gold neg |
| 11 | test_05988 | neg | 0.61 | 260 | no | mixed | praises cast, sets, costumes; verdict 'a big miss' |
| 12 | test_06245 | neg | 1.00 | 404 | yes | contradicts | 'you will like Killshot', 'worth a 3-4 dollar rental'; gold neg |
| 13 | test_06836 | neg | 0.85 | 370 | no | mixed | praises actors and early seasons; disappointed by the current one |
| 14 | test_06860 | neg | 0.99 | 677 | no | comparison | long praise of the 1973 original; the 1997 remake is criticised point by point |
| 15 | test_08732 | neg | 0.98 | 137 | no | mixed | lists good performances in 'one bad movie' |
| 16 | test_09354 | neg | 0.95 | 167 | yes | mixed | 'script looked like a child wrote it' but gore 'well done' and 'it's a classic'; mostly facts about the director |
| 17 | test_10958 | neg | 0.97 | 172 | yes | contradicts | lead actress 'outstanding', 'Recommended for fans'; only mild criticism ('hardly more than that'); gold neg |
| 18 | test_11270 | neg | 0.85 | 147 | yes | sarcasm | ironic asides ('It must be true! Whatever', 'Which is why flashbacks were invented, of course'); no open verdict |
| 19 | test_11326 | neg | 0.99 | 150 | yes | nonfilm | pride in the 45th Division, wish for a DVD |
| 20 | test_12371 | neg | 0.99 | 183 | yes | mixed | 'compelling' subject, but forced conflict and continuity errors |
| 21 | test_12541 | pos | 0.01 | 137 | no | nonfilm | writes about alcohol and drug abuse in society |
| 22 | test_12969 | pos | 0.01 | 55 | yes | contradicts | 'irrational plot, and very poor writing'; gold pos |
| 23 | test_13022 | pos | 0.02 | 171 | yes | mixed | enjoyed the acting; long complaints about the ending |
| 24 | test_14154 | pos | 0.48 | 38 | no | hedged | 'Enjoyable because of my upbringing, not sure it'd work for most people' |
| 25 | test_14955 | pos | 0.02 | 187 | no | plot | grim story (prison, brutality) in a positive review |
| 26 | test_14974 | pos | 0.38 | 133 | yes | plot | episode summary; verdict only 'decent offering' |
| 27 | test_15327 | pos | 0.31 | 124 | no | mixed | 'entertaining' and 'quite boring' in the same review |
| 28 | test_16100 | pos | 0.02 | 161 | yes | plot | argues about who is to blame in the story; 'a good flick' in passing |
| 29 | test_17467 | pos | 0.17 | 114 | no | mixed | 'patchy', 'weakens the finished movie', then 'Well worth renting though' |
| 30 | test_17827 | pos | 0.03 | 709 | no | mixed | 709 words, mostly plot; 'the whole did not equal to its parts' but warm close |
| 31 | test_18774 | pos | 0.04 | 383 | yes | mixed | 'crap when it first came on', later 'consistently funny' |
| 32 | test_19864 | pos | 0.02 | 59 | yes | sobad | 'Low budget, mostly no name actors' meant as praise |
| 33 | test_20109 | pos | 0.20 | 164 | yes | hedged | 'kind of good', then problems and a wish for a remake |
| 34 | test_20703 | pos | 0.00 | 123 | yes | sobad | 'It may be crap, but is definitely good crap' |
| 35 | test_20992 | pos | 0.22 | 60 | yes | sobad | 'evil, bizarre and totally cruel' meant as praise |
| 36 | test_21128 | pos | 0.11 | 135 | no | hedged | 'the combination isn't wholly successful', 'certainly is original' |
| 37 | test_21498 | pos | 0.02 | 100 | yes | nonfilm | argues with people who are offended |
| 38 | test_22397 | pos | 0.02 | 730 | yes | plot | graphic death scenes described at length by a fan; same review as in the Word-A sample |
| 39 | test_23120 | pos | 0.01 | 255 | yes | mixed | 'writing was just horrible' but good scenes; 'Overall: B-' missed by the regexes |
| 40 | test_23875 | pos | 0.13 | 230 | yes | plot | 'raping', 'atrocities', 'grislier' describe the imagery of an admired art film |
