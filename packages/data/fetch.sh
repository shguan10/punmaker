#!/usr/bin/env bash
# Download the raw dictionary sources into packages/data/raw/ (gitignored).
set -euo pipefail
cd "$(dirname "$0")/raw"

get() { # get <url> <outfile>
  echo "--- $2"
  curl -fsSL --retry 3 --max-time 900 -o "$2.part" "$1"
  mv "$2.part" "$2"
  ls -l "$2"
}

get https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict cmudict.dict
get https://raw.githubusercontent.com/open-dict-data/ipa-dict/master/data/en_US.txt ipa-en_US.txt
get https://norvig.com/ngrams/count_1w.txt count_1w.txt
get https://norvig.com/ngrams/count_2w.txt count_2w.txt

K=https://kaikki.org/dictionary/English
for p in phrase proverb intj prep_phrase adv_phrase; do
  get "$K/pos-$p/kaikki.org-dictionary-English-by-pos-$p.jsonl" "kaikki-$p.jsonl"
done
echo "ALL DONE"
