#!/usr/bin/env bash
# Kaldığı yerden süren zincir: biten aşama ~/graphrec/run/done/<ad> ile işaretlenir ve atlanır.
# Kullanım (repo kökünden): bash run_pipeline.sh [veri|testler|duman|hepsi]
# Resmî koşuları ve test adımlarını BAŞLATMAZ.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
KOK="${GRAPHREC_RUN:-$HOME/graphrec/run}"
PY="${GRAPHREC_PY:-$HOME/graphrec/venv/Scripts/python.exe}"
[ -x "$PY" ] || PY="$HOME/graphrec/venv/bin/python"
REV=acde210b0090be673abdba5f989c48925c856f78
RAW="$KOK/raw" S1="$KOK/stage1" S2="$KOK/stage2" PK="$KOK/packages"
LOG="$KOK/loglar"
mkdir -p "$KOK/done" "$LOG"

asama() {  # asama <ad> <komut...>
  local ad="$1"; shift
  if [ -f "$KOK/done/$ad" ]; then echo "ATLA  $ad"; return 0; fi
  echo "BASLA $ad $(date '+%F %T')"
  if "$@" > "$LOG/$ad.log" 2>&1; then
    date '+%F %T' > "$KOK/done/$ad"; echo "BITTI $ad $(date '+%F %T')"
  else
    echo "HATA  $ad (log: $LOG/$ad.log)"; tail -20 "$LOG/$ad.log"; return 1
  fi
}

veri() {
  asama stage1 "$PY" -m hm_pipeline.run_stage1 --data-dir "$RAW" --out-dir "$S1" --revision "$REV"
  for t in smoke tune v1; do
    local ek=""; [ "$t" = v1 ] && ek="--accept-deviation"   # test_warm_pool -%7,2: açıklanmış sapma (özet.md, K13)
    asama "stage2-$t" "$PY" -m hm_pipeline.run_stage2 --data-dir "$RAW" --stage1-dir "$S1" --out-dir "$S2" --tier "$t" $ek
    asama "refs-$t" "$PY" -m hm_pipeline.refs --stage1-dir "$S1" --stage2-dir "$S2" --tier "$t"
    asama "denetim-$t" "$PY" -m hm_pipeline.sizinti_denetimi --data-dir "$RAW" --stage1-dir "$S1" --stage2-dir "$S2" --tier "$t"
    asama "paket-$t" "$PY" -m hm_pipeline.package --stage1-dir "$S1" --stage2-dir "$S2" --out-dir "$PK" --tier "$t"
  done
  # smoke turunun 2019 senaryoları için (yalnızca smoke; loglar ekrana basılmaz)
  asama stage2-smoke-2019 "$PY" -m hm_pipeline.run_stage2 --data-dir "$RAW" --stage1-dir "$S1" --out-dir "$S2" --tier smoke --donem 2019
  asama denetim-smoke-2019 "$PY" -m hm_pipeline.sizinti_denetimi --data-dir "$RAW" --stage1-dir "$S1" --stage2-dir "$S2" --tier smoke --donem 2019
  asama paket-smoke-2019 "$PY" -m hm_pipeline.package --stage1-dir "$S1" --stage2-dir "$S2" --out-dir "$PK" --tier smoke --donem 2019
  # testler ve smoke turu paketleri ~/hm_data altında arar
  mkdir -p "$HOME/hm_data"
  [ -e "$HOME/hm_data/packages" ] || ln -s "$PK" "$HOME/hm_data/packages"
  [ -e "$HOME/hm_data/raw" ] || ln -s "$RAW" "$HOME/hm_data/raw"
}

testler() { asama birim-testleri "$PY" -m pytest unit_tests/ -q -rs; }

duman() {
  for g in lightgcn graphsage mlp lightfm twotower SASRec BERT4Rec SRGNN cpu olcum aciklama tablolar; do
    CUDA_VISIBLE_DEVICES="" asama "duman-$g" "$PY" araclar/dogrula_tur.py "$g" --calisma "$KOK/dogrula_cpu" \
      --paketler "$PK" --articles "$RAW/data/raw/articles.csv"
  done
}

case "${1:-hepsi}" in
  veri) veri ;;
  testler) testler ;;
  duman) duman ;;
  hepsi) veri; testler; duman ;;
  *) echo "kullanım: bash run_pipeline.sh [veri|testler|duman|hepsi]"; exit 2 ;;
esac
