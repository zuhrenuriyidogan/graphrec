#!/usr/bin/env bash
# DEGISIKLIKLER_v1.8 §18: zincirin veri aşaması bitince GraphSAGE smoke turu + sunucu olcum'u; sonra zincir sürer.
set -uo pipefail
K="$HOME/graphrec"; cd "$K/graphrec"; export PYTHONUTF8=1
PY="$K/venv/bin/python"; KP="$K/kaggle_paketleri"; L="$K/run/loglar"
say() { echo "$(date -u '+%F %T') $*"; }
while [ ! -f "$K/run/done/paket-smoke-2019" ]; do
  grep -q '^HATA' "$K/run/zincir.log" 2>/dev/null && { say "veri zinciri hata verdi"; exit 1; }; sleep 30; done
say "veri hazır; kendi zincirimi (tmux graphrec) durduruyorum"
tmux kill-session -t graphrec 2>/dev/null
ok=0
for i in $(seq 1 240); do
  ok=1
  for p in hm-v1-smoke hm-v1-tune hm-v1 hm-v1-2019; do
    ( cd "$KP/$p" 2>/dev/null && sha256sum -c --quiet SHA256SUMS >/dev/null 2>&1 ) || ok=0
  done
  [ $ok = 1 ] && break; sleep 30
done
[ $ok = 1 ] || { say "DUR: Kaggle paket kopyaları doğrulanamadı"; exit 1; }
say "dört Kaggle paketi doğrulandı"
for p in smoke tune v1; do
  d=hm-v1-$p; [ $p = v1 ] && d=hm-v1
  cmp -s "$K/run/packages/$d/SHA256SUMS" "$KP/$d/SHA256SUMS" && say "yeniden üretim $d: AYNI" || say "yeniden üretim $d: FARKLI"
done
say "GraphSAGE smoke turu"
# smoke turu CPU için yazıldı (aynı seed birebir aynı): GPU gizlenir. olcum GPU'da koşar.
if CUDA_VISIBLE_DEVICES="" "$PY" araclar/dogrula_tur.py graphsage --calisma "$K/run/dogrula_cpu" --paketler "$K/run/packages" \
     --articles "$K/run/raw/data/raw/articles.csv" > "$L/duman-graphsage.log" 2>&1; then
  date > "$K/run/done/duman-graphsage"; say "smoke GEÇTİ"
else say "DUR: smoke başarısız (log: $L/duman-graphsage.log)"; exit 1; fi
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do say "GPU dolu, bekliyorum"; sleep 120; done
say "olcum başlıyor"
"$PY" -m hm_model.optuna_ayar olcum --model graphsage_dikkat --paketler "$KP" \
  --sonuclar "$K/run/results_sunucu" > "$L/olcum-graphsage.log" 2>&1; say "olcum çıkış kodu $?"
cat "$K/run/results_sunucu/tuning/olcum_graphsage_dikkat.json"
say "zincir sürüyor: birim testleri ve smoke turu"
bash run_pipeline.sh testler; bash run_pipeline.sh duman
say "BITTI"
