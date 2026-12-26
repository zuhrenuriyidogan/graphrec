"""Karışımlı sonuçlar için eşlenik bootstrap (keşif; Holm yok). Test koşmaz: kayıtlı müşteri başı dosyaları okur.

Kullanım (repo kökünden): python3 araclar/karisim_ga.py [paket klasörü, varsayılan ~/hm_data/packages]
Çıktı: sonuclar/tablolar_v1.8/karisim_ga_{2019,2020}.csv (NDCG@10, next_distinct T1, seed ortalaması).
MLP-dikkat dosyaları aysuulusoy/hm-karisim-test çıktısından (2019: sürüm 1, 2020: sürüm 2).
"""
import glob,os,sys
sys.path.insert(0,'.')
PAKETLER=sys.argv[1] if len(sys.argv)>1 else os.path.expanduser('~/hm_data/packages')
import numpy as np, polars as pl
from hm_model import tablolar as T
M={'als':('als','als'),'itemknn':('itemknn','itemknn'),'lfm_hibrit':('lightfm_dikkat','lightfm_dikkat_hibrit'),'lfm_id':('lightfm_dikkat','lightfm_dikkat_id'),'funksvd':('funksvd','funksvd'),'mlp':('mlp_dikkat','mlp_dikkat'),'modelsiz':('als','modelsiz')}
for yil,sid,paket in (('2019','hm-v1-2019','hm-v1-2019'),('2020','hm-v1','hm-v1')):
    R=T.referans_kullanici(os.path.join(PAKETLER,paket),'test')
    tab={'R4':R['R4']}
    for a,(kl,m) in M.items():
        fs=sorted(glob.glob(f'sonuclar/{kl}_v1.8/**/karisim_sonuc/{sid}/{m}/test/per_user_metrics_seed4*.parquet',recursive=True))
        fs=sorted({os.path.basename(f):f for f in fs}.values())
        ds=[pl.read_parquet(f).filter((pl.col('task')==T.GOREV)&(pl.col('scope')==T.KAPSAM)).select(pl.col('cust_idx').cast(pl.Int64),pl.col(T.METRIK).alias('deger')).sort('cust_idx') for f in fs]
        assert all(d['cust_idx'].equals(ds[0]['cust_idx']) for d in ds)
        tab[a]=ds[0].with_columns(pl.Series('deger',np.mean([d['deger'].to_numpy() for d in ds],axis=0)))
        print(yil,a,len(fs),round(tab[a]['deger'].mean()*1000,2))
    ms=[a for a in M if a!='modelsiz']
    pairs=[(a,'R4') for a in ms+['modelsiz']]+[(a,'modelsiz') for a in ms]
    sonuc=T.eslenik_bootstrap(tab,pairs)
    sonuc.write_csv(f'sonuclar/tablolar_v1.8/karisim_ga_{yil}.csv')
    for r in sonuc.iter_rows(named=True):
        print(yil,f"{r['karsilastirma']:24s} {r['fark']*1000:+.2f} [{r['ci_alt']*1000:+.2f}; {r['ci_ust']*1000:+.2f}] p={r['p_boot']:.3f}")
