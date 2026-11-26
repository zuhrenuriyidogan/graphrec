"""K1: Ham veri indirme ve bütünlük doğrulaması.

Kural (K1): Hugging Face deposundan commit özeti (revision) sabitlenerek indirilir
(`main` kullanılmaz). Her dosyanın sha256'sı HF'nin gösterdiği özetle karşılaştırılır;
uyuşmazsa dur. Görseller bu aşamada indirilmez.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from .config import HF_REPO_ID, HF_REPO_TYPE, RAW_FILES


class RevisionNotPinnedError(RuntimeError):
    pass


class FileIntegrityError(RuntimeError):
    pass


@dataclass
class RemoteFileHash:
    filename: str
    # HF LFS dosyaları için sha256 raporlar; LFS olmayan küçük dosyalar için
    # yalnızca git blob sha1 (blob_id) vardır. Hangisi varsa onu kullanırız.
    sha256: str | None
    git_blob_sha1: str | None
    size: int | None


def resolve_pinned_revision(repo_id: str = HF_REPO_ID, revision: str | None = None) -> str:
    """Bir commit sha döndürür. `revision` verilmezse `main`'i bir kez çözüp sha'yı döndürür.

    Dönen değer çağıran tarafından `config_hm_v1.json`'a yazılıp sonraki tüm
    çağrılarda `revision=` olarak geçirilmelidir -- aksi halde her çalıştırmada
    `main`'in o anki ucu kullanılır ve K1 ihlal edilir.
    """
    api = HfApi()
    info = api.dataset_info(repo_id, revision=revision or "main")
    sha = info.sha
    if not sha:
        raise RevisionNotPinnedError(f"{repo_id} için commit sha alınamadı")
    return sha


def get_remote_file_hashes(
    repo_id: str = HF_REPO_ID, revision: str | None = None, files: list[str] | None = None
) -> dict[str, RemoteFileHash]:
    """Her dosyanın uzak özetini `get_paths_info` ile tek tek sorgular.

    ÖNEMLİ: `dataset_info(..., files_metadata=True)`'in döndürdüğü `siblings` listesi,
    binlerce dosyalı (bu depoda ~105k görsel) repolarda REST API tarafından **sessizce
    kırpılabiliyor** -- `data/raw/transactions_train.csv` tam da bu yüzden ilk
    denemede listede görünmedi. `get_paths_info`, istenen yolları tek tek sorgulayıp
    bu kırpmayı bypass eder; dosya listesi için her zaman bu fonksiyon kullanılmalı.
    """
    if revision is None:
        raise RevisionNotPinnedError("get_remote_file_hashes revision=None ile çağrılamaz (K1)")
    if not files:
        raise ValueError("get_remote_file_hashes için `files` listesi gereklidir")
    api = HfApi()
    infos = api.get_paths_info(repo_id, files, repo_type=HF_REPO_TYPE, revision=revision)
    found = {i.path: i for i in infos}
    out: dict[str, RemoteFileHash] = {}
    for fname in files:
        info = found.get(fname)
        if info is None:
            raise FileIntegrityError(f"{fname}: HF deposunda bu revision'da bulunamadı")
        sha256 = info.lfs.sha256 if info.lfs else None
        out[fname] = RemoteFileHash(
            filename=fname,
            sha256=sha256,
            git_blob_sha1=info.blob_id,
            size=info.size,
        )
    return out


def compute_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def compute_git_blob_sha1(path: Path) -> str:
    """Git'in blob sha1'i: sha1("blob <size>\\0" + içerik)."""
    size = path.stat().st_size
    h = hashlib.sha1()
    h.update(f"blob {size}\0".encode())
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def download_dataset_files(
    local_dir: Path,
    repo_id: str = HF_REPO_ID,
    revision: str | None = None,
    files: list[str] = RAW_FILES,
) -> dict[str, Path]:
    if revision is None:
        raise RevisionNotPinnedError("download_dataset_files revision=None ile çağrılamaz (K1)")
    local_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for fname in files:
        p = hf_hub_download(
            repo_id=repo_id,
            repo_type=HF_REPO_TYPE,
            filename=fname,
            revision=revision,
            local_dir=local_dir,
        )
        paths[fname] = Path(p)
    return paths


def verify_file_hashes(
    local_paths: dict[str, Path], remote_hashes: dict[str, RemoteFileHash]
) -> dict[str, dict]:
    """Her dosya için yerel/uzak özet karşılaştırması yapar. Uyuşmazsa FileIntegrityError fırlatır.

    Döndürdüğü rapor `config_hm_v1.json`'a yazılabilir.
    """
    report: dict[str, dict] = {}
    for fname, local_path in local_paths.items():
        remote = remote_hashes.get(fname)
        if remote is None:
            raise FileIntegrityError(f"{fname} için uzak özet bulunamadı")

        local_size = local_path.stat().st_size
        if remote.size is not None and local_size != remote.size:
            raise FileIntegrityError(
                f"{fname}: boyut uyuşmazlığı (yerel={local_size}, uzak={remote.size})"
            )

        if remote.sha256:
            local_hash = compute_sha256(local_path)
            if local_hash != remote.sha256:
                raise FileIntegrityError(
                    f"{fname}: sha256 uyuşmazlığı (yerel={local_hash}, uzak={remote.sha256})"
                )
            algo, value = "sha256", local_hash
        elif remote.git_blob_sha1:
            local_hash = compute_git_blob_sha1(local_path)
            if local_hash != remote.git_blob_sha1:
                raise FileIntegrityError(
                    f"{fname}: git blob sha1 uyuşmazlığı "
                    f"(yerel={local_hash}, uzak={remote.git_blob_sha1})"
                )
            algo, value = "git_blob_sha1", local_hash
        else:
            raise FileIntegrityError(f"{fname} için karşılaştırılacak özet yok")

        report[fname] = {"algo": algo, "hash": value, "size": local_size}
    return report


def write_config_fragment(config_path: Path, fragment: dict) -> None:
    """`config_hm_v1.json`'a mevcut içeriği bozmadan alanları ekler/günceller."""
    existing = {}
    if config_path.exists():
        existing = json.loads(config_path.read_text())
    existing.update(fragment)
    config_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False, sort_keys=True))
